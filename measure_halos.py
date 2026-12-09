#!/usr/bin/env python3
"""
Stage 4b of the calibration: halo-based observables from PGalF output, for the
optional calibration targets of calibrate_gsmf.py (--observables).

For every run in the design, at the z=0 snapshot:
  1. Every PGalF host halo with FoF mass > --min-fof-mass is one halo; its
     central galaxy is the subhalo with the largest total mass, and the halo
     centre is that subhalo's GalCenter DM centre (GALFIND.CENTER, component
     "dmhalo"; falls back to the subhalo centre of mass).
  2. All FoF member particles (FoF_member_particle: DM, gas, stars, BHs) are
     sorted by distance from the centre (periodic). R200c / R500c are the first
     radii, going outward, where the mean enclosed density drops below 200 /
     500 x rho_crit(z); M200c / M500c are the enclosed masses there. Only FoF
     members are counted: particles inside the sphere but outside the FoF group
     are missed (a few per cent; the FoF b=0.2 surface lies outside R200c). If
     the density never drops below the threshold the radius is the outermost
     member and the halo is flagged (so_truncated). The radius is the first
     DOWNWARD crossing: if the centre lies in a hole, so that the mean density
     first rises outward, the low inner points are skipped. A halo whose mean
     density never reaches the threshold gets R = NaN, M = 0 (also flagged) and
     is left out of the binned medians.
  3. M_gas,500 = gas mass within R500c: all gas (as IllustrisTNG, Pillepich+18)
     and, separately, gas with T > --hot-tmin.
  4. M_BH = mass of the most massive single BH in the central subhalo
     (GALFIND.DATA sink records; not the catalogue's msink, which sums all BHs).
     M*_50 = stellar mass of FoF members within --aperture-kpc of the centre.
  5. Writes OUT_DIR/halos/run_<id>.csv (one row per halo) and, binned in log
     halo mass, the swiftemulator inputs
        OUT_DIR/bh_mhalo/run_<id>.yml   bh_mass_halo_mass:     median M_BH  vs M200c
        OUT_DIR/fgas/run_<id>.yml       gas_fraction_halo_mass: median f_gas,500 vs M500c
     Error of each median: bootstrap standard deviation in log10, written as
     asymmetric LINEAR [lower, upper] so that swiftemulator's log conversion
     gives back exactly that log error. Bins with fewer than --min-count halos
     (or halos with M_BH > 0 for bh_mhalo) are left out.

Box-size test: --subvolume K keeps only the haloes whose centre (as in step 1)
lies in cube K of a 2x2x2 (--subvolume-split) division of the box (see
subvolume.py). Each kept halo is still measured from all its FoF members,
across the cube faces. The halo CSV gets the centre (x, y, z in cMpc/h) and
the index of the octant that contains it (always, also without --subvolume).

Units: PGalF positions are cMpc/h and masses Msun/h; the FoF header field
"hubble" is H0 (69.33), so h = hubble / 100. All outputs are physical Msun,
kpc.

    python measure_halos.py \\
        --root-template "/gpfs/.../pgalf/gsmf_runs/run_{id}" --snapshot 274 \\
        --design design_gsmf_subgrid/design_parameters.json \\
        --out-dir halos_measured_subgrid

Needs the pgalf_swift reader (read_pgalf_catalog.py with FoFMembers,
subhalo_max_sink_mass, fof_rows_of_hosts; --pgalf-repo). Reads ~2 GB per run:
run it in a batch job (run_measure_halos.sbatch).
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml

import subvolume

RHO_CRIT0_H2 = 2.77536627e11          # critical density today / h^2 [Msun Mpc^-3]
COLUMNS = ["host_id", "fof_row", "m_fof", "m200c", "r200c_kpc", "m500c", "r500c_kpc",
           "mgas500_all", "mgas500_hot", "fgas500_all", "fgas500_hot", "mstar_ap", "mbh",
           "so_truncated", "x_cmpc_h", "y_cmpc_h", "z_cmpc_h", "octant"]


def parse_bins(spec):
    lo, hi, step = (float(x) for x in spec.split(":"))
    return np.round(np.arange(lo, hi + 1e-9, step), 6)


def so_radius(r, m_cum, rho_thr):
    """First radius (going outward) where the mean enclosed density drops below
    rho_thr, interpolated in log between particles. r, m_cum sorted, physical.
    Returns (R, M, truncated)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = m_cum / (4.0 / 3.0 * np.pi * r ** 3)
    start = max(1, min(10, len(r) - 1))       # skip the noisy innermost particles
    # First DOWNWARD crossing: rho[k-1] >= rho_thr > rho[k]. If the centre lies
    # in a hole (the mean density first rises outward), the low inner points
    # are not a crossing; interpolating there extrapolated R without bound.
    above = rho >= rho_thr
    cross = np.flatnonzero(above[start - 1:-1] & ~above[start:])
    if len(cross) == 0:
        if np.all(above[start:]):             # dense out to the last member
            return float(r[-1]), float(m_cum[-1]), True
        return float("nan"), 0.0, True        # never above rho_thr: no SO radius
    k = start + int(cross[0])
    lr0, lr1 = np.log(r[k - 1]), np.log(r[k])
    ld0, ld1 = np.log(rho[k - 1]), np.log(rho[k])
    t = (np.log(rho_thr) - ld0) / (ld1 - ld0) if ld1 != ld0 else 0.0
    R = float(np.exp(lr0 + t * (lr1 - lr0)))
    M = float(rho_thr * 4.0 / 3.0 * np.pi * R ** 3)
    return R, M, False


def measure_run(root, snapshot, args, rp):
    step = f"{snapshot:05d}"
    d = Path(root) / "FoF_Data" / f"FoF.{step}"
    hdr, fof = rp.read_fof_catalog(d / f"FoF_halo_cat.{step}")
    hosts, subs, host_ids = rp.read_galaxy_catalog(d / f"GALCATALOG.LIST.{step}")
    h = hdr["hubble"] / 100.0 if hdr["hubble"] > 2.0 else hdr["hubble"]
    a = hdr["anow"]
    z = 1.0 / a - 1.0
    box = hdr["box_size"]                                     # cMpc/h
    E2 = hdr["omega_m"] * (1 + z) ** 3 + hdr["omega_l"] + (1 - hdr["omega_m"] - hdr["omega_l"]) * (1 + z) ** 2
    rho_c = RHO_CRIT0_H2 * h ** 2 * E2                        # physical Msun / Mpc^3

    mem = rp.FoFMembers(d / f"FoF_member_particle.{step}", fof)
    rows = rp.fof_rows_of_hosts(fof, hosts)
    if np.any(rows < 0):
        raise SystemExit(f"{d}: {np.sum(rows < 0)} GALCATALOG hosts not found in FoF_halo_cat")
    centres = rp.galcenter_positions(d / f"GALFIND.CENTER.{step}", d / f"GALCATALOG.LIST.{step}",
                                     component="dmhalo")
    bh_sub = rp.subhalo_max_sink_mass(d / f"GALFIND.DATA.{step}")

    nsub = hosts["nsub"].astype(np.int64)
    first = np.concatenate(([0], np.cumsum(nsub)))
    m_fof = hosts["totm"] / h
    sel = np.flatnonzero((m_fof > args.min_fof_mass) & (nsub > 0))
    ap = args.aperture_kpc / 1000.0                           # physical Mpc
    out = []
    for hid in sel:
        s0, s1 = first[hid], first[hid + 1]
        cen = s0 + int(np.argmax(subs["totm"][s0:s1]))
        c = centres[cen]
        if not np.all(np.isfinite(c)):
            c = np.array([subs["x"][cen], subs["y"][cen], subs["z"][cen]])
        c = np.mod(np.asarray(c, dtype=np.float64), box)
        if args.subvolume is not None and not subvolume.in_subvolume(
                c, box, args.subvolume, args.subvolume_split)[0]:
            continue
        octant = next(k for k in range(8) if subvolume.in_subvolume(c, box, k, 2)[0])
        p = mem.particles(int(rows[hid]))

        def dist(pos):
            dx = pos - c
            dx -= box * np.round(dx / box)
            return np.sqrt((dx * dx).sum(axis=1)) * a / h       # physical Mpc

        r_all = np.concatenate([dist(p[k + "_pos"]) for k in ("dm", "gas", "star", "sink")])
        m_all = np.concatenate([p[k + "_mass"] for k in ("dm", "gas", "star", "sink")]) / h
        o = np.argsort(r_all)
        r_s, m_cum = r_all[o], np.cumsum(m_all[o])
        r200, m200, t200 = so_radius(r_s, m_cum, 200.0 * rho_c)
        r500, m500, t500 = so_radius(r_s, m_cum, 500.0 * rho_c)
        rg = dist(p["gas_pos"])
        gin = rg < r500
        mg_all = float(p["gas_mass"][gin].sum() / h)
        mg_hot = float(p["gas_mass"][gin & (p["gas_temp"] > args.hot_tmin)].sum() / h)
        mstar_ap = float(p["star_mass"][dist(p["star_pos"]) < ap].sum() / h)
        f_all, f_hot = (mg_all / m500, mg_hot / m500) if m500 > 0 else (np.nan, np.nan)
        out.append([int(hid), int(rows[hid]), float(m_fof[hid]), m200, r200 * 1e3, m500, r500 * 1e3,
                    mg_all, mg_hot, f_all, f_hot, mstar_ap, float(bh_sub[cen] / h),
                    int(t200 or t500), float(c[0]), float(c[1]), float(c[2]), octant])
    return {"h": h, "z": z}, out


def binned_median(logx, logy, edges, min_count, n_boot, rng):
    """Median of logy in bins of logx; error = bootstrap std of the median."""
    cen, med, err, cnt = [], [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        y = logy[(logx >= lo) & (logx < hi)]
        if len(y) < min_count:
            continue
        boots = np.median(rng.choice(y, size=(n_boot, len(y)), replace=True), axis=1)
        cen.append(0.5 * (lo + hi)); med.append(float(np.median(y)))
        err.append(float(np.std(boots))); cnt.append(len(y))
    return np.array(cen), np.array(med), np.array(err), np.array(cnt)


def write_yaml(path, relation, logx, logy, logerr, counts, x_units, y_units, z, h, comment):
    """swiftemulator `lines: median:` file. Values are LINEAR; the log error is
    stored as asymmetric linear [lower, upper] = [y - y*10^-e, y*10^e - y] so
    that load_pipeline_outputs(log_dependent=...) recovers +-e in log10."""
    y = 10.0 ** logy
    e = np.maximum(logerr, 1e-3)
    lower, upper = y - y * 10.0 ** (-e), y * 10.0 ** e - y
    data = {relation: {
        "lines": {
            "median": {"centers": [float(v) for v in 10.0 ** logx], "centers_units": x_units,
                       "values": [float(v) for v in y], "values_units": y_units,
                       "scatter": [[float(v) for v in lower], [float(v) for v in upper]]},
            "histogram": {"centers": [float(v) for v in 10.0 ** logx],
                          "values": [int(v) for v in counts]},
        },
        "metadata": {"redshift": float(z), "hubble": float(h), "comment": comment},
    }}
    path.write_text(yaml.safe_dump(data, sort_keys=False))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pgalf-repo", type=Path, default=Path("/home/dbi224/opt/pgalf_swift"))
    p.add_argument("--root-template", required=True, help='PGalF output dir per run, with "{id}"')
    p.add_argument("--snapshot", type=int, required=True)
    p.add_argument("--design", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--runs", default=None, help="comma-separated run ids (default: all in the design)")
    p.add_argument("--min-fof-mass", type=float, default=10 ** 11.3, help="[Msun]")
    p.add_argument("--aperture-kpc", type=float, default=50.0, help="central M* aperture [pkpc]")
    p.add_argument("--hot-tmin", type=float, default=10 ** 5.5,
                   help="temperature cut [K] for the 'hot' gas column (the 'all' column has none)")
    p.add_argument("--bh-mhalo-bins", default="11.5:13.75:0.25", help="log10 M200c edges lo:hi:step")
    p.add_argument("--fgas-bins", default="12.0:13.5:0.5",
                   help="log10 M500c edges lo:hi:step (0.5 dex: a 25 cMpc box has only a few haloes above 1e12.5)")
    p.add_argument("--fgas-gas", choices=("all", "hot"), default="all",
                   help="gas counted in f_gas,500 for the emulator file (all = as IllustrisTNG)")
    p.add_argument("--subvolume", type=int, default=None,
                   help="box-size test: keep only haloes whose centre lies in cube K "
                        "(0..split^3-1) of the box; see subvolume.py")
    p.add_argument("--subvolume-split", type=int, default=2,
                   help="cubes per box side for --subvolume (default 2: 8 octants)")
    p.add_argument("--min-count", type=int, default=3)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()
    if args.subvolume is not None:
        try:
            subvolume.check(args.subvolume, args.subvolume_split)
        except ValueError as e:
            p.error(str(e))
    sub_txt = ("" if args.subvolume is None else
               "; " + subvolume.describe(args.subvolume, args.subvolume_split))

    sys.path.insert(0, str(args.pgalf_repo))
    import read_pgalf_catalog as rp

    design = json.loads(args.design.read_text())
    ids = args.runs.split(",") if args.runs else sorted(design, key=int)
    for sub in ("halos", "bh_mhalo", "fgas"):
        (args.out_dir / sub).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    bh_edges, fg_edges = parse_bins(args.bh_mhalo_bins), parse_bins(args.fgas_bins)

    for rid in ids:
        root = Path(args.root_template.format(id=rid))
        if not (root / "FoF_Data" / f"FoF.{args.snapshot:05d}").exists():
            print(f"run {rid}: no PGalF output for snapshot {args.snapshot} in {root}, skipped")
            continue
        meta, rows = measure_run(root, args.snapshot, args, rp)
        with open(args.out_dir / "halos" / f"run_{rid}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(COLUMNS)
            w.writerows(rows)
        t = {c: np.array([r[i] for r in rows], dtype=float) for i, c in enumerate(COLUMNS)}

        ok = (t["mbh"] > 0) & (t["m200c"] > 0)
        x, y, e, n = binned_median(np.log10(t["m200c"][ok]), np.log10(t["mbh"][ok]), bh_edges,
                                   args.min_count, args.n_boot, rng)
        write_yaml(args.out_dir / "bh_mhalo" / f"run_{rid}.yml", "bh_mass_halo_mass", x, y, e, n,
                   "Solar_Mass", "Solar_Mass", meta["z"], meta["h"],
                   "median M_BH (most massive BH of the central subhalo) vs M200c, centrals" + sub_txt)
        fcol = "fgas500_" + args.fgas_gas
        ok = (t[fcol] > 0) & (t["m500c"] > 0)
        xf, yf, ef, nf = binned_median(np.log10(t["m500c"][ok]), np.log10(t[fcol][ok]), fg_edges,
                                       args.min_count, args.n_boot, rng)
        write_yaml(args.out_dir / "fgas" / f"run_{rid}.yml", "gas_fraction_halo_mass", xf, yf, ef, nf,
                   "Solar_Mass", "dimensionless", meta["z"], meta["h"],
                   f"median f_gas,500 ({args.fgas_gas} gas within R500c) vs M500c, centrals" + sub_txt)
        ntr = int(t["so_truncated"].sum())
        nno = int(np.sum(~(t["m200c"] > 0)))
        print(f"run {rid}: z={meta['z']:.3f} {len(rows)} halos (M_FoF > {args.min_fof_mass:.2g}),"
              f" {ntr} SO-truncated ({nno} without M200c); bh_mhalo {len(x)} bins, fgas {len(xf)} bins;"
              f" M500/M200 median {np.nanmedian(np.where(t['m200c'] > 0, t['m500c'] / np.where(t['m200c'] > 0, t['m200c'], 1.0), np.nan)):.2f}")
    if sub_txt:
        print(sub_txt[2:])
    print(f"wrote {args.out_dir}/{{halos,bh_mhalo,fgas}}/")


if __name__ == "__main__":
    main()
