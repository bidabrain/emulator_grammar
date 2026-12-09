"""
Sub-volume selection for the box-size test (measure_gsmf.py / measure_halos.py
--subvolume).

The periodic box is cut into n x n x n equal cubes (n = --subvolume-split,
default 2, i.e. 8 octants). Cube k has integer coordinates
    ix = k % n,  iy = (k // n) % n,  iz = k // n**2
and contains the points with  i * L/n <= x < (i+1) * L/n  on each axis.
An object (galaxy, halo) belongs to the cube that contains its centre; its own
properties are still measured from all its particles, across the cube faces.
The number density of a mass function is then normalised by L^3 / n^3.

The cubes are not independent periodic boxes (they keep the large-scale modes
of the parent box), but they hold the number of galaxies and haloes of a box
of side L/n, which is what sets the statistical constraint.
"""

import numpy as np


def check(index, split):
    """Raise ValueError unless 0 <= index < split**3 and split >= 2."""
    if split < 2:
        raise ValueError(f"--subvolume-split must be >= 2, got {split}")
    if not 0 <= index < split ** 3:
        raise ValueError(f"--subvolume must be in 0..{split ** 3 - 1} for "
                         f"--subvolume-split {split}, got {index}")


def cube_of(index, split):
    """(ix, iy, iz) of cube `index`."""
    return index % split, (index // split) % split, index // split ** 2


def in_subvolume(pos, box, index, split=2):
    """Boolean mask: which rows of pos (N x 3, same length unit as box, any
    periodic image) lie in cube `index` of an split**3 division of the box."""
    check(index, split)
    pos = np.mod(np.atleast_2d(np.asarray(pos, dtype=np.float64)), box)
    cell = np.minimum((pos / (box / split)).astype(np.int64), split - 1)
    ix, iy, iz = cube_of(index, split)
    return (cell[:, 0] == ix) & (cell[:, 1] == iy) & (cell[:, 2] == iz)


def describe(index, split, box=None, unit=""):
    """Short human-readable description, e.g. for log lines and YAML metadata."""
    ix, iy, iz = cube_of(index, split)
    s = f"sub-volume {index} of {split ** 3} (cube ix,iy,iz = {ix},{iy},{iz}; volume 1/{split ** 3})"
    if box is not None:
        side = box / split
        s += (f", x in [{ix * side:g}, {(ix + 1) * side:g}), y in [{iy * side:g}, "
              f"{(iy + 1) * side:g}), z in [{iz * side:g}, {(iz + 1) * side:g}) {unit}").rstrip()
    return s
