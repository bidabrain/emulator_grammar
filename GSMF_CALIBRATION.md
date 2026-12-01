# z=0 GSMF 标定工作流 (dual-channel SN feedback + spin-jet AGN)

用 SWIFT-Emulator 标定 SWIFT-LRD 的 6 个 feedback 参数(Table 2,ColibrePressure
模型),目标是 25 Mpc 盒在 z=0 的 galaxy stellar mass function (GSMF)。

## 总览

```
 design_gsmf.py          SWIFT        run_pgalf_gsmf     measure_gsmf.py       calibrate_gsmf.py
┌──────────────┐   ┌──────────────┐   ┌──────────────┐   ┌──────────────────┐   ┌──────────────────┐
│ Latin 超立方 │ → │ 48 次模拟     │ → │ galaxy       │ → │ catalogue → GSMF │ → │ GP emulator →    │
│ 48×run_X.yml │   │ (每个 yml)   │   │ catalogue    │   │ emulator YAML    │   │ 对观测标定        │
└──────────────┘   └──────────────┘   └──────────────┘   └──────────────────┘   └──────────────────┘
   design_parameters.json ─────────────────────────────────────────────────────┘ (参数,log 空间)
```

## 快速上手(grammar 集群,从头到尾)

```bash
cd /gpfs/dbi224/swift_eagle_flamingo/calibration/emulator_grammar
# Stage 1  参数设计(只跑一次!重跑会重新采样并覆盖 design_gsmf/)
PYTHONPATH=. python design_gsmf.py templet.yml
# Stage 2  setup_runs.py 建 run 目录并提交 SWIFT;等所有 run 都输出同一个 z=0 snapshot(如 flamingo_0274.hdf5)
# Stage 3  PGalF,每个 run 一个 array task(约 30 分钟/run)
sbatch --array=0-47 run_pgalf_gsmf.sbatch
# Stage 4  每个 run、每个孔径的 GSMF(几秒/run,登录节点即可)
python measure_gsmf.py --pgalf-repo /home/dbi224/opt/pgalf_swift \
    --root-template "/gpfs/dbi224/swift_eagle_flamingo/pgalf/gsmf_runs/run_{id}" \
    --snapshot 274 --design design_gsmf/design_parameters.json \
    --out-dir gsmf_measured --aperture-kpc 0 50
# Stage 5  emulator + 标定(选一个孔径)
OMP_NUM_THREADS=4 PYTHONPATH=. python calibrate_gsmf.py \
    --design design_gsmf/design_parameters.json \
    --measured-dir gsmf_measured/ap_50kpc --out-dir calibration/ap_50kpc
```

看结果的顺序:
1. `calibration/ap_50kpc/summary.json` 里的 `loo_rms_dex`(emulator 留一法误差)。它要明显小于
   各 run 之间 GSMF 的差别、也小于 `--obs-sigma`,emulator 才可信。
2. `gsmf_training.png`(各 run 的 GSMF 是否把观测包住)、`loo_crosscheck.png`。
3. `calibration.png`、`mcmc_corner.png`、`summary.json` 的 `mcmc.median` / `p16` / `p84`。
4. `bestfit_mcmc_median.yml` 是填好 6 个参数的 SWIFT 参数文件,可直接再跑一次模拟验证。

**测试状态(2026-12-01)**:整条链在 6 点 Zdep pilot 上跑通(`SUFFIX=_Zdep`,run_4_Zdep 只到
z=0.05 被跳过,5 个 run):Stage 3 每个 run 23–29 分钟,Stage 4 每个 run 800–1400 个星系,
Stage 5 LOO rms 0.32 dex(offset 均值模型)。5 个点远少于 6 个参数需要的 ~48 个,这只验证代码,
不是标定结果。Zdep pilot 的测试命令:

```bash
sbatch --array=0-3,5 --export=ALL,SUFFIX=_Zdep run_pgalf_gsmf.sbatch
python measure_gsmf.py --pgalf-repo /home/dbi224/opt/pgalf_swift \
    --root-template "/gpfs/dbi224/swift_eagle_flamingo/pgalf/gsmf_runs/run_{id}_Zdep" \
    --snapshot 274 --out-dir gsmf_measured_Zdep --aperture-kpc 0 50
OMP_NUM_THREADS=4 PYTHONPATH=. python calibrate_gsmf.py \
    --measured-dir gsmf_measured_Zdep/ap_50kpc --out-dir calibration_Zdep_test/ap_50kpc
```

---

标定的 6 个参数(其余固定,定义在 `gsmf_parameters.py`):

| Table 2 符号 | yaml key                                             | 采样范围       | 采样方式 |
|-------------|------------------------------------------------------|---------------|---------|
| f_kin       | `EAGLEFeedback:SNII_f_kinetic`                       | [0, 1]        | 线性     |
| ΔT_SNe      | `EAGLEFeedback:SNII_delta_T_K`                       | 10^[6.5, 8.0] | **log** |
| f_E,min     | `EAGLEFeedback:SNII_energy_fraction_min`             | [0.05, 0.4]   | 线性     |
| f_E,max     | `EAGLEFeedback:SNII_energy_fraction_max`             | [0.4, 8.0]    | 线性     |
| P_pivot     | `EAGLEFeedback:SNII_energy_fraction_P_pivot_K_p_cm3` | 10^[2.5, 4.5] | **log** |
| M_seed      | `SPINJETAGN:subgrid_seed_mass_Msun`                  | 10^[4, 6]     | **log** |

> `f_E,min` / `f_E,max` 的区间故意不重叠(···0.4] 和 [0.4···),保证每个样本
> `f_E,min ≤ f_E,max`(ColibrePressure logistic 的要求)。

---

## 环境准备 (一次)

```bash
pip install swiftemulator          # 或在本 repo: pip install -e .
pip install "pyDOE==0.3.8"         # 注意:直接 pip install pyDOE 会装成错误的 'pydoe' 1.5.0
```

本 repo 目录本身就是 `swiftemulator` 源码。若没正式安装,运行时在命令前加
`PYTHONPATH=.`(下文命令里的 `PYTHONPATH=.` 均可在正式安装后省略)。

训练阶段还需要 `george`、`SALib`、`corner`、`emcee`。

---

## Stage 1 — 生成参数文件 (`design_gsmf.py`)

```bash
cd /Volumes/Elements/scratch/emulator
PYTHONPATH=. python3 design_gsmf.py [/path/to/base.yml]
```

- base 模板默认用 `./templet.yml`,也可用参数覆盖。模板里 `SNII_energy_fraction_model`
  必须是 `ColibrePressure`。
- 产出到 `design_gsmf/`:
  - `run_0.yml … run_47.yml` — 48 个 SWIFT 参数文件(base + 覆盖那 6 个 key)
  - `design_parameters.json` — 48 组参数值(**采样空间**,log 参数存的是 log10 值)
  - `design_gsmf_corner.png` — 采样分布图
- 要改采样数,编辑 `design_gsmf.py` 顶部的 `number_of_simulations`;要改参数名 / 范围 /
  log 采样,编辑 `gsmf_parameters.py`(`SPEC`、`TRANSFORMS`),Stage 5 也从这里读,两边自动一致。

> ⚠ 重复运行会**重新随机采样并覆盖** `run_*.yml` 和 `design_parameters.json`。
> 一旦开始用某批文件跑模拟,就别再跑这个脚本,否则参数和模拟对不上。

---

## Stage 2 — 跑 SWIFT (你在集群上做)

对 48 个 `run_X.yml` 各跑一次 SWIFT 到 z=0。每次模拟放在各自的输出目录,
z=0 的 snapshot 号对所有 run 相同(由 `output_list.txt` 决定)。

---

## Stage 3 — 跑 galaxy finder (pgalf)

对每个 run 的 z=0 snapshot 跑 pgalf,得到 galaxy catalogue。参考
`pgalf_swift_grammar/run_pgalf.sh` 和其中的 `*.sbatch`:

```bash
./run_pgalf.sh -i <sim_dir> -o <out_dir> -s <snap> -n 64 -N 4 -m "srun -n"
```

产出 `<out_dir>/FoF_Data/FoF.<NNNNN>/GALCATALOG.LIST.<NNNNN>`(二进制,
每个 galaxy 含 `mstar`,单位 Msun/h)。

**批量跑(推荐)**:`run_pgalf_gsmf.sbatch` 每个 array task 处理一个 run,自动取该 run 目录里
最后一个 `flamingo_XXXX.hdf5`,跑 PGalF 全部 4 步,输出到 `$PGALF_OUT/run_<id><SUFFIX>/`:

```bash
sbatch --array=0-47 run_pgalf_gsmf.sbatch                              # gsmf_runs/run_X
sbatch --array=0-5  --export=ALL,SUFFIX=_Zdep run_pgalf_gsmf.sbatch     # gsmf_runs/run_X_Zdep
```

默认 `RUNS_DIR=/gpfs/dbi224/swift_eagle_flamingo/calibration/gsmf_runs`、
`PGALF_OUT=/gpfs/dbi224/swift_eagle_flamingo/pgalf/gsmf_runs`,可用 `--export` 覆盖。
每个 run 4 rank、64 GB,z=0 一个 snapshot 约 30 分钟。**提交前确认每个 run 都已跑到 z=0**
(最后一个 snapshot 号要相同,Stage 4 只认一个 `--snapshot`)。

> **必须用 pgalf_swift ≥ `6921243`。** 之前的 gfind 在 `Find_Near`(`nnost.c` 的 `INSERT`)里
> 有差一错误:粒子数 < 10⁵ 的 FoF halo 拿到的 32 近邻是错的,多密度峰的 halo 整个被丢掉
> (colibre_subsf z=0 丢了 18% 的 FoF 恒星质量,GSMF 在 10^8.5–10.5 偏低约 0.15 dex)。
> 旧的 catalogue 只需重跑 `-S gfind,galcenter`。

> pgalf 的宇宙学是**编译期硬编码**(`#define REQUIRED_OMEGA_M/…/_H0`),换宇宙学要改
> C 源码重编译。本标定里 48 个 run 宇宙学相同,无需改动。

> **必须用 pgalf_swift_grammar ≥ `2570de6`(并重新编译 NewDD)。** SWIFT snapshot 的
> 长度/质量不带 h,h 只存在 `/Cosmology/h`;旧版 NewDD 读不到它,默认 h=1,导致
> catalogue 实际是 cMpc / Msun(FoF `box_size` = BoxSize,而不是 BoxSize×h)。
> 由此测出的 GSMF:φ 偏低约 0.48 dex、M* 偏高约 0.16 dex、孔径只有标称的约 0.69 倍。
> 用旧 NewDD 跑过的 run 需从 NewDD 起重跑(输出到新目录,不要在旧目录上用 `-r`),
> 再重新测 GSMF。详见 `pgalf_swift_grammar/NewDD/NOTE_SWIFT_h_units.md`。
> 注意 FoF 头里的 `hubble`(69.33)是编译期写死的,不能用来判断。

---

## Stage 4 — 测量 GSMF (`measure_gsmf.py`)

把每个 run 的 pgalf catalogue 转成 emulator 要的 GSMF YAML。

```bash
cd /Volumes/Elements/scratch/emulator
python3 measure_gsmf.py \
  --pgalf-repo    /Volumes/Elements/scratch/pgalf_swift_grammar \
  --root-template "/你的/pgalf输出/run_{id}" \
  --snapshot      <z=0 snapshot 号> \
  --design        design_gsmf/design_parameters.json \
  --out-dir       gsmf_measured
```

- `--root-template` 里的 `{id}` 会被替换成 run id("0"…"47"),按你的实际目录布局填。
- run id 从 `design_parameters.json` 读,**和 emulator 的参数 key 一一对应**。
- 还没被 pgalf 处理的 run 会列为 MISSING 并跳过,可增量重跑。
- `--aperture-kpc`(默认 `50`):M* 取 3D 50 proper-kpc 孔径内的恒星质量(COLIBRE/观测约定,
  从 `GALFIND.DATA` 读);`0` = catalogue 的 total bound M*。可一次给多个值
  (如 `--aperture-kpc 0 30 50 100`),每个 run 的 `GALFIND.DATA` 只读一遍,结果分别写到
  `gsmf_measured/ap_<X>kpc/`(0 → `ap_total/`);训练时选其中一个目录。
- `--pgalf-repo` 需 ≥ `3d0b545`(自动识别 `GALFIND.DATA` 记录长度;旧版写死长度,
  NCHEM/NDUST 编译下会报 `Truncated subhalo header`),多孔径需 ≥ `ba53e2d`;
  版本不够时脚本会直接报错提示 `git pull`。
- **单位自检**:每个 run 测量前,脚本把 FoF 的 `box_size` 和 `run_pgalf.sh` 链接的
  `<root>/snap_XXXX.hdf5` 里的 `BoxSize × h` 比对;若是旧 NewDD 产物(box_size = BoxSize)
  或两者都对不上,直接报错停止,不写 YAML。找不到该链接(或没有 `h5py`)的 run 会列为
  "little-h check SKIPPED";`--skip-h-check` 可关闭此检查。
- `--center com|galcenter`(默认 `com`):孔径中心。`com` = subhalo 所有粒子的质心;
  `galcenter` = GalCenter 输出的恒星中心(`GALFIND.CENTER`,需跑过 galcenter 阶段),
  缺失的 subhalo 回退到质心。`galcenter` 更接近观测做法,能避免质心偏离恒星主体时
  孔径漏掉恒星。
- **Zoom-in 模拟**:只有高分辨区域里有 galaxy,φ 必须按高分辨区域的体积归一化。
  用 `--volume-frac F`(φ 用 `F × 盒子体积`,如 1/4 × 1/4 × 1 的高分辨长条为 1/16;
  若扣掉边缘污染层则更小),否则 φ 会低 1/F 倍。`--max-lowres-frac F` 去掉低分辨 DM
  质量占比超过 F 的 galaxy(两种 finder 都支持;`0` = 只保留完全未污染的)。两者默认
  关闭,即均匀周期盒。
- **改用 HBT-HERONS**(`--finder hbt --hbt-repo <HBT-HERONS-GRAMMAR>`):Stage 3 改跑
  `HBT-HERONS-GRAMMAR/grammar/run_hbt.sh`(要求 SWIFT 每个 snapshot 都带 FoF 的
  `FOFGroupIDs`,且需从早期 snapshot 一路跑到 z=0,详见该 repo 的 README),
  `--root-template` 指向各 run 的 HBT 输出目录。YAML 格式和单位不变;galaxy = HBT 自束缚
  subhalo(≥20 个束缚粒子),M* 只算束缚恒星,孔径中心默认为最束缚粒子
  (`--center mostbound`,也可 `com`)。HBT 从 SWIFT 元数据读 h 和单位,不需要 little-h 自检。
  两种 finder 的结果请写到不同的 `--out-dir`。
- 产出 `gsmf_measured/run_X.yml`,结构:

```yaml
stellar_mass_function:
  lines:
    mass_function:
      centers:       [...]          # M* bin 中心 (线性 Msun)
      centers_units: Solar_Mass
      values:        [...]          # phi (线性 Mpc^-3 dex^-1)
      values_units:  "1/Mpc**3"
      scatter:       [...]          # phi 的 Poisson 误差 (线性)
    histogram:
      values:        [...]          # 每个 bin 的 galaxy 原始计数 (仅参考)
```

**单位**:pgalf 全程 h-单位;本脚本统一转成**物理单位**(除掉 h,Msun / Mpc⁻³),
以便下一步直接和观测(Baldry+2012 / Driver+2022,物理 Msun)对齐,不用再绕 h。

---

## Stage 5 — 训练 + 标定 (`calibrate_gsmf.py`)

读入参数与某一孔径的 GSMF,训练 GP emulator,再对 Driver+2022 的 z=0 GSMF 做
penalty 扫描 + emcee MCMC:

```bash
PYTHONPATH=. python calibrate_gsmf.py \
  --design       design_gsmf/design_parameters.json \
  --measured-dir gsmf_measured/ap_50kpc \
  --out-dir      calibration/ap_50kpc
```

- **数据**:`--measured-dir` 里有 `run_<id>.yml` 的 run 才参与训练,缺的列为 missing。
  只有 1 个 galaxy 的 bin(log 误差无穷)自动丢掉,再只保留 `--fit-range` 内的 bin
  (默认 log10 M* = 8.5–11.0 Msun,下限要高于 32 个星粒子的分辨率极限)。
- **Emulator**:`swiftemulator` 的 `GaussianProcessEmulator`,输入 (log M*, 6 个参数,采样空间),
  输出 log φ;`--mean-model` 先拟合一个均值面,GP 只拟合残差。默认 `auto`:run 数 ≥ 2×参数数时用
  `linear`,否则用 `offset`(常数)。点太少时线性面在 7 维里外推失控:Zdep 测试(5 个 run)用 linear
  时 LOO rms = 35 dex,用 offset 是 0.32 dex。
  会做 **leave-one-out 交叉检验**(每个 run 用其余 run 训练后预测),rms 写进 `summary.json`,
  这是判断 emulator 是否可信的主要指标。
- **Penalty 扫描**:在先验盒子里均匀撒 `--n-scan` 个点,用 swiftemulator `L2PenaltyCalculator`
  的公式 `min(((obs − model)/offset)², 1)` 在拟合范围上取平均(`--penalty-offset`,默认 0.2 dex)。
- **MCMC**:emcee,先验为参数盒子内均匀分布,似然为 log φ 上的高斯,方差 = emulator 方差 +
  `--obs-sigma²`(默认 0.1 dex);walker 从 penalty 最优点附近出发。
- **观测**:Driver+2022 GAMA DR4 双 Schechter(H0=70),按 `--hubble`(默认 0.6933)换算
  (M ∝ h⁻², φ ∝ h³),和 Stage 4 的物理单位一致。
- **产出**:`summary.json`(使用的 run、LOO rms、penalty 最优点、MCMC 16/50/84%,
  采样空间和 SWIFT 线性值都有)、`penalty_scan_top.csv`、`loo_crosscheck.csv`、`mcmc_chain.npz`、
  `bestfit_penalty.yml` / `bestfit_mcmc_median.yml`(`--base-yml` 换上 6 个参数,可直接跑 SWIFT 验证),
  图 `gsmf_training.png`、`loo_crosscheck.png`、`calibration.png`、`mcmc_corner.png`。
- run 数少于 2×参数数时脚本会警告:那时结果只用来测试流程,不能当标定结果。
- 在登录节点上跑请限制线程(`OMP_NUM_THREADS=4`);48 个 run 时 MCMC 更慢,建议放进 Slurm。

> ⚠ **swiftemulator 的坑**:`load_pipeline_outputs` 若同时传 `histogram_for_error`
> 和 `log_dependent`,values 不会被取 log(`swift.py:155` 被跳过),得到"线性值 + log
> 误差"的不一致数据。`calibrate_gsmf.py` 用文件里的 `scatter` 字段 + `sanitize_output=True`,
> 不用 `histogram_for_error`。

---

## 关键文件

| 文件 | 作用 |
|------|------|
| `design_gsmf.py`             | Stage 1:Latin 超立方 → 48 个 SWIFT 参数文件 |
| `gsmf_parameters.py`         | 6 个标定参数的名字 / 范围 / log 变换(Stage 1 和 5 共用) |
| `run_pgalf_gsmf.sbatch`      | Stage 3:每个 run 的 z=0 snapshot 跑 PGalF(job array) |
| `measure_gsmf.py`            | Stage 4:pgalf catalogue → emulator GSMF YAML |
| `calibrate_gsmf.py`          | Stage 5:GP emulator + penalty 扫描 + MCMC,写出 best-fit SWIFT 参数文件 |
| `design_gsmf/`               | Stage 1 产物(run_*.yml, design_parameters.json, corner) |
| `gsmf_measured/`             | Stage 4 产物(每个 run 一个 GSMF YAML) |
| `calibration/`               | Stage 5 产物(按孔径分子目录) |
| `templet.yml`                | SWIFT base 模板(ColibrePressure) |
