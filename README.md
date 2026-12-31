# jetreflect — 液体射流反射角测量工具


## 1. 功能

| 功能 | 说明 |
|---|---|
| 任意朝向的反射面 | 不假设水平/竖直，不假设射流竖直、出流在右下 |
| 贴板掠出的出流 | 出流与板面只差 10–20° 也能分出来（用液柱中心**亮轴**） |
| 无出流帧 | 判 `none` 并单列计数，不混进平均 |
| 逐帧 QC | 每帧 `status / why / source / rms / n` 都留档 |
| 多数据集、多速度 | 每组一条基线、每组一个速度 |
| 出图与视频 | 汇总图、θr–θi、ρ–θi、θr/ρ–V、逐帧叠加 MP4 |


---
<img src="images\overlay_.png" width="45%">

## 2. 安装与运行

```bash
conda create -n jetreflect python=3.11 -y
conda activate jetreflect
pip install -r requirements.txt        # numpy scipy opencv-python matplotlib
```


依赖：`numpy`、`scipy`、`opencv-python`、`matplotlib`；GUI 另需 `tkinter`（Anaconda 自带）。

---

## 3. 数据组织约定

```
<数据集根目录>/
├── jet_angle_config.json      全局参数（首次运行自动生成）
├── <组 A>/                    一个组 = 一个文件夹
│   ├── xxx_00000000.tif       该组的全部图像（顺序即帧号）
│   ├── xxx_tif.txt            相机元数据
│   ├── baseline.json          反射面 + 速度 + 直径（人工）
│   └── jet_angle/             测量输出（自动生成）
├── <组 B>/
└── sample/                    每组一张汇总叠加图（自动生成）
```

* 组 = 根目录下的**一级子文件夹**；`skip_dirs`（默认 `sample, jet_angle, results, _summary`）里的不算组。
* 组内图像按**文件名排序**当帧号；少于 `min_frames`（默认 20）张的文件夹会被跳过。
* 图像格式：`.tif/.tiff/.bmp/.png`（8 bit 或 16 bit 均可，内部统一转 8 bit）。
* 路径可含**中文和空格**（读写走 `np.fromfile + cv2.imdecode`）。

---

## 4. 工作流总览

| 步 | 脚本 | 作用 | 交互 | 产出 |
|---|---|---|---|---|
| 1 | `01_mark_baseline.py` | 标反射面（一组一条线） | **是** | `baseline.json.line` |
| 2 | `02_measure.py` | 逐帧测量 θi/θr/ρ（可抽样） | 否 | `<组>/jet_angle/*` |
| 3 | `03_review.py` | 看图签核，**并直接写出汇总数据** | **是** | `qc.json` + 根目录 `jet_angle_summary.csv/json` |
| 4 | `04_report.py` | **只画图**：`fig_summary.png` + 每组 `sample/*.png` | 否 | 图片 |
| 5 | `05_calibrate.py` | px/mm 标定（可选，We 需要） | **是** | `config.px_per_mm` |
| 6 | `06_mark_diameter.py` | 标初始射流直径 D（一组一次） | **是** | `baseline.json.jet_diameter_*` |
| 7 | `07_set_velocity.py` | 登记每组射流速度 + 针管内径，并自动算流量 | 否 | `baseline.json.velocity_mps / needle_id_mm / flow_rate_mlmin` |
| 8 | `08_jet_physics.py` | We / We⊥ / Re | 否 | `<组>/jet_physics.json` |
| 9 | `09_plot_rho.py` | θr / ρ / dθr/dθi ~ θi | 否 | `fig_rho_vs_theta_i.png` 等 |
| 10 | `10_plot_single.py` | θr–θi、ρ–θi 单张图 | 否 | `fig_single_*.png` |
| 11 | `11_plot_velocity.py` | θr / ρ ~ V | 否 | `fig_velocity_*.png` |
| 12 | `12_overlay_video.py` | 逐帧叠加视频（`--overlay jet/slip/both/none`） | 否 | `overlay.mp4` |
| 13 | `13_measure_slip.py` | 滑移长度（液膜沿板面长度）测量 | 否 | `<组>/slip_length/*` |
| 14 | `14_slip_report.py` | 滑移长度审核 + 汇总 | 否 | `slip_montage.png`、`slip_summary.*` |
| 15 | `15_rename_all.py` | 把各组文件夹改名为 `入射角_反射角_速度_备注` | 否 | 改名 + 同步各 json/csv 的 group |
| 16 | `16_set_meta.py` | 登记接触角 / 流量 / 针管内径（并刷新汇总） | 否 | `baseline.json` 的 `contact_angle_deg` / `flow_rate_mlmin` / `needle_id_mm` + 根目录 `jet_angle_summary.*` / `fig_summary.png` |
| 20 | `20_measure_contact_angle.py` | 接触角：框选液珠 → 逐帧测 → 拖动选有效范围 | 否 | `<图片文件夹>/result/*` |

* **1–4 是主链**：标线 → 测量 → 签核（顺带出表） → 出图。
  最小可用流程就是 **1 → 2 → 3 → 4**。
* **5/6/7 是“登记类”输入**，顺序随意，但都要在 8 之前做：
  px/mm、初始直径、射流速度。
* **9–14 是“出图/出片/附加量”类**，可以任意顺序、任意重复跑。
* 要 We/Re：**1 → 2 → 3 →（5、6、7）→ 8**。

```bash
D="D:\data\20261119_11group"

python scripts/01_mark_baseline.py "$D"                 # 交互标线
python scripts/02_measure.py "$D" --sample 5 --out jet_angle_sample --review
python scripts/02_measure.py "$D"                       # 全量
python scripts/03_review.py "$D"                        # 签核 + 出汇总表
python scripts/04_report.py "$D"                        # 只出图

python scripts/05_calibrate.py "$D" --px-per-mm 41.063  # 或交互点标尺
python scripts/06_mark_diameter.py "$D"                 # 交互标直径
python scripts/07_set_velocity.py "$D" --all            # 文件夹名即速度
python scripts/08_jet_physics.py "$D" --csv

python scripts/09_plot_rho.py "$D"
python scripts/10_plot_single.py "$D"
python scripts/11_plot_velocity.py "$D"
python scripts/12_overlay_video.py "$D\<组名>" --fps 30 --overlay both
python scripts/13_measure_slip.py "$D" --random 5
python scripts/14_slip_report.py "$D"
```

`run_all.py` = cli 的 `all`：测量 → 签核 → 汇总 → 出图
（基线必须已存在；`--no-review` 跳过交互签核）。

---

## 5. 脚本详解


### 1. `01_mark_baseline.py` — 标反射面

```bash
python scripts/01_mark_baseline.py "<根目录>"            # 全部组
python scripts/01_mark_baseline.py "<根目录>" --group 2.5
```

| 选项 | 作用 |
|---|---|
| `--group a,b` | 只标这些组 |
| `--frame-ratio 0.5` | 打开该组的第几帧（0–1） |

| 按键 | 作用 |
|---|---|
| 左键拖拽 / 左键点两下 | 拉一条**无限长**直线 |
| `U` / `Ctrl+Z` | 撤销 |
| `R` | 清空 |
| `N` / `P`、`→` / `←` | 下一帧 / 上一帧（只影响显示） |
| `J` / `K`、`↓` / `↑` | 下一组 / 上一组 |
| `S` / `Enter` | 保存并跳到下一组 |
| `Z` / `X`、滚轮 | 放大 / 缩小 |
| `F` | 全图 |
| 右键 / 中键拖拽 | 平移 |
| `Q` / `Esc` | 退出（已保存不丢） |

要点：画的是**反射面本身**（镜面过渡带中点 / 高光带中心），不是它的轮廓边。
线是**无向**的：`p1→p2` 与 `p2→p1` 等价；存盘同时写 `line: {a,b,c}`
（单位法线 `(a,b)`，`a·x + b·y + c = 0`），`tilt_deg` 折到 `(-90°, +90°]`。

`baseline.json` 全字段：

```json
{
  "schema": "jetreflect/baseline-2",
  "dataset": "20261112_8group",
  "group": "2.5",
  "image_size": [768, 576],
  "p1": [233.6, 0.0], "p2": [461.3, 575.0],
  "line": {"a": 0.9298, "b": -0.3681, "c": -217.23},
  "tilt_deg": 21.601,
  "frame": "MX-5 2058-1-M003-N000_00000100.tif",
  "source": "manual",
  "created": "2026-11-25T11:25:40+08:00",
  "operator": "31702",

  "velocity_mps": 2.5,                 // 07_set_velocity.py 写入
  "velocity_source": "folder",
  "velocity_updated": "2026-11-25T13:03:17",

  "jet_diameter_px": 25.0,             // 06_mark_diameter.py 写入
  "jet_diameter_mm": 0.6089,
  "diameter_p1": [372.1, 208.4],
  "diameter_p2": [397.1, 208.4],
  "diameter_frame": "..._00001000.tif",
  "diameter_px_per_mm": 41.063,
  "diameter_source": "manual",

  "jet_label": {                        // 02 --label 写入：哪条轴是入射
    "schema": "jetreflect/label-1", "frame": 1000,
    "theta_i": 53.35, "theta_r": 71.03, "picked": "B",
    "operator": "31702", "at": "2026-12-19T16:24:10+08:00"
  }
  "diameter_source": "manual",

  "jet_label": {                        // 02 --label 写入：哪条轴是入射
    "schema": "jetreflect/label-1", "frame": 1000,
    "theta_i": 53.35, "theta_r": 71.03, "picked": "B",
    "operator": "31702", "at": "2026-12-19T16:24:10+08:00"
  }
}
```

`p1/p2` 只用于显示；**真正的几何是 `line`**。`image_size` 用来在换相机/裁图后直接报错。

---

### 2. `02_measure.py` — 逐帧测量

```bash
python scripts/02_measure.py "<根目录>"                      # 全部组、每帧
python scripts/02_measure.py "<根目录>" --sample 5 --out jet_angle_sample --review
python scripts/02_measure.py "<根目录>" --group 2,2.5 --stride 2 --force
```

| 选项 | 作用 |
|---|---|
| `--group a,b` | 只算这些组（子串匹配） |
| `--stride 5` | 隔 5 帧算一张 |
| `--sample 5` | 每组均匀抽 5 帧 |
| `--frames 0,500,1000` | 显式指定帧号 |
| `--out jet_angle_sample` | 输出到 `<组>/jet_angle_sample/`，不动正式结果 |
| `--review` | 额外输出逐帧叠加图 + 每组 `check_sheet.png` |
| `--engine v2\|legacy` | 覆盖 config 里的引擎（legacy 只用于复现老数据） |
| `--workers N` | 并行线程（默认 1；2–4 略有帮助） |
| `--force` | 已有 `result.json` 也重算 |
| `--label` | 每组先弹一帧：A/B 两条轴，人工按 `A` / `B` 指定哪条是入射 |
| `--label-frame N` | 弹哪一帧（默认中间帧） |

**每组先人工指定一次“哪条是入射”**（防止入射/出流对调，`--label`）：

```bash
python scripts/02_measure.py "<数据集>" --label            # 先把所有组各弹一帧标好，再开测
python scripts/02_measure.py "<数据集>" --label --label-frame 1000
```

* 弹窗里红色标 **A**、绿色标 **B**，按 `A`＝A 是入射、按 `B`＝B 是入射（对调），`S` 跳过，`Q` 退出；
* **顺序**：先把选中这些组逐个弹一遍标完（每组一帧），全部标完才开始逐组测量；
* 选择写入 `<组>/baseline.json` 的 `jet_label`（含 `theta_i/theta_r`、帧号、操作人、时间）；
* 之后该组每一帧都用它作先验：两条轴若“反着”更符合先验，就自动交换后再算角度
  （`result.json` 每帧的 `swapped` 字段会记录）；不指定 `--label` 时若 baseline 里已有
  `jet_label` 也会自动使用；
* 同一组前后帧的射流方向大致不变，所以逐帧处理时还会用**上一帧的 (θi, θr)** 继续约束
  （单线程时；`--workers>1` 只用组先验）。

**单帧 / 几帧预览**（只看图，不写正式结果）——直接用 `02`，不需要额外脚本：

```bash
# 单个组目录、或数据集根目录都行
python scripts/02_measure.py "data/test" --frames 0 --out preview --review
python scripts/02_measure.py "<数据集>" --frames 0,1000 --group M004 --out preview --review
```

产出 `<组>/preview/`：`result.json`、`per_frame.csv`、`f<帧号>.png`（叠加图）、
`check_sheet.png`、`qc_montage.png`；正式目录 `jet_angle/` 不受影响，可反复跑。

---

### 3. `03_review.py` — 人工签核

```bash
python scripts/03_review.py "<根目录>" [--group a,b]
```

逐组显示 `qc_montage.png`（4 帧叠加），按键：`Y` 通过 / `N` 拒绝 / `S` 或 `Esc` 跳过 / `Q` 退出。
结果写 `<组>/jet_angle/qc.json`：

```json
{"schema": "jetreflect/qc-2", "approved": true, "operator": "31702",
 "at": "...", "montage": "qc_montage.png"}
```

签核完**顺手把汇总数据写出来**（`jet_angle_summary.csv/.json`），
所以 3 → 4 之间不用再跑别的；`approved` 也会填进表里。

---

### 4. `04_report.py` — 只画图

```bash
python scripts/04_report.py "<根目录>" [--group a,b] [--out jet_angle]
```

**不做测量、不重写数据**，只读 3 生成好的 `jet_angle_summary.json`：

* `fig_summary.png`：各组 θi/θr/ρ 柱状 + 点图（横轴＝组名）；
* `sample/<组>_overlay.png`：每组一张叠加图（`--group` 可只画部分组）。

数据表本身（`jet_angle_summary.csv` / `.json`）由 **3** 写出，列：

```
group, folder_path, contact_angle_deg, velocity_mps, flow_rate_mlmin,
needle_id_mm, n_frames, n_measured, n_valid, n_none, n_invalid, valid_ratio,
theta_i_mean/std/median, theta_r_mean/std/median,
angle_between_mean/std/median, rho_mean/std/median,
slip_px_mean, slip_mm_mean,
baseline_tilt_deg, px_per_mm, approved, operator, status
```

* `contact_angle_deg`（接触角，°）、`velocity_mps`（射流速度，m/s）、
  `flow_rate_mlmin`（流量，mL/min）、`needle_id_mm`（针管内径，mm）：
  来自 `<组>/baseline.json` 的同名字段（config 里也可以给默认值）；
  没登记就是**空**——用 `16_set_meta.py` 或 `07_set_velocity.py` 写进去；
* `theta_i_mean`（入射角）、`theta_r_mean`（反射角）：该组所有有效帧的平均；
* `slip_px_mean / slip_mm_mean`（滑动距离）：读 `<组>/slip_length/result.json`
  里有效帧的平均；没测过滑移就留空；
* `folder_path`：该组的文件夹绝对路径。

`status` 会自动标 `ok` 或 `low-validity(N none)`（有效率 < 50% 时）。

---

### 5. `05_calibrate.py` — px/mm 标定

```bash
python scripts/05_calibrate.py "<根目录>" --px-per-mm 41.063     # 直接给值
python scripts/05_calibrate.py "<根目录>" "<标尺图>" --mm 10      # 点两点 + 真实长度
python scripts/05_calibrate.py "<根目录>" --p1 410.6,300 --p2 820.6,300 --mm 10
```

写入 `config.px_per_mm` 与 `config.calibration`（图、两点、像素距离、真实长度、时间）。
**角度不需要它**；只有 D(mm)、We、Re 需要。

---

### 6. `06_mark_diameter.py` — 标初始射流直径

```bash
python scripts/06_mark_diameter.py "<根目录>" [--group a,b] [--frame-ratio 0.5]
python scripts/06_mark_diameter.py "<根目录>" --diameter-px 25.0     # 批量直接给值
```

| 按键 | 作用 |
|---|---|
| 左键点两点 | 量喷嘴出口**收缩后的液柱直径**（垂直于射流轴线） |
| `U` | 撤销 |
| `N` / `P` | 下一帧 / 上一帧 |
| `S` / `Enter` | 保存并跳到下一组 |
| `Q` | 退出 |

写入**原有**的 `baseline.json`（不动 `p1/p2/line`）：
`jet_diameter_px`、`jet_diameter_mm`、`diameter_p1/p2`、`diameter_frame`、
`diameter_px_per_mm`、`diameter_source`。

---

### 7. `07_set_velocity.py` — 登记射流速度 + 针管内径 → 流量

速度、针管内径**逐组**存进 `<组>/baseline.json`，测量之前就该填；流量自动算。

```bash
python scripts/07_set_velocity.py "<根目录>" --all --d 0.5   # 文件夹名当速度（0.6 / 1 / 1.5 / ...）
python scripts/07_set_velocity.py "<根目录>" --group 2.5 --v 2.5 --d 0.5
python scripts/07_set_velocity.py "<组目录>" --v 2.0 --d 0.5  # 单组
python scripts/07_set_velocity.py "<组目录>" --v 2.0          # 没给 --d：终端里问「针管内径 (mm)」
```

| 选项 | 作用 |
|---|---|
| `--all` | 所有组的名字必须能转成数字，直接当速度 |
| `--group a,b` | 只处理名字里含这些词的组（子串匹配） |
| `--v 2.5` | 指定速度（不给就用文件夹名） |
| `--needle-id 0.5` / `--d 0.5` | 针管内径（mm）；不给就沿用 baseline 已有值，再没有就在终端问一次 |
| `--dry-run` | 只打印要写什么，不落盘 |

写入字段（**不覆盖**其他字段）：

```json
"velocity_mps": 2.5,
"velocity_source": "folder",              // 或 "manual"
"needle_id_mm": 0.5,                      // 针管内径
"needle_id_source": "arg",                // 或 "baseline" / "manual"
"flow_rate_mlmin": 29.452,                // Q = π d²/4 · v（d mm，v m/s → mL/min）
"flow_source": "computed: Q = pi*(d/2)^2*v",
"velocity_updated": "2026-11-25T13:03:17",
"meta_updated": "2026-11-25T13:03:17"
```

流量公式：`Q [mL/min] = v [m/s] × 1000 [mm/s] × π(d/2)² [mm²] / 1000 × 60 = 60·v·π d²/4`。

速度优先级（`08_jet_physics.py`）：`--velocity` 命令 > `baseline.json.velocity_mps` >
`config.physics.velocity_ms` > 默认 2.0。

---

### 8. `08_jet_physics.py` — We / We⊥ / Re

```bash
python scripts/08_jet_physics.py "<根目录>" [--group a,b] [--csv]
python scripts/08_jet_physics.py "<根目录>" --velocity 2.0 --rho 998 --gamma 0.072 --mu 0.001002
```

| 选项 | 作用 |
|---|---|
| `--velocity` | 覆盖所有组的速度（默认取 baseline.json，再退回 config） |
| `--rho/--gamma/--mu` | 覆盖流体物性（20 °C 水：998 / 0.072 / 0.001002） |
| `--diameter-px` | 覆盖直径（测试用） |
| `--csv` | 另在根目录写 `jet_physics_summary.csv` |

公式（写进输出，避免口径歧义）：

```
We      = ρ V² D / γ
We_perp = ρ R (V cosθi)² / γ ,  R = D/2
Re      = ρ V D / μ
r       = tanθr / tanθi
```

输出 `<组>/jet_physics.json`（`schema: jetreflect/physics-2`）：

```json
{
  "config":  {"velocity_ms": 2.5, "velocity_source": "baseline.json",
              "rho_kg_m3": 998, "gamma_N_m": 0.072, "mu_Pa_s": 0.001002,
              "temperature_C": 20, "px_per_mm": 40.75,
              "diameter_px": 25.0, "diameter_mm": 0.6135,
              "diameter_source": "manual", "diameter_frame": "..."},
  "angles":  {"theta_i": 68.8, "theta_r": 75.3, "r": 1.48, "n_valid": 201},
  "results": {"We": 45.2, "We_perp": 6.9, "Re": 1524},
  "formulas": {...}
}
```

---

### 9. `09_plot_rho.py` — θr / ρ / 灵敏度 ~ θi

```bash
python scripts/09_plot_rho.py "<根目录>" [--out 目录] [--fit quadratic] [--min-dx 1.0]
```

* 读 `jet_angle_summary.csv`，按 θi 升序；
* 三张图：θr、ρ、dθr/dθi；
* 相邻两组的离散斜率：θi 间隔 < `--min-dx` 时跳过（图中粉色带标出）；
* `--fit none|linear|quadratic|cubic` 拟合曲线及其导数（默认二次）。

产出：`fig_rho_vs_theta_i.png`、`rho_vs_theta_i.csv`
（含 `gap_to_next_deg`、`dtheta_r_dtheta_i`、`note`）。

---

### 10. `10_plot_single.py` — 单张图（θr–θi、ρ–θi）

```bash
python scripts/10_plot_single.py "<根目录>" [--out 目录] [--fit none|quadratic]
```

两张独立的 PNG（默认不画拟合，`--fit` 才加），**同画布尺寸（7.4×4.6 in）、同横轴范围（20–80°）**：

* `fig_single_theta_r.png`：θr vs θi，误差棒＝组内逐帧标准差；
  **θi 轴 20–80°、θr 轴 20–90°**，都用 10° 主刻度 / 5° 副刻度，
  并画 `θr = θi`（镜面反射）虚线作参考。不作等比例（横纵一格在纸面上不等长，但都是 10°）。
* `fig_single_rho.png`：ρ vs θi，横轴同样 20–80°、10° 主刻度；纵轴为 ρ（约 0.7–6.5，1.0 一格），
  含 ρ=1（镜面反射）虚线。

两张都是 **1628×1011 px（220 dpi）**，横轴刻度对齐，可直接并排或上下叠放。

> 注：`09_plot_rho.py` 的三联图共用一条 θi 横轴（三张图宽度必须一致），
> 所以那张里的 θr 面板**没有**做等比例；要看"一格＝同样度数"的 θr–θi 图，
> 用 `10_plot_single.py` 的这张。

---

### 11. `11_plot_velocity.py` — θr / ρ ~ V

```bash
python scripts/11_plot_velocity.py "<根目录>" [--out 目录]
```

速度来源：`baseline.json.velocity_mps` → 组名（能转成数字时）。
有效率 < 20% 或有效帧 < 10 的组画成**空心灰标记**（如 0.9 m/s 的铺展组），不参与趋势解读。

产出：`fig_velocity_panels.png`（双联）、`fig_velocity_theta_r.png`、`fig_velocity_rho.png`。

θr 面板的**角度轴固定 20–90°、10° 主刻度**（与 `10_plot_single.py` 的 θr 轴一致）；
超出 90° 的点在顶边画白色三角并标数值，不会静默剪掉。

---

### 其它

`python -m jetreflect <子命令>` 与脚本等价：

| 子命令 | 等价脚本 |
|---|---|
| `info` | 列出组、帧数、基线、有效率、是否签核 |
| `mark` | `01_mark_baseline.py` |
| `measure` | `02_measure.py` |
| `review` | `03_review.py` |
| `report` | `04_report.py` |
| `all` | `02 + 04 + 03` |
| `calibrate` | `05_calibrate.py` |
| `import-legacy` | 导入旧版 `mirror_lines.json` |

`run_all.py` = cli 的 `all`：measure → report → review（`--no-review` 跳过签核）。

---

### 12. `12_overlay_video.py` — 带标注的 MP4

```bash
python scripts/12_overlay_video.py "<组目录>" [--out 视频.mp4|目录] \
    [--fps 30] [--scale 1.5] [--stride 1] [--start 0] [--end -1] \
    [--overlay jet|slip|both|none] [--slip-dir slip_length]
```

读 `<组>/jet_angle/result.json`（含每帧 `inc_line / ref_line / ref_seg / x_imp`），
在原始帧上叠：

| 颜色 | 元素 |
|---|---|
| 青色实线 | 基准面（反射面，贯穿整幅） |
| 琥珀色 | 入射轴 |
| 绿色 | 出流轴（只画拟合段 + 两端圆点） |
| 灰色虚线 | 法线 |
| 橙色圆点 | 冲击点 |
| 左下角 | 颜色图例 |

> 左上角的帧号/角度信息面板已去掉（`--no-panel` 参数也删了）。

`--overlay` 选择叠加内容：`jet`（默认，上面的射流元素）/ `slip`（滑移长度：品红卡尺=接触起点、红卡尺=脱离点，长度 = 两者沿板距离）/ `both` / `none`（只有原始帧）。
`--slip-dir` 指定滑移结果目录（默认 `<组>/slip_length`）。

`--out` 默认在**原组目录**下生成 `overlay.mp4`；也可以给一个目录（写 `<目录>/overlay.mp4`）、
给纯文件名（写在组目录下）、或给完整路径（如 `D:\videos\M008.mp4`）。
2001 帧、1.5×（960×720）、30 fps 约 2 分钟渲染，文件 30 MB 左右。
编码 `mp4v`（H.264 兼容容器），PowerPoint 可直接插入播放。

#### 12.1 `make_videos.bat` — 批量出视频（Windows，可改）

放在 `jetreflect/` 根目录（和 `scripts/` 同级）：

```bat
make_videos.bat "D:\data_cl\1.5ms-1"
```

- 遍历大组下所有含 `jet_angle\result.json` 的子文件夹，逐个调用 `12_overlay_video.py`；
- 视频写在**各小组文件夹里**，文件名 = `<组文件夹名>_overlay_fps30_s1.5_k1_jet.mp4`；
- 顶部可改：`ROOT_DEFAULT`（双击运行时的默认大组）、`PY`、`SCRIPT`、`FPS`、`SCALE`、
  `STRIDE`、`START`、`END`、`MODE`（jet/slip/both）、`EXTRA`（额外参数，如 `--workers 4`）、
  `TAG`（文件名里的参数标签）、`SKIP_EXISTING`（1=已有同名视频就跳过，0=覆盖）；
- 大组本身就是一个小组也能处理；失败的小组会汇总并在最后退出码 1。

---


### 13. `13_measure_slip.py` — 滑移长度

```bash
python scripts/13_measure_slip.py "<根目录或组目录>" \
    [--group a,b] [--frames 0,39] [--random 5] [--seed 0] \
    [--out slip_length] [--review] [--force] [--workers N]
```

**定义**（只有一个起点）：

* `slip_px / slip_mm`：**液体与板面的接触起点**（最上游端）→ **射流脱离板面**；
* `contact_up_px`：接触起点在冲击点上游多少 px；
* `u_start_px/u_end_px`（诊断）：接触起点、脱离点相对冲击点的 u 坐标。

* **接触起点（上游，与脱离点对称）**：从冲击点往上游扫，`_detach_state` 的状态
  靠近冲击点是 `attached`（射流贴板），再往上游是 `sep`（射流离开板面、中间有亮隙）；
  取最上游那段“持续 sep”（`gap_run/gap_win` 同样规则）的下游边界前一行 → `contact_up_px`；
  之前用“暗厚度 > 裸板+3”找上游，会把板面一条 6–10 px 的暗带当成液体、up 偏大，已改掉；
**脱离判据**（亮核判据来自 `v2._bright_axis`，脱离判据是本模块自己的）：

* 把画面转到板面竖直（同一个 `View`）；
* 每行取窗口 `ref_v = [3, 140]` 的截面（index 0 靠板面）；
* 阈值 `bg - cmin`（默认 `bg-30`）分暗段：**暗区分裂成 ≥ 2 段**（板面暗带 + 射流暗带）且中间是亮隙
  （宽 2–26 px、峰值 ≥ `bg - 40`，`core_contrast`）就算“射流离开板面”；
  只有 1 段（射流暗带和板面暗带连在一起）算“还贴着板”；
  更下游内/外暗边分开（3 段）时同样算已脱离；
* 亮隙 ≥ 2 px（`gap_min`），且在 20 行窗口（`gap_win`）里 ≥ 8 行（`gap_run`）如此；
* **脱离点 = 第一段持续分离的位置**（即截面暗带第一次分裂的那一行），写入 `u_first_sep`；
  但候选点后 `false_sep_win`（默认 60）行内若又出现连续 `attach_run`（默认 8）行的
  **贴板**（截面只有 1 段暗带），说明候选是冲击点附近射流波动/噪声造成的假分离，
  跳过它继续找（`_first_detach`）；两个参数可在 config 的 `slip` 里覆盖；
  > 历史：旧版用“亮隙 ≥ 8 px、连续 10 行”的阈值位置 → 会推向下游；再后来用射流内暗边
  > 拟合外推到板面线；现在按“暗带第一次分裂”取，22_74_1-5_concave 帧 1 = 60 px，
  > 与手工标注（~59 px）一致；63_73_1-5 的 10 帧（0.5%）脱离点闪回冲击点 → 加假分离过滤；
* 找不到分离段就退回旧的“膜厚法”（`source=film`），再不行记 `none`；
* **厚度测量**（`_thickness_vals`）：从基线往液体一侧数连续暗区，允许中间夹 ≤ `thick_gap`
  （默认 4 px）的亮——板面在液体一侧常有一条 2–4 px 的**镜面亮线**（灰度 ~195–210，
  正好在阈值 `bg-30`≈203 附近），基线画在板内几 px 时会把暗区截断、上游接触起点被认到冲击点
  （`contact_up_px=0`，滑移只剩下游一半）。`thick_gap` 可在 config 的 `slip` 里覆盖；
* **时间一致性**（`13_measure_slip`）：逐帧滑移与前后各 3 帧的中位数差 > max(8 px, 35%)
  的孤立跳变记为 `outlier=1`，汇总/统计（`pipeline._slip_means`、`14_slip_report`）跳过它。

其他：

* 基线用每组 `baseline.json`；`px_per_mm` 取 `diameter_px_per_mm` 或 config；
* 方向取入射射流在板面上的投影；冲击点优先用 `jet_angle/result.json` 的；
* **速度**：有 02 结果时直接用它的 `inc_line`/冲击点，不再每帧重追入射（约 49 → 13 ms/帧）；
  逐行扫描合并成一遍；`--workers N` 用多进程池（默认自动、最多 8；不可用则自动退回单进程）；
  运行时会显示进度条（帧数 / 百分比 / 帧率 / ETA；输出被重定向时每 40 帧打印一次）；
* `--review` 输出每帧叠加图 `f<帧号>.png`；
* 产出：`<组>/<out>/result.json`、`per_frame.csv`
  （`slip_px / slip_mm / contact_up_px / u_start_px / u_end_px / bare_px / dir / source / why`）、叠加图。

### 14. `14_slip_report.py` — 滑移长度审核 + 结论数据

```bash
python scripts/14_slip_report.py "<根目录或组目录>" [--group a,b] [--out slip_length]
```

* 读每组的 `slip_length/result.json`，把已有的 `f*.png` 拼成 `<组>/slip_length/slip_montage.png`（审核用）；
* 写根目录 `slip_summary.csv` / `.json`：每组 `n_frames / n_ok / n_none`，
  以及 `slip_px_mean ±std / slip_mm_mean ±std`（接触起点起，单一长度）；
* **每组图** `<组>/<out>/fig_slip_series.png`：左＝逐帧上流边界（接触起点）与下流边界（脱离点）
  散点 + 虚线均值，右＝两者分布直方图（和 `fig_timeseries.png` 同一风格）；
* **汇总图** `<根目录>/fig_slip_vs_theta_i.png`：滑移长度（接触起点起）对入射角 θi，
  误差棒为组内 std（横轴 20–80°）；
* `none` 不参与平均（只统计 `status == "ok"` 的帧）。

---

### 15. `15_rename_all.py` — 批量改组名

```bash
python scripts/15_rename_all.py "<根目录>" [--note 备注] [--notes notes.json] [--apply]
```

把根目录下每个组文件夹改成 **`入射角_反射角_射流速度_备注`**：
角度四舍五入取整；速度写成小数、**小数点用 `-` 代替**（`2` → `2-0`，`1.5` → `1-5`，`3.5` → `3-5`），
例如 `68_70_2-0_pillar`。

* 默认 **dry-run**（只打印旧名 → 新名），加 `--apply` 才真正改名；
* 改名前的检查（缺一项就跳过该组并说明）：
  * 已测且有汇总：`jet_angle/result.json` 有有效帧，且 `jet_angle_summary.csv` 里有该组的
    `theta_i_mean / theta_r_mean`；
  * 速度已写：`baseline.json.velocity_mps`；
  * px/mm 已标定：config 的 `px_per_mm` 或 `baseline.json.diameter_px_per_mm`；
* 备注：`--note` 给所有组一个统一备注（如 `pillar`）；`--notes notes.json` 逐组指定
  （JSON 对象：`{"旧组名": "备注"}`，优先于 `--note`）；
* 重名时**自动在备注后加 `_1`、`_2` …**（例：`68_70_2-0_pillar` / `68_70_2-0_pillar_1`；
  目标名和已有文件夹重名也一样加后缀）；
* 改名后同步：各 `baseline.json` / `jet_angle/result.json` / `slip_length/result.json` /
  `jet_physics.json` 的 `group` 字段；根目录 `jet_angle_summary.csv/json`、
  `slip_summary.csv/json` 的 `group`；`sample/<旧组>_overlay.png` 文件名。

---

### 16. `16_set_meta.py` — 登记接触角 / 流量 / 针管内径

```bash
python scripts/16_set_meta.py "<根目录或组目录>" \
    [--group a,b] [--contact-angle 60] [--flow-rate 12.5] [--needle-id 0.5] [--dry-run]
```

写进每组 `baseline.json`：`contact_angle_deg`（接触角，°）、`flow_rate_mlmin`（流量，mL/min）、
`needle_id_mm`（针管内径，mm），并记 `meta_source` / `meta_updated`。
只给哪一项就写哪一项；不给任何值则只打印当前登记情况。
写完后**自动刷新汇总**：调用 `pipeline.write_summary` + `write_summary_figure`，
覆盖根目录 `jet_angle_summary.csv/json` 和 `fig_summary.png`——等价于再跑一次 03/04 的汇总，
**不用另外跑汇总**；`--dry-run` 只打印、不写也不刷新。
（没登记的列仍为空；也可以在 `jet_angle_config.json` 里给整个数据集设默认值。）

---

### 20. `20_measure_contact_angle.py` — 接触角（独立工具）

```bash
python scripts/20_measure_contact_angle.py "<图片文件夹>" [--roi x0,y0,x1,y1] \
    [--range a,b] [--win 15] [--skip 2] [--workers N] [--no-review] [--y0 Y]
```

一个文件夹 = 一段连续图像（`concat/forward`、`concat/backward` 这种有子文件夹的，会逐个处理，
结果各自写进 `<子文件夹>/result/`）。流程：

1. **框选液珠**：弹出 OpenCV 窗口（**只用第一帧**），鼠标拖一个框把液珠圈住（回车确认 / `c` 取消）；
   之后所有帧都用这个框，接触线 y0 也只在第一帧找一次（**液珠位置视为不变**）；
    **每次运行都重新框第一帧**（不会沿用上次 `result` 里的 ROI；给 `--roi` 可跳过框选）；
   接触线找法：轮廓宽度极小值 + 镜像对称性（极小值前宽度必须是从大变小，排除
“针管—液珠交界”那种近似等宽的假极小值）；如果暗衬底上镜像没描到（轮廓进衬底就断），
   就取轮廓结束行 +0.5 px 当接触线（`MX-5 ... M002-N009` 那种小液珠：y0≈424.5，θ≈148°）；
2. **逐帧测量**：把画面转灰度、左右半框分别找轮廓（亚像素 50% 过零点），
   在接触点附近 `win` px 内拟合二次多项式求切线 → 接触角（左/右取平均）+ 圆拟合交叉验证；
   `qc=0` 正常、`qc=1` 可疑（左右差 >4° 或拟合 rms >1.5 px）、`qc=2` 失败；
3. **人工审核**：弹出「接触角 ~ 帧号」散点图，**拖动选取有效帧范围**（松开即生效，
   标题显示该范围 n / 均值 / 标准差；关闭窗口或回车确认）；
   `--range 100,1787` 可跳过这一步；
4. **输出** 到 `<文件夹>/result/`：
   * `per_frame.csv`：frame, file, theta, theta_L, theta_R, theta_circle, y0, width, height, rms_fit, qc, used
   * `summary.csv`：n / mean / std / sem / median / n_excluded / 左右角均值 / 圆拟合 / 接触线宽度 / 有效范围 / ROI / y0
   * `result.json`：同上 + ROI、参数
   * `fig_theta.png`：逐帧接触角散点（qc 着色，被剔除的标 ×）+ 有效范围阴影 + 均值线 + 拟合 rms
   * `fig_fit_montage.png`：有效范围内 6 帧的轮廓/切线/基线叠加示意

**离群值**：在有效范围（且 qc<2）内先算中位数，**剔除与中位数相差 > 7° 的帧**
（`summary.csv` 的 `median / n_excluded / outlier_deg`，`per_frame.csv` 的 `used` 列；
被剔除的帧不参与均值/标准差/圆拟合等统计）。

说明：切线窗口默认 `win=15 px、skip=2 px`（旧数据 768×576 那套标定）；换尺度用 `--win/--skip`。
`--y0` 可固定接触线（不给就由第一帧自动找，之后所有帧共用）；旧 `concat/forward` 手调的是 `468.3`，
自动找出来约 `467.6`（接触角差约 2.5°）。

---

## 6. 配置文件 `jet_angle_config.json`

首次运行自动生成；除 `params` 外都可以直接手改。

| 键 | 默认 | 含义 |
|---|---|---|
| `schema` | `jetreflect/dataset-2` | 配置版本 |
| `dataset` | 根目录名 | 数据集名（写进各输出） |
| `engine` | `v2` | 用哪个引擎（`v2` / `legacy`） |
| `params_engine` | 同 `engine` | `params` 属于哪个引擎（切引擎时自动丢弃旧参数） |
| `image_formats` | `.tif .tiff .bmp .png` | 认哪些扩展名 |
| `min_frames` | 20 | 少于这么多帧的文件夹不当组 |
| `skip_dirs` | `sample, jet_angle, results, _summary` | 不当作组的子目录 |
| `px_per_mm` | `null` | 标定值（角度不需要，We 需要） |
| `params` | v2 默认表 | 逐帧算法参数（见 §10） |
| `calibration` | — | `05_calibrate.py` 写入的两点与长度 |
| `physics` | — | `08_jet_physics.py` 读的物性块 |

`physics` 块示例（都可省，省了用内置默认）：

```json
"physics": {
  "velocity_ms": 2.0,
  "rho": 998.0, "gamma": 0.072, "mu": 0.001002, "temperature_C": 20.0
}
```

---

## 7. 输出文件

```
<数据集>/
├── jet_angle_config.json
├── jet_angle_summary.csv / .json        各组汇总（见 §4）
├── fig_summary.png                      各组 θi/θr/ρ
├── fig_rho_vs_theta_i.png               06 的三联图
├── rho_vs_theta_i.csv                   06 的排序表 + 斜率
├── fig_single_theta_r.png / _rho.png    09
├── fig_velocity_*.png                   11
├── jet_physics_summary.csv              08 --csv
├── sample/<组>_overlay.png              每组一张
└── <组>/
    ├── baseline.json
    ├── jet_physics.json                 08
    ├── overlay.mp4                      10（可选）
    └── jet_angle/
        ├── result.json                  逐帧全量 + 统计 + 参数（机器可读）
        ├── per_frame.csv                逐帧表（Excel 可读）
        ├── angles.csv                   精简逐帧表
        ├── summary.csv                  本组一行
        ├── fig_timeseries.png           角度-帧号 + 直方图
        ├── qc_montage.png               4 帧拼图
        └── qc.json                      签核结果
```

抽样（`--out jet_angle_sample --review`）额外得到
`jet_angle_sample/review/f#####.png` 与 `check_sheet.png`。

**`result.json` 结构**

```
schema, dataset, group, created, algorithm, engine,
baseline, params, px_per_mm, image_size,
frames_expected, frames_measured,
frames[]  → 每帧：
  file, frame, status, why, note, valid,
  theta_i, theta_r, rho, angle_between,
  x_imp, y_imp, rms_i, rms_r, n_i, n_r,
  inc_line {a,b,c}, ref_line {a,b,c}, ref_seg [[x0,y0],[x1,y1]],
  ref_source ("bright"), ref_seg
stats     → theta_i/theta_r/rho/angle_between 的 mean/std/median/min/max/n
n_valid, n_none, n_invalid
```

**`per_frame.csv` 列**

```
frame, file, status, valid, theta_i, theta_r, source, angle_between, rho,
x_imp, y_imp, rms_i, rms_r, n_i, n_r, why, note
```

`source` 恒为 `bright`（亮轴）。`ref_seg` 是实际参与拟合的那一段。

---

## 8. 角度与无量纲数定义

| 字段 | 含义 |
|---|---|
| `theta_i` | 入射射流轴线与反射面**法线**的夹角（0° 正入射，90° 沿面） |
| `theta_r` | 出流**亮轴**与法线的夹角（`source = bright`） |
| `angle_between` | 两轴线的**锐夹角** |
| `rho` | `tanθr / tanθi`；**ρ > 10 记 `none`**（θr→90° 发散，数值无意义） |
| `status` | `ok` / `none`（无出流）/ `invalid`（测得但不可信） |

We / Re 见 §5.8。

---

## 9. 算法（v2 引擎）

一句话：**先用入射射流自己定坐标系，再沿出流的「亮带」追踪；亮带必须被
内、外两条暗边夹住，否则判 `none`。**

1. **入射射流**（未改动）：按"离反射面最远的暗边对"取候选种子，逐个沿其自身方向
   追踪（离面 > 18 px），MAD 稳健拟合 `x = k·y + c`；用拟合方向再旋转一次重追
   （收敛判据 1°）。**不用全局 Hough**——它会锁到反射面这条最长直边上。
2. **冲击点** = 入射轴线 ∩ 反射面（无向直线求交）。
3. **出流亮轴**：把图旋到"反射面竖直"，以冲击点为原点、沿面为 `u`、离面为 `v`，
   在 `v∈[3,140] px`、`u∈[0,340] px` **两侧**搜索。逐列取横向灰度剖面：
   * 把 `prof < bg - cmin` 的样本分成连续暗段，取**最后两段**——靠板侧那段是
     **内暗边**，最外侧那段是**外暗边**；
   * 两者之间必须是一段**亮带**（宽 2–26 px，峰值 ≥ `bg - bright_contrast`）；
     内暗边若贴着搜索窗起点（出流还没离开板面）整列跳过；
   * 亮带中心 = 亮带内"峰值 −3 灰度"平台的重心（饱和时也稳），亚像素；
   * 逐列拟合 `v = m·u + b`，MAD 剔除异常列，算 rms 与斜率标准误。
4. **判定**：θi∈[5, 89.9]、θr ≤ 89.5、两轴夹角 ≥ 8°、`|m| ≥ tan8°`、
   亮轴延长线离冲击点 ≤ 30 px、`se ≤ 0.02`、`rms ≤ 12 px` → `ok`；
   **找不到被两条暗边夹住的亮带 → `none`**；找到但过不了门限 → `invalid`。

> QC 图里绿线**只画实际拟合段**（两端有小圆点），不向冲击点外推。
> 外推落点与冲击点相差 0.1–9.6 px（中位 2.9 px），画到全图会让人误以为
> "三条线交于一点"——那个点只是"入射轴 ∩ 反射面"的定义，不是测量结果。

---

## 10. 主要参数（`config.params`）

| 键 | 默认 | 含义 |
|---|---|---|
| `cmin` | 30 | 暗边相对背景的最小对比度（灰度级） |
| `dmin` / `dmax` | 6 / 45 | 双暗边间距（射流表观宽度）范围，px |
| `halfwin` | 22 | 逐行追踪的横向搜索半窗，px |
| `step` / `scan_step` | 2 / 4 | 追踪步长 / 种子扫描行步长 |
| `max_rows` / `max_miss` | 520 / 8 | 单次追踪最多行数 / 允许连续丢失行数 |
| `wall_margin` | 10 | 追踪时与反射面保持的最小距离，px |
| `seed_min_v` | 18 | 入射种子离反射面的最小距离，px |
| `min_inc_points` | 25 | 入射轴拟合所需最少点数 |
| `theta_i_range` | [5, 89.9] | 入射角允许范围 |
| `theta_r_max` | 89.5 | 超过视为贴板走 |
| `rho_max` | 10 | ρ 上限，超过记 `none` |
| `ref_v` | [3, 140] | 出流搜索的离面距离带，px |
| `ref_u_max` / `ref_min_len` | 340 / 60 | 沿面最远 / 最短连续长度，px |
| `bright_min_width` / `bright_max_width` | 2 / 26 | 亮带允许宽度，px |
| `bright_contrast` | 12 | 亮带峰值至少比背景暗这么多（灰度级） |
| `min_bright_points` | 15 | 拟合亮轴所需最少列数 |
| `min_axis_angle` | 8 | 两轴最小夹角 |
| `rms_i_max` / `rms_r_max` | 2.0 / 12 | 入射 / 出流拟合残差上限，px |
| `se_max` | 0.02 | 亮轴斜率的标准误上限 |

改参数后重跑该组要加 `--force`。

---

## 11. 判定与可信度

* `ok`：入射追到、出流亮带找到且过门限 → 写进统计。
* `none`：找不到被两条暗边夹住的亮带（铺展成膜、射流未形成、射流太细）。单列计数。
* `invalid`：追到了但不可信（出流太短、外边界非直线＝破碎、入射拟合差）。原因写 `why`。

`summary.csv` 里 `n_measured / n_valid / n_none / n_invalid` 分列，`valid_ratio` 只算 `ok`。

---

## 12. 常见问题

**TIFF 私标签警告**：相机 TIFF 带非标准标签 0x7900，OpenCV 会打 `TIFF_Warning`；
工具已把 OpenCV 日志压到 SILENT，不影响读取。

**没有图形界面**：`measure / report / 06 / 08 / 09 / 10 / 11` 不需要窗口；
`mark / review / calibrate / 07` 需要。服务器上可先在本地标好 `baseline.json` 再拷过去。

**改了阈值想重判**：改 `params` 后对该组 `--force`。

**Excel 打开 CSV 乱码**：所有 CSV 用 UTF-8 with BOM 写出。

**多速度数据集**：每组用 `07_set_velocity.py` 写 `velocity_mps`，别只用 config 的全局 V。

**速度从哪来**：`--velocity` > `baseline.json.velocity_mps` > `config.physics.velocity_ms` > 2.0。

---

## 13. 测试

```bash
python tests/test_geom.py        # 无向直线几何
python tests/test_synthetic.py   # 合成图：已知 68.66/76.20，误差 < 0.1°
python tests/test_gui.py         # 模拟鼠标拖线 -> baseline.json
python tests/test_pipeline.py    # 端到端 measure -> report -> sample
# 或 pytest -q
```

---

## 14. 版本历史

| 版本 | 变更 |
|---|---|
| 1.0–1.1 | 初版：Hough + 固定右下搜索（对斜置板失效） |
| 1.2 | v2 引擎：方向自适应、两侧搜索、三态判定 |
| 1.3 | 轴线优先、去 0.5° 门限、绿线只画拟合段、无向直线基线、ρ>10 记 none |
| **1.4** | 逐组速度（`07_set_velocity.py` + `baseline.json`）、θr–θi/ρ–θi 单张图、θr/ρ–V 图、叠加视频、`velocity_source` |
| **1.5** | 出流改**亮轴**（亮带必须被两条暗边夹住），删除 `_envelope`/`_midline` 与 `theta_r_env`/`d_axis_env` |
| **1.6** | 滑移长度：起点=**接触起点 → 脱离点**（去掉 c 版）；脱离=第一段持续分离（`_detach_state` sep/attached/unknown 三态），加**假分离过滤**（候选后 60 行内又连续 ≥8 行贴板就跳过）；上游起点改成**亮隙闭合**（与脱离点对称）；厚度测量允许跨 `thick_gap`=4 px 的**板面镜面亮线**；`13_measure_slip` 加时间一致性 `outlier`（±3 帧中位数，>max(8px,35%)）；`15_rename_all` 重名自动 `_1/_2`；`12_overlay_video` 去掉左上角信息栏（删 `--no-panel`）；新增 `make_videos.bat`（批量出视频）、`20_measure_contact_angle.py`（接触角：第一帧框选 ROI、拖动选有效范围、剔除中位数 ±7° 外）；`07_set_velocity` 增加针管内径 → 自动算流量；汇总表增加 contact_angle / velocity / flow / needle / slip 列；`16_set_meta` 写完元数据自动刷新汇总（不用再跑 03） |
