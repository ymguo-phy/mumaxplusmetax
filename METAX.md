# MuMax+ 沐曦后端构建指南

本分支基于 [mumax/plus 的 20d8980](https://github.com/mumax/plus/commit/20d8980f3edfddfb1952f0f4bdfad92478d3ba0d)，使用原版 Python API。直接调用 CMake 或 pip 时默认选择 CUDA。这里的检查脚本默认选择 METAX。

## V0.21 三维平面 FFT 与完整积分步选路

[PDF](reports/v0.21/MuMaxPlus-MetaX-v0.21.pdf) · [离线 HTML](reports/v0.21/MuMaxPlus-MetaX-v0.21.html) · [路线图](reports/v0.21/MuMaxPlus-MetaX-v0.21-Roadmap.png) · [LaTeX 源稿](reports/v0.21/MuMaxPlus-MetaX-v0.21.tex) · [验证数据](test/metax/results/v0.21/)

[V0.20 冻结标签](https://github.com/ymguo-phy/mumaxplusmetax/tree/metax-v0.20-frozen)指向 `9746000`。两个变体由[同一提交](https://github.com/ymguo-phy/mumaxplusmetax/commit/c611debf278bf6af37172a92e3b1ac5c9122526c)编译，单精度八层补测在原目录增加 V19，使用[独立脚本](https://github.com/ymguo-phy/mumaxplusmetax/commit/12279ec9ec041504cac4db3c0afb5a92e2603d5c)。以下命令从包含两个脚本的 V0.21 发布版运行，保持其他性能选项未设置。请为不同源码使用独立构建目录。

```bash
git submodule update --init --recursive
export MUMAXPLUS_BACKEND=METAX MUMAXPLUS_VARIANT=V21
export MUMAXPLUS_BUILD_ROOT="$(mktemp -d "$PWD/v21-build-XXXXXXXX")"
export MUMAXPLUS_ROUNDS=6 MUMAXPLUS_REPEATS=11
bash test/metax/verify.sh
python -I -B test/metax/compare_planes21.py METAX "$MUMAXPLUS_BUILD_ROOT" "$MUMAXPLUS_BUILD_ROOT/planes.json"
MUMAXPLUS_VARIANT=V19 MUMAXPLUS_FP_PRECISION=SINGLE bash test/metax/check.sh compile
python -I -B test/metax/compare_eight21.py METAX "$MUMAXPLUS_BUILD_ROOT" "$MUMAXPLUS_BUILD_ROOT/eight.json"
```

### 如何选用

在新进程中、创建任何磁体前设置环境变量。构建变体默认为 BASELINE，需显式指定 V21。普通用法保留 `auto`。

- `MUMAXPLUS_FFT_STEP=auto` 仅对已选择融合卷积的规则 8、12、16 层三维体，且单方程、静态均匀材料、零热噪声、无额外力矩、固定步长 Dormand–Prince 等条件全部满足时启用。自动卷积候选限 32768 至 262144 个物理单元、规则双倍填充等条件。薄膜、动态回调、非均匀材料、自适应步长及其他不满足条件的路径沿用原求场选择。启用 FFT 事件采集会延后首次调优。
- 选中融合卷积的静态三维模型默认把每级 RK 线性组合和归一化合到交换、退磁裁剪和力矩计算中。`MUMAXPLUS_FFT_STAGE=off` 关闭这一改动，保留整步选路，便于消融对照。两档的调优记录互相隔离。`fft_step_info()["stage_fused"]` 指示已选的更新方式。
- `MUMAXPLUS_FFT_STEP=off` 可避开首次步进调优，例如只跑一两个步的独立作业。`always` 在新执行器中忽略已有整步缓存。默认借用 `MUMAXPLUS_FFT_CACHE` 绝对目录，求场记录为 `route21-*.fft`，整步记录为 `step21-*.fft`。默认过期时间为 24 小时。`MUMAXPLUS_FFT_RECHECK=always` 同时复测求场与整步。`off` 关闭过期复测，仍核对键、校验和与候选列表。
- 对受支持模型，设 `MUMAXPLUS_FFT_SPLIT=fused` 并指定 `MUMAXPLUS_FFT_CHUNKS=1`、`3` 或 `6` 可强制整批、分量批或半分量批，此时不搜索。单个内层计划分别处理 3z、z 或 z/2 个平面。强制八层融合时 `MUMAXPLUS_FFT8=legacy` 取旧布局，`auto` 取紧凑布局。在自动选路中 `auto` 允许比较两种布局。不要把强制分批与自动选路混用。
- 执行后用 `mumaxplus._cpp.fft_split_info()` 查看最近建成的求场计划，用 `mumaxplus._cpp.fft_step_info()` 查看当前线程最近一次 RK 步的决定。区分 `source` 为 `probe`、`disk`、`off`、`forced`、`fallback` 或 `skip`。`trials_us` 在命中缓存时是原始六轮计时，`tune_ms` 是该执行器首次调优或回放核对的时间，不能在后续每步重复累加。

### 如何解读结果

第一轮[源码 0efa3a4](https://github.com/ymguo-phy/mumaxplusmetax/commit/0efa3a4adddd6cf6e86d1dd589ec23695cae2cb7)只改变选路与分批，C550 上 128×64×8 单精度步时增加 2.42%。[首次测试数据](test/metax/results/v0.21/pilot/)可单独核验。第二轮把三维积分阶段更新并入力矩计算，主对照的单精度步时从 1281.49 降到 927.03 微秒，每轮均快，耗时下降 27.66%，双精度下降 20.67%。每次清空缓存的三版本复测中，单精度稳态步时相对 V19 和 V20 分别下降 27.54% 和 27.53%，同一组独立求场相对 V20 慢 0.50%。两次开机分别测量自身基线。

五个三维网格在两种精度下均选择整批。八层单精度首次整步调优约 71 毫秒。按空缓存补测估算，约 200 步后累计耗时才赶上 V20，小任务建议对比 `MUMAXPLUS_FFT_STEP=off` 和默认设置。512×256×1 单精度薄膜步时略增 0.15%。这些结论限于本组模型与设备。

主对照在首轮建立两版独立缓存，另外五轮换进程回放。平面与八层补测各自从空缓存启动。先比较 `fft-summary.csv`、`eight-summary.csv` 的逐轮方向，再看 `planes-selection.csv` 和 `planes-summary.csv` 中各强制方案的代价。`workloads.csv` 的估算列包括首次求场和两步预热超出稳态的开销。首次步进代价已经包含调优时间。

在交付包或仓库根目录运行 `python -I -B test/metax/results/v0.21/check_release.py`。该脚本用 Python 3.10 以上版本的标准库核对两台设备的记录并重算统计表。在 `reports/v0.21` 用 XeLaTeX 连续编译两次 `MuMaxPlus-MetaX-v0.21.tex`，再运行 `python -I -B make_reader.py` 即可从同一正文和数据生成离线 HTML。

## V0.20 单精度薄膜积分与 FFT 复测

[PDF 报告](reports/v0.20/MuMaxPlus-MetaX-v0.20.pdf) · [离线 HTML](reports/v0.20/MuMaxPlus-MetaX-v0.20.html) · [路线图](reports/v0.20/MuMaxPlus-MetaX-v0.20-Roadmap.png) · [可编辑源稿](reports/v0.20/MuMaxPlus-MetaX-v0.20.tex) · [完整测量](test/metax/results/v0.20/) · [冻结 V0.19](https://github.com/ymguo-phy/mumaxplusmetax/tree/metax-v0.19-frozen)

[实测源码 2024a22](https://github.com/ymguo-phy/mumaxplusmetax/commit/2024a226ac2be2386b99e0120539d2c40d08fb77) 在同一份源码中编译 V19、V20。单精度薄膜另编译 V18，复核跨版本的执行顺序。冻结标签指向 `b212ab4`，用于重建上一版原始环境。直接用 CMake 或 pip 时默认仍为 BASELINE。

本次 C550 主对照的单精度 512×256×1 步进耗时下降 36.70%。128×64×8 在双精度下下降 0.30%，在单精度下增加 0.58%，后者独立求场耗时增加 4.58%。对单精度八层模型，建议先在新进程中设 `MUMAXPLUS_FFT8=legacy` 与默认值对照。详细见[独立冷启动](test/metax/results/v0.20/cold-rounds.csv)与[布局代价估算](test/metax/results/v0.20/layout-cost.csv)。

### 同卡复现

如需在已配置的 MXMACA 3.10.2 和 Python 3.12 环境中重复本次流程，可下载[原始验证输入包](https://raw.githubusercontent.com/ymguo-phy/mumaxplusmetax/5783297c2a2e34a5f16fc1a2f7ec3795376cd741/C550-V020-2024a226ac2b-input.zip)。SHA256 为 `b3b1060874cd5e23c23c41b651c7da392a9d0884c893fd3518f3246db3e66ab3`。校验后解压到独立目录，保留验证本及六个分片。验证本会建立虚拟环境并安装依赖。运行全部单元后，等待 `V20_FINAL passed passed` 和内核空闲再下载最终 ZIP，核对后按平台操作关闭计费实例。

#### 命令行方式

在完整仓库根目录按下文准备 MXMACA、Python 环境和 pybind11。请给不同提交分配独立目录，开始对照前清除其他 MUMAXPLUS 调优覆盖值。

```bash
git submodule update --init --recursive
export MUMAXPLUS_BACKEND=METAX MUMAXPLUS_VARIANT=V20
export MUMAXPLUS_BUILD_ROOT="$(mktemp -d "$PWD/v20-build-XXXXXXXX")"
export MUMAXPLUS_ROUNDS=6 MUMAXPLUS_REPEATS=11
bash test/metax/verify.sh
MUMAXPLUS_VARIANT=V18 MUMAXPLUS_FP_PRECISION=SINGLE bash test/metax/check.sh compile
python -I -B test/metax/compare_film20_baseline.py METAX "$MUMAXPLUS_BUILD_ROOT" "$MUMAXPLUS_BUILD_ROOT/film.json"
python -I -B test/metax/compare_cold20.py METAX "$MUMAXPLUS_BUILD_ROOT" "$MUMAXPLUS_BUILD_ROOT/cold.json"
```

主计时比较 V19 和 V20，按精度各执行 6 轮，独立进程交替启动，两版各自从空缓存开始。补测的第一条 Python 命令为单精度两种薄膜执行三版全排列，第二条命令执行两种精度的独立冷启动及同网格布局对照。两条命令均要求新的输出文件。计时结果随设备、环境与负载而变。

### 开关与观察方法

- `MUMAXPLUS_FILM_RK=1` 默认启用。单个标准铁磁方程、固定步长 DormandPrince、单精度、规则开放薄膜及均匀交换等条件同时满足时才融合。设 `0` 保留旧积分路径。可比较调用 `solver.steps` 前后 `mx._cpp.film_rk_steps()` 的线程内计数差。
- 默认 `MUMAXPLUS_FFT_SPLIT=auto` 与 `MUMAXPLUS_FFT8=auto` 允许八层布局比较。要隔离布局，设置 `MUMAXPLUS_FFT_SPLIT=fused`，在两个新进程分别设置 `MUMAXPLUS_FFT8=legacy` 和 `auto`，此时后者表示紧凑布局。请从 `mx._cpp.fft_split_info()` 核对最终路径和 `fft8`。
- `MUMAXPLUS_FFT_RECHECK=auto` 对超过或等于 24 小时、或时间戳超前超过 5 分钟的磁盘决策重新计时。`always` 表示每次实际读盘时重测。`off` 只关闭按年龄复测。均不替换已运行模型或绕过进程内命中。V20 独立保存 `route20-*.fft`。选路失败或缓存不可用时保留通用计算路径。
- `fft_split_info()` 中 `recheck` 说明原因，`previous_selected` 和 `previous_fft8` 保存复测前选择。`corrected` 指选择改变。`fft8_trials_us`、`fft8_rounds` 保存布局计时与轮数。磁盘命中时 `probe_ms` 是历史值，`validation_ms` 是这次核验的时间。

### 复核已有结果

在仓库或交付包根目录使用 Python 3.10 以上版本，执行 `python -I -B test/metax/results/v0.20/check_release.py`。检查程序仅依赖标准库，逐字节比对原始 JSON 导出的数表。使用 `python -I -B reports/v0.20/roadmap_data.py` 可重算报告数表。

在 `reports/v0.20` 目录使用 XeLaTeX 连续编译两次 `MuMaxPlus-MetaX-v0.20.tex`，然后运行 `python -I -B make_reader.py`。离线 HTML 来自相同正文和表格，内含 PDF 及交互数据。打开 HTML 后可以下载 PDF 和 84 组任务对照数据。

## V0.19 选路缓存、单精度显存与 8 层网格

[开发报告](reports/v0.19/MuMaxPlus-MetaX-v0.19.pdf) · [LaTeX 源稿](reports/v0.19/MuMaxPlus-MetaX-v0.19.tex) · [主对照](test/metax/results/v0.19/fft-summary.csv) · [跨进程记录](test/metax/results/v0.19/fft-cache.csv) · [短任务估算](test/metax/results/v0.19/workloads.csv) · [8 层算子对照](test/metax/results/v0.19/fft8-summary.csv) · [显存记录](test/metax/results/v0.19/profile/) · [离线复核](test/metax/results/v0.19/check_release.py)

[冻结 V0.18](https://github.com/ymguo-phy/mumaxplusmetax/tree/metax-v0.18-frozen) 指向 `592465d`。主对照用同一份[源码 22db844](https://github.com/ymguo-phy/mumaxplusmetax/commit/22db8446e99f7faf1faa407601e68d985dba9c61) 编译 V18 和 V19。另用[设备显存脚本 d3c48b3](https://github.com/ymguo-phy/mumaxplusmetax/commit/d3c48b390b5fed56e12fac2e2b17a771ba3e0ad0) 复用两个版本的构建结果。

### 建议用法

构建选择 `MUMAXPLUS_VARIANT=V19`，直接用 CMake 或 pip 的默认变体仍是 BASELINE。以下示例在已加载 V19 的环境中运行。先设置选路、计划、缓存策略，再创建模型。把脚本在同一机器、相同环境下执行两次。

```python
from pathlib import Path
import os
os.environ["MUMAXPLUS_FFT_CACHE"] = str(Path("my-fft-cache").resolve())
os.environ["MUMAXPLUS_FFT_SPLIT"] = "auto"
os.environ["MUMAXPLUS_FFT_PLAN"] = "auto"
os.environ["MUMAXPLUS_FFT8"] = "auto"

import mumaxplus as mx
assert mx.GPU_VARIANT == "V19"
world = mx.World((3e-9,) * 3)
magnet = mx.Ferromagnet(world, mx.Grid((128, 64, 8)))
magnet.msat = 8e5
magnet.magnetization = (0.6, 0, 0.8)
magnet.demag_field.eval()
print(mx._cpp.fft_split_info())
print(mx._cpp.fft_plan_info())
```

- `source` 为 `probe` 时已重新计时，`cache_status=saved` 表示记录落盘。新进程命中显示 `disk/hit`。同进程再次建模可显示 `memory`。磁盘命中的 `probe_ms` 保留原搜索值，本次加载与校验开销看 `validation_ms`。
- 未指定目录时沿用已有 FFT 网格缓存目录。选路文件单独命名为 `route19-*.fft`。缓存目录须为绝对路径，设为 `off` 可禁用磁盘缓存，同进程仍有内存记录。需要重测时指定一个新的空目录并重新启动进程。首次测量时尽量避免同设备并发重负载。
- `MUMAXPLUS_FFT_SPLIT=auto` 在符合分解条件的 8 层网格上首次探测时比较原生、转置、跨步、融合路径。当 `MUMAXPLUS_FFT8=auto` 时，融合候选会实测旧版及小块布局。`fft8` 为 `legacy` 表示使用旧布局，`auto` 表示使用小块布局，`none` 表示没有使用 8 层融合。固定 `MUMAXPLUS_FFT_SPLIT=fused` 后，可切换 `MUMAXPLUS_FFT8=legacy` 和 `auto` 做布局对照。请求不满足条件时以 `selected` 为准。
- `MUMAXPLUS_FFT_PLAN=auto` 尝试为两种精度启用显式工作区和同流计划共享。`shared` 只共享计划与频谱，工作区交给库管理。`off` 禁用共享。查询 `shared_workspace`、`inner_workspace_bytes` 与 `reused` 时，请区分共享非空工作区和复用活跃句柄。

### 重做实验

从项目根目录执行下列命令。构建依赖与环境准备见后文。请为不同源码版本、工具链使用独立构建目录。命令只使用当前可见设备。

```bash
git submodule update --init --recursive
export MUMAXPLUS_BACKEND=METAX MUMAXPLUS_VARIANT=V19
export MUMAXPLUS_BUILD_ROOT="$(mktemp -d)"
export MUMAXPLUS_EXPECT_DEVICE=C550 MUMAXPLUS_ROUNDS=6 MUMAXPLUS_REPEATS=11
unset MUMAXPLUS_FFT_PLAN MUMAXPLUS_FFT_SPLIT MUMAXPLUS_FFT_PADDING MUMAXPLUS_FFT_RANK
unset MUMAXPLUS_FFT_TENSOR MUMAXPLUS_FFT_TUNE MUMAXPLUS_FFT_CACHE MUMAXPLUS_FFT_VOLUME
unset MUMAXPLUS_FFT_FILM MUMAXPLUS_VOLUME_EXCHANGE MUMAXPLUS_VOLUME_RK
unset MUMAXPLUS_FUSE_LLG MUMAXPLUS_VERIFY_PRECISIONS MUMAXPLUS_FFT8
bash test/metax/verify.sh || exit 1
for variant in V18 V19; do
  for fp in SINGLE DOUBLE; do
    MUMAXPLUS_FP_PRECISION="$fp" \
    PYTHONPATH="$MUMAXPLUS_BUILD_ROOT/$MUMAXPLUS_BACKEND/$variant/$fp/src/bindings:$PWD" \
      "${PYTHON:-python3}" test/metax/test_fft11.py || exit 1
  done
done
p=test/metax/results/v0.19/profile
python3 -I -B "$p/device_memory.py" "$PWD" "$MUMAXPLUS_BUILD_ROOT" "$MUMAXPLUS_BACKEND" "$MUMAXPLUS_BUILD_ROOT/free.json"
```

`verify.sh` 以空目录开始，后五轮分别启动新进程。严格复测要求候选完整且目录可写。生产运行无有效缓存时仍可重新搜索。离线可在发布目录或解压包根目录执行 `python -I -B test/metax/results/v0.19/check_release.py`。

在 CUDA 环境中另设 `MUMAXPLUS_BACKEND=CUDA` 和实际设备名，完成上述构建后配置 `CUDA_HOME`、`CUPTI_ROOT`。以下各项分别在新文件中保存分配流水、多个模型的交替调用结果和冷启动复测。复测只使用临时目录，不修改用户缓存。

```bash
bash "$p/profile_memory.sh" "$PWD" "$MUMAXPLUS_BUILD_ROOT" "$MUMAXPLUS_BUILD_ROOT/memory.csv"
python3 -I -B "$p/mixed.py" "$PWD" "$MUMAXPLUS_BUILD_ROOT" "$MUMAXPLUS_BUILD_ROOT/mixed.csv"
python3 -I -B "$p/refresh.py" "$PWD" "$MUMAXPLUS_BUILD_ROOT" "$MUMAXPLUS_BUILD_ROOT/refresh.json"
python3 -I -B "$p/contention.py" "$PWD" "$MUMAXPLUS_BUILD_ROOT" "$MUMAXPLUS_BUILD_ROOT/contention.json"
```

## V0.18 三维退磁场融合算子

[开发报告](reports/v0.18/MuMaxPlus-MetaX-v0.18.pdf) · [LaTeX 源稿](reports/v0.18/MuMaxPlus-MetaX-v0.18.tex) · [主对照](test/metax/results/v0.18/fft-summary.csv) · [同版本算子对照](test/metax/results/v0.18/operator-pairs.csv) · [首用和顺序敏感性](test/metax/results/v0.18/fft-sensitivity.csv) · [计划与工作区](test/metax/results/v0.18/fft-split.csv) · [复核脚本](test/metax/results/v0.18/check_release.py)

[测试提交 15d76ee](https://github.com/ymguo-phy/mumaxplusmetax/commit/15d76ee00a45f807b663736d2aed49aee9d264f2) 同时包含两版。独立基线 [metax-v0.17-frozen](https://github.com/ymguo-phy/mumaxplusmetax/tree/metax-v0.17-frozen) 保留在 `d44b536`。直接构建默认仍为 BASELINE。每份源码、后端、版本和精度应使用独立构建目录。

在准备好依赖的 Linux 终端，从仓库根目录对当前设备复测。命令不会创建云资源。

```bash
git submodule update --init --recursive
export MUMAXPLUS_BACKEND=METAX MUMAXPLUS_VARIANT=V18
export MUMAXPLUS_BUILD_ROOT="$(mktemp -d)"
export MUMAXPLUS_EXPECT_DEVICE=C550 MUMAXPLUS_ROUNDS=6 MUMAXPLUS_REPEATS=11
unset MUMAXPLUS_FFT_PLAN MUMAXPLUS_FFT_SPLIT MUMAXPLUS_FFT_PADDING MUMAXPLUS_FFT_RANK
unset MUMAXPLUS_FFT_TENSOR MUMAXPLUS_FFT_TUNE MUMAXPLUS_FFT_CACHE MUMAXPLUS_FFT_VOLUME
unset MUMAXPLUS_FFT_FILM MUMAXPLUS_VOLUME_EXCHANGE MUMAXPLUS_VOLUME_RK
unset MUMAXPLUS_FUSE_LLG MUMAXPLUS_VERIFY_PRECISIONS
bash test/metax/verify.sh || exit 1
for variant in V17 V18; do
  for fp in SINGLE DOUBLE; do
    MUMAXPLUS_FP_PRECISION="$fp" \
    PYTHONPATH="$MUMAXPLUS_BUILD_ROOT/$MUMAXPLUS_BACKEND/$variant/$fp/src/bindings:$PWD" \
      "${PYTHON:-python3}" test/metax/test_fft11.py || exit 1
  done
done
```

在 V18 扩展中，`MUMAXPLUS_FFT_SPLIT=auto` 默认为满足条件的 8、12、16 层体网格增加融合候选。外轴补零后分别为 16、24、32 点。用 `native`、`tiled`、`strided`、`fused` 分别请求原生、分块转置、跨步或融合路径。切换策略要在设置环境变量后重建模型。下面的诊断返回当前线程最近一次计划选择。

```python
import os
os.environ["MUMAXPLUS_FFT_SPLIT"] = "auto"
import mumaxplus as mx
assert mx.GPU_VARIANT == "V18"
world = mx.World((3e-9,) * 3)
magnet = mx.Ferromagnet(world, mx.Grid((96, 48, 12)))
magnet.msat = 8e5
magnet.magnetization = (0.6, 0, 0.8)
magnet.demag_field.eval()
print(mx._cpp.fft_split_info())
```

- 用 `selected` 核对路径是否实际命中。超过支持范围或探测失败时，可回退到原生路径。主对照会清空强制选路开关，额外轮换固定策略。
- `MUMAXPLUS_FFT_PLAN=auto` 在双精度中尝试将平面计划绑定到同一流上已有的原生工作区。`shared_workspace` 表示是否复用非空缓冲区，`inner_workspace_bytes` 表示显式复用时平面正逆两方向的最大需求。`reused` 单独记录存活分解句柄是否被另一个模型复用。
- 同版本的算子试验只统计三个强制请求均命中的轮次。对比融合与分块转置时，用 `event_inner` 比较正变换、张量与逆变换三段之和，融合路径的张量段也计入外轴变换。
- `python -I -B test/metax/results/v0.18/check_release.py` 从四份 JSON 和 CUDA 分配记录离线复算，不需要 SDK。完整场在采集时逐点比较，归档只保留误差摘要。

要在 NVIDIA 设备补测活跃分配量与混合执行器，先用 CUDA 后端和本机设备名完成上面的构建，设置好 `CUDA_HOME` 和 `CUPTI_ROOT`。选择未使用的输出路径。

```bash
p=test/metax/results/v0.18/profile
bash "$p/profile_memory.sh" "$PWD" "$MUMAXPLUS_BUILD_ROOT" "$MUMAXPLUS_BUILD_ROOT/memory.csv"
python3 -I -B "$p/mixed.py" "$PWD" "$MUMAXPLUS_BUILD_ROOT" "$MUMAXPLUS_BUILD_ROOT/mixed.csv"
```

## V0.17 规则网格分解式 FFT

[开发报告](reports/v0.17/MuMaxPlus-MetaX-v0.17.pdf) · [LaTeX 源稿](reports/v0.17/MuMaxPlus-MetaX-v0.17.tex) · [主对照](test/metax/results/v0.17/fft-summary.csv) · [选路与批次](test/metax/results/v0.17/fft-split.csv) · [强制切换](test/metax/results/v0.17/fft-control.csv) · [设备事件](test/metax/results/v0.17/fft-events.csv) · [独立轨迹](test/metax/results/v0.17/fft-trajectory.csv)

[V0.16 冻结标签](https://github.com/ymguo-phy/mumaxplusmetax/tree/metax-v0.16-frozen)保留在 `c2d344b`。本轮用[实测代码 30a473a](https://github.com/ymguo-phy/mumaxplusmetax/commit/30a473aec75c28f7a19a6c53d812eecf64840246) 分别编译 V16 与 V17。在编译前指定 `MUMAXPLUS_VARIANT=V17`，直接调用 CMake 或 pip 的默认值仍为 BASELINE。对不同源码、后端、版本和精度使用独立构建目录，避免 Python 绑定与库文件混用。

### 在 Linux 复测

按下文准备好依赖与 SDK，在仓库根目录执行。NVIDIA 参照机将后端设为 `CUDA`，并把设备筛选改为实际名称中的一段，例如 `5070 Ti`。

```bash
git submodule update --init --recursive
export MUMAXPLUS_BACKEND=METAX MUMAXPLUS_VARIANT=V17
export MUMAXPLUS_BUILD_ROOT="$(mktemp -d)"
export MUMAXPLUS_EXPECT_DEVICE=C550 MUMAXPLUS_ROUNDS=6 MUMAXPLUS_REPEATS=11
unset MUMAXPLUS_FFT_PLAN MUMAXPLUS_FFT_SPLIT MUMAXPLUS_FFT_PADDING MUMAXPLUS_FFT_RANK
unset MUMAXPLUS_FFT_TENSOR MUMAXPLUS_FFT_TUNE MUMAXPLUS_FFT_CACHE MUMAXPLUS_FFT_VOLUME
unset MUMAXPLUS_FFT_FILM MUMAXPLUS_VOLUME_EXCHANGE MUMAXPLUS_VOLUME_RK
unset MUMAXPLUS_FUSE_LLG MUMAXPLUS_VERIFY_PRECISIONS
bash test/metax/verify.sh || exit 1
for variant in V16 V17; do
  for fp in SINGLE DOUBLE; do
    MUMAXPLUS_FP_PRECISION="$fp" \
    PYTHONPATH="$MUMAXPLUS_BUILD_ROOT/$MUMAXPLUS_BACKEND/$variant/$fp/src/bindings:$PWD" \
      "${PYTHON:-python3}" test/metax/test_fft11.py || exit 1
  done
done
```

前一项在同一台设备运行两个版本、两种精度的探针、回归和对照。结果目录见 `Results`。后面的循环单独检查 262144 格长线。对照脚本会清空继承的运行时 FFT 开关，交替启动两个版本，并在 V17 中另外轮换强制路径。仅验证双精度可在执行前设 `MUMAXPLUS_VERIFY_PRECISIONS=DOUBLE`，同时将循环缩减到 DOUBLE。

### 为一个任务选路

在创建世界和磁体前设置 `MUMAXPLUS_FFT_SPLIT`。程序可能在估计初始步长时就完成规划。切换策略后请重建模型。

| 取值 | 用途 |
|---|---|
| `auto` | 默认。用本机计时比较候选，合格候选相对原生耗时降幅超过 5% 才切换。 |
| `native` | 沿用 V16 的多维计划。适合避开首次分解搜索，或在显存紧张时作为对照。 |
| `tiled` | 分块转置后，三分量合并为一批连续的外轴变换。 |
| `strided` | 每个分量分别执行跨步外轴变换，不做全局转置。 |
| `fused` | 仅用于物理厚度 8 层、补零后 16 层的体网格，在同一个内核执行外轴正变换、退磁张量乘法和逆变换。 |

适用条件为铁磁体、同网格、开放边界、默认退磁核及启用的薄膜或三维实谱路径。非单例轴须补至两倍，物理尺寸仅含因子 2、3、5，x 在 4 至 2048 之间，y 在 4 至 1024 之间，z 为 1 或 4 至 32。自动搜索范围为 32768 至 262144 个物理单元，手动选择允许更小尺寸。已知不支持的模式、计划被拒或数值不合格时保留原生路径。异步运行错误会报告给调用者。

```python
import os
os.environ["MUMAXPLUS_FFT_SPLIT"] = "auto"
import mumaxplus as mx
w = mx.World((3e-9,) * 3)
m = mx.Ferromagnet(w, mx.Grid((128, 64, 8)))
m.msat = 8e5
m.magnetization = (0.6, 0, 0.8)
m.demag_field.eval()
print(mx._cpp.fft_split_info())
```

`fft_split_info()` 返回当前线程最近一次实谱规划快照。请核对 `fft_xyz`、`requested`、`selected` 和 `source`。选路结果仅在进程内按线程、设备及卷积尺寸缓存，`memory` 记录的 `probe_ms` 是原搜索耗时。V16 的网格尺寸磁盘缓存继续独立生效。`reused` 表示复用活跃的分解计划。`extra_bytes` 表示所选算法需要的额外实缓冲，`pool_extra_bytes` 表示内存池相对 V16 多预留的容量，均不含厂商计划内部空间及搜索峰值。五段事件中 T 的两次转置分别归到正向和逆向段，F 的外轴正逆变换归到中间段。

### 复核报告数据

在报告包或发布分支根目录使用 Python 3.10 及以上版本执行 `python -B test/metax/results/v0.17/check_release.py`，保留默认断言，无需 GPU。重算脚本从四份 JSON 和 [CUPTI 采集记录](test/metax/results/v0.17/profile/memory.csv) 检查计时、轨迹、选择结果和内存分配。进入 `reports/v0.17/`，对 `MuMaxPlus-MetaX-v0.17.tex` 连续运行两遍 XeLaTeX 可生成 PDF。

[自动选择和后续对照](test/metax/results/v0.17/decision-analysis.csv)按同轮手动切换的各模式中位数比较。`relative_gap` 是所选路径耗时除以最快有效对照耗时再减 1。计时顺序与负载会影响比较。仅 CUDA 执行的[边界检查](test/metax/results/v0.17/cuda-edges.csv)可在仓库根目录重复，两份输出分别保存在新的构建目录。

```bash
for fp in SINGLE DOUBLE; do
  MUMAXPLUS_FP_PRECISION="$fp" \
  PYTHONPATH="$MUMAXPLUS_BUILD_ROOT/CUDA/V17/$fp/src/bindings:$PWD" \
    "${PYTHON:-python3}" -B test/metax/results/v0.17/edge_cases.py \
      > "$MUMAXPLUS_BUILD_ROOT/edges-$fp.csv" || exit 1
done
```

要重做 CUDA 分配测量，需先构建 CUDA 版 V16 和 V17 的两种精度，准备好 CUDA 12.8 和 CUPTI，按安装路径设定 `CUDA_HOME`、`CUPTI_ROOT`。输出文件须为新路径。

```bash
bash test/metax/results/v0.17/profile/profile_memory.sh \
    "$PWD" "$MUMAXPLUS_BUILD_ROOT" "$MUMAXPLUS_BUILD_ROOT/cupti-memory17.csv"
```

## V0.16 双精度 FFT 计划、三维调优与工作区

[开发报告](reports/v0.16/MuMaxPlus-MetaX-v0.16.pdf) · [LaTeX 源稿](reports/v0.16/MuMaxPlus-MetaX-v0.16.tex) · [版本计时](test/metax/results/v0.16/fft-summary.csv) · [三维候选](test/metax/results/v0.16/fft-trials.csv) · [计划和工作区](test/metax/results/v0.16/fft-plans.csv) · [256 步轨迹](test/metax/results/v0.16/fft-trajectory.csv)

原版 [V0.15](https://github.com/ymguo-phy/mumaxplusmetax/tree/metax-v0.15-frozen) 冻结在 `c51cb93`。本轮用同一份[实测代码](https://github.com/ymguo-phy/mumaxplusmetax/commit/5c8af05be729a9544658ac506e0483aaccdf7190) 分别构建 V15 和 V16。在编译前显式选择 `MUMAXPLUS_VARIANT=V16`，直接构建默认仍为 BASELINE。使用新的构建目录，分开保存不同后端、版本与精度的绑定。

### Linux 同机复测

准备好下文的 Linux 依赖、Python 和 SDK 后，在仓库根目录执行。要切换到 CUDA，请把后端改为 `CUDA`，并将设备筛选改为实际 GPU 名称中可识别的一段。长线检查单独运行。

```bash
git submodule update --init --recursive
export MUMAXPLUS_BACKEND=METAX MUMAXPLUS_VARIANT=V16
export MUMAXPLUS_BUILD_ROOT="$(mktemp -d)"
export MUMAXPLUS_EXPECT_DEVICE=C550 MUMAXPLUS_ROUNDS=6 MUMAXPLUS_REPEATS=11
unset MUMAXPLUS_FFT_PLAN MUMAXPLUS_FFT_PADDING MUMAXPLUS_FFT_RANK MUMAXPLUS_FFT_TENSOR
unset MUMAXPLUS_FFT_TUNE MUMAXPLUS_FFT_CACHE MUMAXPLUS_FFT_VOLUME
unset MUMAXPLUS_FFT_FILM MUMAXPLUS_VOLUME_EXCHANGE MUMAXPLUS_VOLUME_RK
unset MUMAXPLUS_FUSE_LLG MUMAXPLUS_VERIFY_PRECISIONS
bash test/metax/verify.sh || exit 1
for variant in V15 V16; do
  for fp in SINGLE DOUBLE; do
    MUMAXPLUS_FP_PRECISION="$fp" \
    PYTHONPATH="$MUMAXPLUS_BUILD_ROOT/$MUMAXPLUS_BACKEND/$variant/$fp/src/bindings:$PWD" \
      "${PYTHON:-python3}" test/metax/test_fft11.py || exit 1
  done
done
```

脚本分别输出两种精度的 JSON，目录显示在 `Results` 行。只运行双精度可指定 `MUMAXPLUS_VERIFY_PRECISIONS=DOUBLE` 并将长线命令内的精度循环改为仅 DOUBLE。对照脚本会清除继承的 FFT 开关，给候选版本准备独立的临时磁盘缓存，按默认配置比较两个版本。

### 控制运行策略

以下选项在创建世界和磁体前设置。切换选项后重新创建模型，确保重新规划。缓存目录需要对运行进程可写。

| 变量 | 默认值 | 可选设置 |
|---|---|---|
| `MUMAXPLUS_FFT_PLAN` | `auto` | 双精度二维和三维实谱优先复用正逆工作区、相同布局的计划对和复谱。设为 `shared` 让 FFT 库管理工作区，同时共享计划和复谱。设为 `off` 恢复独立分配。 |
| `MUMAXPLUS_FFT_TUNE` | `auto` | 三维默认仅搜索含 2、3、5 以外质因子的合格网格。`full` 也测量规则网格并使用完整预算。`off` 禁用搜索，三维恢复原始紧凑尺寸。 |
| `MUMAXPLUS_FFT_CACHE` | 用户缓存目录 | 可指定独立绝对目录。设为 `off` 关闭磁盘缓存，当前进程仍可复用网格记录。 |

三维自动搜索适用于同网格、无周期镜像、默认退磁核、各轴至少 4 格、总计 32768 至 1048576 个物理单元的三维实谱。设置 `MUMAXPLUS_FFT_PADDING`、`MUMAXPLUS_FFT_RANK`、`MUMAXPLUS_FFT_TENSOR` 或 `MUMAXPLUS_FFT_VOLUME` 会绕过三维搜索。在首次实际规划前读取退磁核也会固定其尺寸。在 mcFFT 上处理含大质因子的网格时，建议保留自动策略。默认筛掉超出原体积 25% 的额外候选。若最小兼容尺寸已超过此预算，保留该尺寸而跳过测量。

### 读取计划和缓存信息

在已安装的 V16 双精度环境中运行以下示例。计划只在执行器存活期间共享，示例保留两个同形模型。

```python
import mumaxplus as mx

def make():
    w = mx.World((3e-9,) * 3)
    m = mx.Ferromagnet(w, mx.Grid((105, 63, 9)))
    m.msat = 8e5
    m.magnetization = (0.6, 0, 0.8)
    m.demag_field.eval()
    return w, m

print(mx._cpp.fft_plan_info())
one = make()
print(mx._cpp.fft_plan_info())
two = make()
print(mx._cpp.fft_plan_info())
for r in mx._cpp.fft_tuning_info():
    print(r["shape_xyz"], r["selected_xyz"], r["source"], r["probe_ms"])
```

`hits` 指已有计划对的累计复用次数，`explicit_live` 表示启用手动工作区的活跃计划对数。`saved_bytes` 是与独立分配相比少请求的工作区与频谱字节数。库自动管理的内部显存不计入该字段。调优信息里的 `source` 与 `cache_status` 显示网格结果是否来自磁盘。`probe_ms` 保留原搜索成本，命中后的实际查找时间见 `elapsed_ms`。

### 核对数据和文档

从包含数据的发布分支或报告包根目录运行 `python -B test/metax/results/v0.16/check_release.py`。使用 Python 3.10 或更新版本并保留断言，无需 GPU。该命令检查七张计时与误差表、[启动顺序与首用成本](test/metax/results/v0.16/fft-sensitivity.csv)、[回归](test/metax/results/v0.16/checks.csv)、[长线](test/metax/results/v0.16/long-line.csv)和 [CUDA 分配记录](test/metax/results/v0.16/profile/summary.csv)。

使用已构建的 CUDA 双精度 V15 和 V16 复测内存分配时，准备 CUDA 12.8 与 CUPTI，并设置 `CUDA_HOME`、`CUPTI_ROOT`。输出文件必须是新路径。

```bash
bash test/metax/results/v0.16/profile/profile_memory.sh \
    "$PWD" "$MUMAXPLUS_BUILD_ROOT" "$MUMAXPLUS_BUILD_ROOT/cupti-memory.csv"
```

进入 `reports/v0.16/`，对 `MuMaxPlus-MetaX-v0.16.tex` 连续运行两遍 XeLaTeX 即可生成 PDF，使用随附的原版 ElegantBook 4.3 模板。

## V0.15 三维完整积分步、薄膜优化和 mcFFT 分阶段计时

[开发报告（PDF）](reports/v0.15/MuMaxPlus-MetaX-v0.15.pdf) · [可编译 LaTeX 源稿](reports/v0.15/MuMaxPlus-MetaX-v0.15.tex) · [薄膜专题（PDF）](reports/v0.15/MuMaxPlus-MetaX-v0.15-film.pdf) · [专题源稿](reports/v0.15/MuMaxPlus-MetaX-v0.15-film.tex) · [三维完整步进](test/metax/results/v0.15/step-summary.csv) · [薄膜步进与场算子](test/metax/results/v0.15/film-summary.csv) · [逐步卷积计时](test/metax/results/v0.15/phase-summary.csv)

[V0.14 冻结标签](https://github.com/ymguo-phy/mumaxplusmetax/tree/metax-v0.14-frozen)保留 `70c2cd0`。使用[实测提交 `b7417d5`](https://github.com/ymguo-phy/mumaxplusmetax/commit/b7417d52ba2f009aa66d4dced64a1085775ea9a4) 的 V14 和 V15 开关分别构建。直接构建默认仍选 BASELINE。日常使用需在构建前指定 `MUMAXPLUS_VARIANT=V15` 和所需后端。执行器虚函数接口有变动，请使用独立的新构建目录，避免混用旧的 Python 绑定和新内核。

两份报告共用原版 ElegantBook 4.3 模板。进入 `reports/v0.15/` 后，用 XeLaTeX 对所需的 `.tex` 文件连续编译两次。

### 在 Linux 上复测

配置好下文的依赖和 SDK 后，进入仓库根目录。以下命令自动建立新目录，分别测试 FP32 和 FP64。长线探针放在单独的进程中执行。

```bash
git submodule update --init --recursive
export MUMAXPLUS_BACKEND=METAX MUMAXPLUS_VARIANT=V15
export MUMAXPLUS_BUILD_ROOT="$(mktemp -d)"
export MUMAXPLUS_EXPECT_DEVICE=C550 MUMAXPLUS_ROUNDS=6 MUMAXPLUS_REPEATS=11
unset MUMAXPLUS_FFT_PADDING MUMAXPLUS_FFT_RANK MUMAXPLUS_FFT_TENSOR
unset MUMAXPLUS_FFT_TUNE MUMAXPLUS_FFT_CACHE MUMAXPLUS_FFT_VOLUME
unset MUMAXPLUS_FFT_FILM MUMAXPLUS_VOLUME_EXCHANGE MUMAXPLUS_VOLUME_RK
unset MUMAXPLUS_FUSE_LLG MUMAXPLUS_VERIFY_PRECISIONS
bash test/metax/verify.sh || exit 1
for variant in V14 V15; do
  for fp in SINGLE DOUBLE; do
    MUMAXPLUS_FP_PRECISION="$fp" \
    PYTHONPATH="$MUMAXPLUS_BUILD_ROOT/$MUMAXPLUS_BACKEND/$variant/$fp/src/bindings:$PWD" \
      "${PYTHON:-python3}" test/metax/test_fft11.py || exit 1
  done
done
```

输出目录显示在 `Results` 行。每种精度分别产生三维主文件（如 `SINGLE.json`）和薄膜文件（如 `film-SINGLE.json`）。每组主计时交替运行两版，额外的进程内对照轮换三个开关组合。三维主文件包含独立的 256 步轨迹。仅测试一种精度可指定 `MUMAXPLUS_VERIFY_PRECISIONS=SINGLE` 或 `DOUBLE`。

### 控制执行路径

| 变量 | 默认值 | 使用方法 |
|---|---|---|
| `MUMAXPLUS_VOLUME_EXCHANGE` | `1` | 设为 `0` 关闭均匀三维交换场及其与裁剪、LLG 的融合 |
| `MUMAXPLUS_VOLUME_RK` | `1` | 设为 `0` 关闭三维快照内核及按非零项数选择的 RK 更新内核 |
| `MUMAXPLUS_FFT_FILM` | `auto` | `packed` 仅保留薄膜填充、配对谱乘和裁剪改动，`off` 保留 V14 薄膜 FFT 路径 |
| `MUMAXPLUS_FUSE_LLG` | `1` | 设为 `0` 改回独立力矩计算 |
| `MUMAXPLUS_FFT_VOLUME` | `auto` | 设为 `off` 关闭 V14 三维实谱专用路径，同时停用依赖此布局的末段交换融合 |

切换 FFT 布局时请重建磁体。两版使用相同的网格候选与缓存规则。三维 RK 更新只对无掩膜的归一化向量采用专用路径。末段融合另需均匀静态铁磁体、开放边界、可用的实谱自场、无冻结自旋或其他未合并的有效场项。非均匀参数、显式复谱及其他不满足条件的情况可沿原顺序求场。

### 采集 mcFFT 事件

对已预热的单个铁磁体，以固定步长的 Dormand–Prince 求解器为例。调用开始与停止时须在同一线程。一次采样支持 1 到 1024 次卷积，默认 128 次。超过上限时停止函数会报错。不要在主性能计时区间内开启事件。

```python
import mumaxplus as mx
mx._cpp.synchronize()
mx._cpp.fft_profile_start(max_calls=16)
try:
    solver.steps(1, initial_timestep=1e-14)
finally:
    events = mx._cpp.fft_profile_stop()
for e in events:
    print(e["mode"], e["fft_xyz"], e["fused_exchange"])
    print(e["pad_us"], e["forward_us"], e["tensor_us"],
          e["inverse_us"], e["crop_us"])
```

记录时间单位为微秒。末段时间在 `field`、`add` 和 `llg` 三种调用下分别包含独立裁剪、累加或力矩。若 `fused_exchange` 为真，末段还包含交换场和偏场。事件在同一设备流记录，最后统一同步。五段时间不覆盖建计划、网格搜索和 RK 状态组装。

### 离线复核和附加轨迹

从发布分支或报告包的根目录执行以下命令。Python 3.10 以上即可，保留默认断言，不需要 GPU。

```bash
python -B test/metax/results/v0.15/check_release.py
```

脚本复核两组主计时、分项开关、[三维](test/metax/results/v0.15/stage-summary.csv)与[薄膜](test/metax/results/v0.15/film-stage-summary.csv)的设备计时、[每个积分阶段](test/metax/results/v0.15/phase-rhs.csv)、[回归项数](test/metax/results/v0.15/checks.csv)、[长线误差](test/metax/results/v0.15/long-line.csv)和[三维轨迹](test/metax/results/v0.15/trajectory.csv)，并按[先后顺序及逐轮剔除](test/metax/results/v0.15/sensitivity.csv)复算步进加速比。数组在运行时比较，只归档可供复查的时间、能量和误差记录。

可选的 CUDA 薄膜 256 步检查使用平滑填充并关闭网格调优。将上方构建后端和设备筛选分别改为 `CUDA` 和 `5070 Ti`，完成两版两精度构建后，向新的 CSV 文件写入检查点。

```bash
python3 -I -B test/metax/results/v0.15/film_trajectory15.py \
  "$PWD" "$MUMAXPLUS_BUILD_ROOT" "$MUMAXPLUS_BUILD_ROOT/film-trajectory.csv"
```

## V0.14 FFT 调优缓存、精度策略与三维退磁场

[开发报告（PDF）](reports/v0.14/MuMaxPlus-MetaX-v0.14.pdf) · [LaTeX 源稿](reports/v0.14/MuMaxPlus-MetaX-v0.14.tex) · [逐轮数据](test/metax/results/v0.14/) · [跨进程缓存](test/metax/results/v0.14/cache/summary.csv) · [三维开关对照](test/metax/results/v0.14/diagnostics.csv)

[V0.13 冻结标签](https://github.com/ymguo-phy/mumaxplusmetax/tree/metax-v0.13-frozen)保留 `4e22e67`。使用[实测提交 `37ee1fb`](https://github.com/ymguo-phy/mumaxplusmetax/commit/37ee1fb39dbc87b25b982bc2506459df71c88b73) 的 V13 与 V14 开关进行同源构建。直接构建仍默认选择 BASELINE。日常使用新版需在构建前指定 `MUMAXPLUS_VARIANT=V14` 和后端。

### 同卡复测

按下方环境说明安装 Linux 依赖和 GPU SDK，初始化 pybind11 子模块，然后在仓库根目录执行

```bash
git submodule update --init --recursive
export MUMAXPLUS_BACKEND=METAX MUMAXPLUS_VARIANT=V14
export MUMAXPLUS_BUILD_ROOT="$PWD/build/check-v14"
export MUMAXPLUS_EXPECT_DEVICE=C550 MUMAXPLUS_ROUNDS=6 MUMAXPLUS_REPEATS=11
unset MUMAXPLUS_FFT_PADDING MUMAXPLUS_FFT_RANK MUMAXPLUS_FFT_TENSOR
unset MUMAXPLUS_FFT_TUNE MUMAXPLUS_FFT_CACHE MUMAXPLUS_FFT_VOLUME
unset MUMAXPLUS_FUSE_LLG MUMAXPLUS_VERIFY_PRECISIONS
bash test/metax/verify.sh || exit 1
for variant in V13 V14; do
  for fp in SINGLE DOUBLE; do
    MUMAXPLUS_FP_PRECISION="$fp" \
    PYTHONPATH="$MUMAXPLUS_BUILD_ROOT/$MUMAXPLUS_BACKEND/$variant/$fp/src/bindings:$PWD" \
      "${PYTHON:-python3}" test/metax/test_fft11.py || exit 1
  done
done
```

主对照交替启动两个版本。V14 的六轮共享一个临时空目录，缓存专项每轮重建目录。两种对照均不会读取用户已有的调优记录。复测命令生成独立的 `verify-*` 目录，含两种精度的主对照和缓存 JSON。末尾的长线试验单独输出到终端。

### 选择策略

- 默认 `MUMAXPLUS_FFT_TUNE=auto`。符合 V13 调优条件的单层自场中，FP64 保持完整搜索，FP32 缩短计时。只有型号为 `MetaX C550`、104 个计算单元、线程束宽度 64 的 513×257 单精度算例直接保留原网格。计算精度保持不变。
- `MUMAXPLUS_FFT_TUNE=full` 使用完整搜索预算，可复用对应记录。若要重新计时，在**新进程**同时设为 `full` 并将 `MUMAXPLUS_FFT_CACHE` 指向空目录或设为 `off`。设 `MUMAXPLUS_FFT_TUNE=off` 可跳过调优及其缓存。手动指定 FFT 填充、秩或张量布局时同样跳过。
- Linux 默认将记录写入 `$XDG_CACHE_HOME/mumaxplus/fft-v14`，无有效配置时使用 `$HOME/.cache/mumaxplus/fft-v14`。用 `MUMAXPLUS_FFT_CACHE` 指定可信的绝对目录。显式空值、相对路径或 `off` 只关闭磁盘读写。记录只包含配置和计时，不含磁化、场数组或 FFT 计划。若容器重建后仍需缓存，请将目录设在持久卷上。更换 SDK 后建议重新配置和构建，尤其是直接替换动态库而版本接口值不变时。
- `MUMAXPLUS_FFT_VOLUME=auto` 对合格的三维实谱自场启用新的零填充、配对谱乘和裁剪。改为 `off` 可单独关闭。周期副本、偏移网格、单层及复谱路径沿用原算法。请在创建磁体前设置，比较两种模式时重建对象。
- 在已创建的磁体上先求场再查看网格。提前访问 `.kernel` 会固定尺寸。下例中 `selected_xy` 表示首选尺寸。若 `memory_bypasses` 为正，确认实际网格时请查看求值后的 `kernel.shape`。

```python
import mumaxplus as mx
field = magnet.demag_field
field.eval()
print(field.kernel.shape[-3:])  # z, y, x
for r in mx._cpp.fft_tuning_info():
    print(r["policy"], r["source"], r["cache_status"], r["selected_xy"])
    print(r["elapsed_ms"], r["probe_ms"], r["hits"], r["memory_bypasses"])
```

`source` 取 `policy`、`probe` 或 `disk`，分别表示直接采用策略、实际测量和读取文件。磁盘命中时 `probe_ms` 是历史测量时间，`elapsed_ms` 是当前进程建立该条记录的时间。进程内复用增加 `hits`。

### 离线复核

```bash
d=test/metax/results/v0.14
python -B "$d/audit.py"
python -B "$d/cache/audit_cache.py"
python -B "$d/profile/audit_volume.py"
python -B "$d/volume_steps.py"
```

以上命令只需 Python 标准库，请保留断言。依次复算主对照、缓存专项、CUDA 分段耗时和 CUDA 三维积分。另见 [回归计数](test/metax/results/v0.14/checks.csv)、[长线误差](test/metax/results/v0.14/long-line.csv)、[CUDA 并发缓存](test/metax/results/v0.14/cache/stress.csv) 和 [CUDA 三维轨迹](test/metax/results/v0.14/trajectory.csv)。

### 可选的 RTX 5070 Ti 交叉检查

建立一个含 `src/` 源码树和 `out/` 构建目录的工作区，`ROOT` 取该工作区绝对路径。用上文步骤构建 CUDA 两个版本，后端改为 `CUDA`、构建目录改为 `$ROOT/out`、设备筛选改为 `5070 Ti`。以下轨迹和 CUPTI 收集脚本固定核对该 CUDA 设备。采集器需要 CUDA 12.8 和兼容 CUPTI，可通过 `CUDA_HOME` 和 `CUPTI_ROOT` 指定目录。

```bash
cd "$ROOT/src"
d=test/metax/results/v0.14
result=$(mktemp -d "$ROOT/out/extra-XXXXXXXX")
python -B "$d/trajectory.py" "$ROOT" "$result/trajectory.csv"
python -B "$d/volume_steps.py" --root "$ROOT" --output "$result/steps.csv"
python -B "$d/cache/stress.py" --build "$ROOT/out" --source "$ROOT/src" \
  --output "$result/stress.csv"
mkdir "$result/profile"
cp "$d"/profile/{volume_activity.cpp,build_activity.sh,profile_volume.py} "$result/profile/"
bash "$result/profile/build_activity.sh"
python -B "$result/profile/profile_volume.py" "$ROOT" "$result/volume.csv"
```

## V0.13 FFT 网格自动调优与退磁场、LLG 力矩融合

[开发报告（PDF）](reports/v0.13/MuMaxPlus-MetaX-v0.13.pdf) · [LaTeX 源稿](reports/v0.13/MuMaxPlus-MetaX-v0.13.tex) · [实测数据](test/metax/results/v0.13/) · [单因素对照](test/metax/results/v0.13/diagnostics.csv) · [首次开销](test/metax/results/v0.13/break-even.csv)

[V0.12 冻结标签](https://github.com/ymguo-phy/mumaxplusmetax/tree/metax-v0.12-frozen)指向 `5caa794`。[对照源码](https://github.com/ymguo-phy/mumaxplusmetax/commit/853650b9b9b8a4195b1ca5ba40310e3e9b3f1652) 使用同一源码树的 V12 和 V13 CMake 配置。发布分支还补齐了 `setup.py` 对这两个选项的识别。直接构建默认仍为 BASELINE。

### 同卡复测

按下方环境说明安装 Linux 依赖和 GPU SDK，初始化 pybind11 子模块，然后在仓库根目录执行

```bash
export MUMAXPLUS_BACKEND=METAX MUMAXPLUS_VARIANT=V13
export MUMAXPLUS_BUILD_ROOT="$PWD/build/check-v13"
export MUMAXPLUS_EXPECT_DEVICE=C550 MUMAXPLUS_ROUNDS=6 MUMAXPLUS_REPEATS=11
unset MUMAXPLUS_FFT_PADDING MUMAXPLUS_FFT_RANK MUMAXPLUS_FFT_TENSOR
unset MUMAXPLUS_FFT_TUNE MUMAXPLUS_FUSE_LLG MUMAXPLUS_VERIFY_PRECISIONS
bash test/metax/verify.sh || exit 1
for variant in V12 V13; do
  for fp in SINGLE DOUBLE; do
    MUMAXPLUS_FP_PRECISION="$fp" \
    PYTHONPATH="$MUMAXPLUS_BUILD_ROOT/$MUMAXPLUS_BACKEND/$variant/$fp/src/bindings:$PWD" \
      "${PYTHON:-python3}" test/metax/test_fft11.py || exit 1
  done
done
```

- `MUMAXPLUS_FFT_TUNE=auto` 默认开启。针对部分开放边界单层自场，在第一次需要 FFT 计划时测量候选网格。改用 `off` 保留 V12 网格策略。短任务请先查看首次开销。
- 若显式设置 `MUMAXPLUS_FFT_PADDING`、`MUMAXPLUS_FFT_RANK` 或 `MUMAXPLUS_FFT_TENSOR`，V13 尊重手动策略并绕过调优。请在创建磁体前设置开关，首次求场前读取同一对象的 `.kernel` 会固定网格。之后可用 `mumaxplus._cpp.fft_tuning_info()` 查看已选尺寸、候选耗时和进程内缓存命中次数。
- `MUMAXPLUS_FUSE_LLG=1` 默认开启。静态参数、退磁为末项的铁磁体自身 FFT 可在逆变换裁剪时完成 LLG 力矩。设为 `0` 可关闭。单独求场、子晶格和需要后续场项的模型仍按原顺序计算。
- JSON 的 `fft_padding` 记录基准策略。实际形状见 `kernel_shape_zyx`，各轮选择见 `fft_tuning`。主对照轮换两版顺序。额外的三组诊断轮换开关顺序，和主计时分开保存。

### 离线复核

```bash
d=test/metax/results/v0.13
python -B "$d/audit.py"
python -B "$d/break_even.py"
python -B "$d/bypass/audit_off.py"
python -B "$d/profile/audit_llg.py"
```

四个脚本仅需 Python 标准库。前两项从四组 JSON 核对逐轮网格、单因素诊断、中位数、误差和首次开销。后两项检查 CUDA 双开关关闭后的数值，以及 CUPTI 记录的实际核序列。以 `break-even.csv` 的 pooled 行估算步数，若稳态不节省时间则留空。单次计时受负载和频率影响。

### 可选的 RTX 5070 Ti 交叉检查

建立一个含 `src/` 源码树和 `out/` 构建目录的工作区，`ROOT` 取该工作区绝对路径。用上文步骤构建 CUDA 两个版本，后端改为 `CUDA`、构建目录改为 `$ROOT/out`、设备筛选改为 `5070 Ti`。以下轨迹和 CUPTI 收集脚本固定核对该 CUDA 设备。采集器需要 CUDA 12.8 和兼容 CUPTI，可通过 `CUDA_HOME` 和 `CUPTI_ROOT` 指定目录。

```bash
cd "$ROOT/src"
d=test/metax/results/v0.13
result=$(mktemp -d "$ROOT/out/extra-XXXXXXXX")
python -B "$d/trajectory.py" "$ROOT" "$result/trajectory.csv"
mkdir "$result/profile"
cp "$d"/profile/{llg_activity.cpp,build_activity.sh,profile_llg.py} "$result/profile/"
bash "$result/profile/build_activity.sh"
python -B "$result/profile/profile_llg.py" "$ROOT" "$result/llg.csv"
for fp in SINGLE DOUBLE; do
  MUMAXPLUS_FFT_TUNE=off MUMAXPLUS_FUSE_LLG=0 \
    python -B test/metax/compare_device.py --backend CUDA --build "$ROOT/out" \
      --candidate V13 --precision "$fp" --rounds 2 --repeats 5 \
      --output "$result/bypass-$fp.json" || exit 1
done
```

## V0.12 频域退磁张量与批量初始化

[开发报告（PDF）](reports/v0.12/MuMaxPlus-MetaX-v0.12.pdf) · [LaTeX 源稿](reports/v0.12/MuMaxPlus-MetaX-v0.12.tex) · [采样与复算](test/metax/results/v0.12/) · [回归记录](test/metax/results/v0.12/checks.csv)

[V0.11 冻结版](https://github.com/ymguo-phy/mumaxplusmetax/tree/metax-v0.11-frozen)保留在 `dde0a18`。在同一源码树显式指定 V12，验证脚本会分别构建并测试 V11 和 V12。沿用下方 Linux 环境要求。C550 双精度与单精度对照命令如下。

```bash
export MUMAXPLUS_BACKEND=METAX MUMAXPLUS_VARIANT=V12
export MUMAXPLUS_BUILD_ROOT="$PWD/build/check-v12"
export MUMAXPLUS_EXPECT_DEVICE=C550 MUMAXPLUS_ROUNDS=6 MUMAXPLUS_REPEATS=11
unset MUMAXPLUS_FFT_PADDING MUMAXPLUS_FFT_RANK MUMAXPLUS_FFT_TENSOR
bash test/metax/verify.sh
for variant in V11 V12; do
  for fp in SINGLE DOUBLE; do
    MUMAXPLUS_FP_PRECISION="$fp" \
    PYTHONPATH="$MUMAXPLUS_BUILD_ROOT/$MUMAXPLUS_BACKEND/$variant/$fp/src/bindings:$PWD" \
      "${PYTHON:-python3}" test/metax/test_fft11.py || exit 1
  done
done
```

- 默认 `MUMAXPLUS_FFT_TENSOR=auto`。当源和目标网格相同、无周期副本且使用默认核参数时，V12 把零位移移到数组首端，清零卷积用不到的填充区，用两次三分量批量 FFT 建立实数张量。磁化和场仍保留复数频谱。其他情形沿用复数张量。
- 可设置 `MUMAXPLUS_FFT_TENSOR=complex` 对照原复数频域矩阵乘法。策略在首次建计划时读取。V12 独立的实空间远场对称性优化仍然生效。若要测量完整旧版，请构建 V11。
- 单精度和双精度分别构建，双精度路径不降精度。新增 1024×512×1 和 128×64×8 退磁场及 512×256×1 独立 StrayField 构造与首次求场计时。CUDA 上设置 `MUMAXPLUS_BACKEND=CUDA`，设备名按实际情况设置，或取消设备名限制。

### 复算和 CUDA 分项验证

在仓库根目录执行 `python -B test/metax/results/v0.12/audit.py`，仅使用 Python 标准库。脚本复算配对中位数、能量差和独立的矩阵核耗时，核对归档 CSV。原始磁化与场数组在设备测试时校验，归档保留最大差值。

分项工具基于 RTX 5070 Ti、CUDA 12.8 和 Linux。以下命令约定 `$ROOT/src` 是仓库目录，`$ROOT/out` 是已完成 CUDA 双版本、双精度构建的 `MUMAXPLUS_BUILD_ROOT`。矩阵计时另需 CUPTI 12.8，可设置 `CUDA_HOME` 和 `CUPTI_ROOT`。每次运行使用新的结果目录。

```bash
ROOT="$(cd .. && pwd)"  # 从 $ROOT/src 运行
tools="$ROOT/src/test/metax/results/v0.12"
out="$(mktemp -d "$ROOT/measure-XXXXXXXX")"
unset MUMAXPLUS_FFT_RANK MUMAXPLUS_FFT_TENSOR
export MUMAXPLUS_FFT_PADDING=smooth MUMAXPLUS_EXPECT_DEVICE='5070 Ti'
python -B "$tools/check_spatial.py" "$ROOT" "$out/cuda-spatial.csv"
python -B "$tools/first_after_kernel.py" "$ROOT" "$out/cuda-first.csv"
python -B "$tools/trajectory.py" "$ROOT" "$out/cuda-trajectory.csv"
bash "$tools/profile/build_activity.sh"
python -B "$tools/profile/profile_matrix.py" "$ROOT" "$out/matrix-smooth.csv" --rounds 4 --samples 64
```

`profile_matrix.py` 中的计时来自 GPU 活动记录，仅覆盖频域矩阵乘法。用 `verify.sh` 测量场算子、整步和首次求场时，不启用该采集器。

## V0.11 退磁场与 mcFFT

[开发报告（PDF）](reports/v0.11/MuMaxPlus-MetaX-v0.11.pdf) · [LaTeX 源稿](reports/v0.11/MuMaxPlus-MetaX-v0.11.tex) · [C550 与 CUDA 实测数据](test/metax/results/v0.11/) · [回归记录](test/metax/results/v0.11/checks.csv) · [长线误差](test/metax/results/v0.11/long-line.csv)

C550 上 V11 单、双精度各通过 171 项回归，两种精度均完成 524288 点长线 FFT。可在仓库根目录运行 `python -B test/metax/results/v0.11/audit.py`，从已保存的六组对照数据复算中位数、加速比和能量偏差。复算不需要 GPU。

V0.10 的原始提交保留在 [metax-v0.10-frozen](https://github.com/ymguo-phy/mumaxplusmetax/tree/metax-v0.10-frozen)。同一源码树可显式选用 V10 或 V11。直接构建仍默认 BASELINE，未指定版本的 verify.sh 继续使用 V09 和 V10。

- V11 在创建磁体时检查位移、阶数、填充和变换维数。读取核时才分配实空间张量，首次求场时才创建 FFT 计划。关闭退磁场的归约测试不再进入 mcFFT。
- V11 在 METAX 上默认使用 smooth，CUDA 保持 compact。auto 对单行卷积使用一维计划，其他单层仍用二维，体网格用三维。smooth 仅作用于单层，每轴最多增加 1/12。环境变量在创建执行器时读取，诊断可显式指定 compact 或强制三维。
- 远场对角项计算前将坐标转换为双精度，防止整数平方溢出。单层铁磁体走线性填充路径。求有效场时，单铁磁体将逆变换裁剪和累加合并，独立退磁场输出与子晶格共享缓存仍然保留。
- 独立创建的 StrayField 会在周期边界发生变化后更新退磁核。FFT 与直接求和两条路径均有切换边界的回归测试。

按下方 Linux 步骤准备开发环境和 Python 依赖。使用新的构建目录，单张 C550 上运行以下命令。

```bash
export MUMAXPLUS_BACKEND=METAX MUMAXPLUS_VARIANT=V11
export MUMAXPLUS_BUILD_ROOT="$PWD/build/check-v11"
export MUMAXPLUS_EXPECT_DEVICE=C550 MUMAXPLUS_ROUNDS=6 MUMAXPLUS_REPEATS=11
unset MUMAXPLUS_FFT_PADDING MUMAXPLUS_FFT_RANK
bash test/metax/verify.sh
```

V10 在 C550 的长线归约用例曾触发库内断言，因此 V11 模式的 METAX 对照仅编译并导入 V10，使用 smooth 运行同卡基准。V11 执行完整回归并检查实际 FFT 网格一致。CUDA 对两版都执行完整回归。四项新增测量在 512×256 与 513×257 薄膜上记录独立退磁场及含退磁的有效场，预热 8 次，每个样本同步计时 32 次求值。关闭退磁的归约通过并不证明大规模 FFT 可用。以下命令让两个端点各产生一次真实的长线退磁卷积，使用独立进程隔离库内断言。

```bash
for fp in SINGLE DOUBLE; do
  MUMAXPLUS_FP_PRECISION="$fp" \
  PYTHONPATH="$MUMAXPLUS_BUILD_ROOT/$MUMAXPLUS_BACKEND/V11/$fp/src/bindings:$PWD" \
    "${PYTHON:-python3}" test/metax/test_fft11.py || exit 1
done
```

## V0.6 至 V0.10 设备验证

[阅读 V0.10 开发报告](reports/v0.10/MuMaxPlus-MetaX-v0.10.pdf) · [LaTeX 源稿](reports/v0.10/MuMaxPlus-MetaX-v0.10.tex) · [测试数据](test/metax/results/v0.10/)

本仓库是独立的开源移植。按 [开发记录](CHANGELOG.md) 选择构建版本。V06 优化均匀场累加，V07 优化薄膜 FFT，V08 复用同一阶段的宿主退磁场，V09 优化最大值归约，V10 加速均匀单层铁磁体的交换场，在条件允许时融合全局偏置，并修复撤销时间项后设备数据未清除的问题。每个版本包含前序改动，可选择上一个版本进行回退。V05 保留原始优化基准。

### Linux 单卡环境

使用带 mxcc、mcFFT 和 mcRAND 开发文件的 MXMACA SDK。Python 扩展需要 Python 3.11 以上及开发头文件、C++17、CMake 3.24 或以上版本和 Make 或 Ninja。以下命令在已克隆的仓库根目录执行。

```bash
git submodule update --init --recursive
export MACA_PATH=${MACA_PATH:-/opt/maca}
export MUMAXPLUS_BACKEND=METAX
export MUMAXPLUS_VARIANT=V10
mx-smi -L
bash test/metax/check.sh probe
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install 'cmake>=3.24,<4' ninja 'numpy>=2' scipy matplotlib 'pyovf>=0.2.15' tqdm pytest
export CMAKE_GENERATOR=Ninja
bash test/metax/verify.sh
```

设备探针应出现 `PASS METAX fp32` 和 `PASS METAX fp64`。只在有 SDK 的构建机上可运行 `bash test/metax/check.sh compile`，该模式不跑设备代码。改成 `MUMAXPLUS_BACKEND=CUDA` 即可验证 NVIDIA 对照路径。

### 比较方法

`verify.sh` 默认在指定后端构建 V09 和 V10，按精度执行回归测试，再启动独立进程交替测试。指定 V06 至 V09 时仍与 V05 对照。每次在 `build/check/verify-<后端>-<随机串>/` 中新建日志和 JSON。通过 `MUMAXPLUS_VERIFY_PRECISIONS=SINGLE` 可只跑单精度。指定 `MUMAXPLUS_EXPECT_DEVICE=C550` 后，若运行时设备名称不包含 C550，对照程序会停止。比较进程使用 Python 隔离模式，请在虚拟环境中安装依赖。默认各跑两轮，每轮七次，可用 `MUMAXPLUS_ROUNDS` 和 `MUMAXPLUS_REPEATS` 调整。结果应以实际设备名称、测试退出码和对应精度的 JSON 为准。只有探针通过时仍需验证完整求解器。

V10 额外使用 1024×512 的无退磁铁磁薄膜测量交换场、有效场和整步。两个场算子各预热 8 次，每个计时样本在两次同步之间连续调用 32 次，报告每次求值的平均时间。场值回读在计时区间外。复现本轮采样量时，设置 `MUMAXPLUS_ROUNDS=6` 和 `MUMAXPLUS_REPEATS=11`。原报告在 RTX 5070 Ti 上测量。后续 C550 实测通过了 smooth 同卡对照，完整回归在大网格处遇到 mcFFT 断言。

其余五组确定性算例包含 128×64 均匀偏置场、512×256 和 513×257 薄膜、双子晶格和三子晶格。固定步每次前进 10 fs，计时前后同步，逐格回读及总能量求值在计时区间外。另用 Heun 检验拒步回滚。单精度磁化绝对误差、能量相对峰值误差、接受时间相对误差上限均为 2e-5，双精度为 1e-11。比例为基准版中位耗时除以候选版中位耗时。比例低于 1 表示变慢，数值测试通过不代表性能改善。

V07 至 V10 默认 `MUMAXPLUS_FFT_RANK=auto` 及 `MUMAXPLUS_FFT_PADDING=compact`。单层可用 `MUMAXPLUS_FFT_RANK=3` 强制三维计划，或用 `MUMAXPLUS_FFT_PADDING=smooth` 比较小质因子填充。两者都在创建 FFT 执行器前设置。后者仅调整卷积工作网格，每轴最多增加 1/12，使用额外显存。更换后端或 SDK 后使用独立构建目录。云容器需要另行关闭，脚本不处理租赁或计费。

## V0.5 积分器内核融合

在 `metax-v0.5` 分支上设置 `MUMAXPLUS_VARIANT=V05` 启用融合路径。原 V0.4 保留在分支 `metax-v0.4` 和标签 `metax-v0.4-frozen`，提交为 `552799f`。可在当前源码中选择 `BASELINE`、`V03`、`V04` 或 `V05`。未设置时仍为 `BASELINE`。

准备好下文的 Linux 依赖后，在源码根目录运行。只有 SDK 时可以执行 `compile`，请在有匹配驱动和设备的实例上执行 `probe`、`full` 和 `compare05`。

```bash
export MACA_PATH=/opt/maca
export MUMAXPLUS_BACKEND=METAX
export MUMAXPLUS_VARIANT=V05
bash test/metax/check.sh compile
bash test/metax/check.sh probe
export MUMAXPLUS_ROUNDS=4 MUMAXPLUS_REPEATS=21
bash test/metax/check.sh compare05
MUMAXPLUS_FP_PRECISION=DOUBLE bash test/metax/check.sh compare05
```

`compare05` 分目录构建 V04 和 V05，先运行两版的 `full` 检查，再用独立进程交替加载和计时。结果保存在 `build/check/<后端>/compare05-<精度>.json`。要单测 V05 可执行 `bash test/metax/check.sh full`。在 NVIDIA 机器上将后端改为 `CUDA`。

已有封存扩展时，可直接指定两个版本的二进制目录。运行前确保 Python ABI、运行时库、后端和精度匹配。

```bash
python3 test/metax/compare05.py --backend METAX --precision SINGLE \
  --v04 build/check/METAX/V04/SINGLE/src/bindings \
  --v05 build/check/METAX/V05/SINGLE/src/bindings \
  --rounds 4 --repeats 21 --output build/check/METAX/compare05-SINGLE.json
```

### 融合范围

- `src/core/rungekutta.cpp` 按原顺序打包非零系数和三分量导数的设备指针。内置的五种 Runge–Kutta 方法最多有七个阶段。普通三分量变量和归一化变量共用更新内核。自定义派生变量、其他分量数及超出容量的系数行保留原赋值路径。
- `src/core/fieldops.cu` 从步初快照读取初值，在寄存器中累加各项。仅磁化等归一化变量执行原有的平方和与倒平方根运算。每个阶段只写回一次，掩膜外置零。位移和速度保留原有尺度。导数求值、热噪声采样、动态回调和拒步回滚沿用 V0.4。
- `src/core/reduce.cu` 直接用两组嵌入权重之差累加误差向量，并在同一内核求最大范数的块内结果。网格不足 4096 格时单块完成，大网格复用原来的第二次归约。无需分配完整的三分量误差场。

### 对比方法

计时覆盖 128×64 和 512×256 网格开关退磁的 Dormand–Prince 固定步长、65×65 自适应阻尼进动，以及 129×65 的 Cash–Karp 步进。固定步长每个样本推进 4 步，自适应推进 4 ps。每轮每版先预热两次，再同步计时，回读和逐格比较置于计时区间外。每轮交换两版顺序，默认 2 轮、每轮 11 次。上述命令采用 4 轮、每轮 21 次。

JSON 中的 `speedup` 是合并各轮后 V04 中位耗时除以 V05 中位耗时，低于 1 表示变慢。`faster_pairs` 统计 V05 中位耗时更低的轮数。程序逐格比较所有计时终点并核对自适应进动解析解。额外回归覆盖几何掩膜、冻结点、末尾网格触发拒步、磁化和弹性变量共同推进。

## V0.4 积分器和 FFT

V0.4 使用分支 `metax-v0.4`，以 `MUMAXPLUS_VARIANT=V04` 启用。保留的 V0.3 分支和标签 `metax-v0.3-frozen` 均指向 `85dadb6`。同一份 V0.4 源码也可选择 `V03` 或 `BASELINE`，默认仍为 `BASELINE`。下文的实例运行步骤列出了依赖。

```bash
export MACA_PATH=/opt/maca
export MUMAXPLUS_BACKEND=METAX
export MUMAXPLUS_VARIANT=V04
bash test/metax/check.sh compile   # 仅编译、链接、导入和主机检查
bash test/metax/check.sh probe     # 从这一步起需要可用的沐曦设备
bash test/metax/check.sh compare04
MUMAXPLUS_FP_PRECISION=DOUBLE bash test/metax/check.sh compare04
```

`compare04` 会在独立目录构建 V03 和 V04，分别运行完整检查，再用独立进程加载两个扩展。单独测 V04 用 `bash test/metax/check.sh full`。在 NVIDIA 环境把后端改为 `CUDA`。如需精确复用先前封存的 V0.3 二进制，可把预先编译的两个扩展所在目录传给脚本。请使用相同 Python ABI、后端和精度。

```bash
python3 test/metax/compare04.py --backend METAX --precision SINGLE \
  --v03 build/check/METAX/V03/SINGLE/src/bindings \
  --v04 build/check/METAX/V04/SINGLE/src/bindings \
  --rounds 4 --repeats 21 --output build/check/METAX/compare04-SINGLE.json
```

- 固定步长的 Dormand–Prince 在第七阶段已得到五阶解。普通步进只计算六次导数。自适应仍计算第七次导数估计误差，拒步时回滚。本步求值过动态参数时保留完整的七次调用和最终赋值。不同步之间不缓存导数。热噪声仍按原方式采样。各 RK 方法跳过系数为零的累加。
- 单次退磁场评估用一次三分量正变换和一次三分量逆变换。频域乘法先读取三个分量，再就地写回。实空间核仍提供全部六个分量。只有核网格厚度为 1 且 z 原点为 0 时，频域核才省略 xz 和 yz。非共面单层和三维仍使用六项。创建执行器时单独完成核的预变换。
- 默认运行 2 轮，每轮对调两个版本的运行顺序。每轮每个版本先预热 2 次，再同步计时 11 次，合并各轮样本取中位数。用 `MUMAXPLUS_ROUNDS`、`MUMAXPLUS_REPEATS` 调整轮数和每轮样本数。固定步长每个样本推进 4 步，自适应每个样本推进 4 ps。FFT 计时包含填充、正逆变换、频域乘法和裁剪，排除建计划和主机回读。程序逐格比较磁化及杂散场，并核对阻尼进动解析解。
- `compare04-<精度>.json` 包含逐次计时、最大绝对误差和 V03 耗时除以 V04 耗时。小于 1 表示变慢。`owned_spectra_bytes` 按实际核网格和精度计算执行器持有的复数频谱，平面从 12 份降至 7 份，其他情况从 12 份降至 9 份。可用运行时共享库时，`device_free_delta_bytes` 记录创建额外杂散场前与计时结束后整卡可用显存之差，包含库工作区、内存池和其他进程的影响，不能当成进程峰值。

## V0.3 与原版并排对比

本地 Git 标签 `metax-v0.1` 和分支 `metax` 保留了原始移植提交 `ae86f09`。优化分支为 `metax-v0.3`。在优化分支用 `MUMAXPLUS_VARIANT=BASELINE` 选择原有算法和同步方式，用 `MUMAXPLUS_VARIANT=V03` 选择优化路径。默认是 `BASELINE`。两者共享 `mumaxplus` Python 接口和扩展名，请分开加载。

在下节所列依赖就绪后，可以用一条命令构建两个版本，先跑回归测试，再比较性能。

```bash
export MACA_PATH=/opt/maca
MUMAXPLUS_BACKEND=METAX bash test/metax/check.sh compare
MUMAXPLUS_BACKEND=METAX MUMAXPLUS_FP_PRECISION=DOUBLE bash test/metax/check.sh compare
```

检查脚本会按后端、版本和精度分开构建。两个 Python 子进程分别核对扩展路径及编译标识。每组先预热 2 次，再取 7 次计时中位数，可用 `MUMAXPLUS_REPEATS=11` 调整。计时包含等待 GPU 完成的时间。结果、逐次耗时和数值误差保存在 `build/check/METAX/compare-SINGLE.json` 或 `compare-DOUBLE.json`。加速比取基线耗时除以 V0.3 耗时。小于 1 表示该算例变慢。

对比覆盖 31×17 与 1024×1024 网格的平均磁化和最大力矩，以及 128×64 薄膜上开启和关闭退磁场的固定步进。每个动力学样本推进 4 个 Dormand–Prince 步，并在计时区间外逐格比较完整磁化矢量。固定步长方便对齐轨迹。自适应步进与弛豫收敛有单独的数值回归测试。请在同一张空闲卡上比较同精度结果。

### V0.3 的实现范围

- `src/core/reduce.cu` 对至少 4096 格的场使用两级归约，第一阶段最多 256 个线程块，每块 256 线程，第二阶段汇总。阈值和上限尚需在目标卡上调优。浮点求和顺序可能变化。
- `src/cudautil/cudalaunch.hpp` 允许同一条流内连续提交内核。主机数据传输、资源销毁和 Python 时间积分返回前保留同步。可以调用 `mumaxplus._cpp.synchronize()` 等待当前流。调试时直接用 CMake 传入 `-DMUMAXPLUS_SYNC_LAUNCHES=ON` 恢复逐次等待。
- `src/core/field.cu` 直接分配各场分量，最多三个分量的地址由内核参数携带。更多分量沿用设备指针表。显存池复用依赖所有读写留在同一条流上。
- `src/physics/relaxer.cpp` 对每个子晶格只计算一次弛豫力矩，再做自点积。布尔归约、线性求解器的归约和 FFT 变换算法保持原样。

## 在沐曦 Linux 实例上运行

选择带驱动和 **MXMACA 开发工具链** 的 x86-64 Linux 环境。运行时镜像可能缺少编译器。需要 Bash、CMake 3.24 以上、Ninja 或 Make、C++17 工具链以及 mxcc。完整构建还需要 mcFFT、mcRAND、Python 3.11 以上和相应开发头文件。若使用本项目的源码压缩包，已附带锁定的 pybind11。若使用 Git 副本，请先执行 `git submodule update --init --recursive`。

```bash
# 在解压后的项目根目录执行。按实例实际目录设置 MACA_PATH。
export MACA_PATH=/opt/maca
export MUMAXPLUS_VARIANT=V05
bash test/metax/check.sh probe
```

先确认输出包含 `PASS METAX fp32`、`PASS METAX fp64` 和全部 CTest 通过。该步骤检查 LLG 力矩、Néel 矢量、设备内存拷贝、尾部写入及同步，不需要 Python 或 FFT。

```bash
# 在独立 Python 环境中安装缺失依赖
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install 'numpy>=2' scipy matplotlib 'pyovf>=0.2.15' tqdm pytest
bash test/metax/check.sh full
MUMAXPLUS_FP_PRECISION=DOUBLE bash test/metax/check.sh full
```

`full` 会重用已构建的探针，然后编译 Python 扩展，核对扩展路径、后端和精度，执行单自旋进动、加权 Néel 矢量、热噪声、归约和杂散场测试。单自旋实验输出的 `max_error` 是四个四分之一周期采样点上数值解与解析解的最大欧氏距离。最后还需确认 pytest 退出码为零。

## 分开检查编译和运行

```bash
bash test/metax/check.sh host     # 只需 CMake 和普通 C++17 工具链
bash test/metax/check.sh compile  # 有 SDK 和 Python、没有沐曦设备时使用
MUMAXPLUS_BACKEND=CUDA bash test/metax/check.sh full  # NVIDIA 对照环境
```

`compile` 会构建探针和扩展并检查 Python 导入及网格构造，跳过 GPU 执行。若在没有可用沐曦设备的机器上执行 `probe` 或 `full`，初始化失败会直接报错。运行和编译分开记录。开发期间用过的环境为 Ubuntu 24.04、MXMACA 3.11.0.38、CMake 3.31 和 Python 3.12。生成的设备代码使用 mxcc 默认目标。在目标机器上请用匹配的 SDK 和驱动重新构建。

脚本默认把输出放入 `build/check/<后端>/<版本>/<精度>`。可设 `CMAKE_BUILD_PARALLEL_LEVEL=2` 降低内存占用，或设 `MUMAXPLUS_BUILD_ROOT` 切换构建目录。切换 SDK 时请用新目录。

## 单独重跑进动实验

```bash
export MACA_PATH=/opt/maca
export LD_LIBRARY_PATH="$MACA_PATH/lib:$MACA_PATH/lib64:$MACA_PATH/mxgpu_llvm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MUMAXPLUS_FP_PRECISION=SINGLE
export PYTHONPATH="$PWD/build/check/METAX/V05/SINGLE/src/bindings:$PWD"
python3 -P -c 'import mumaxplus as m; assert (m.GPU_BACKEND, m.GPU_VARIANT) == ("METAX", "V05"); print(m.GPU_BACKEND, m.GPU_VARIANT, m.FP_PRECISION)'
python3 -P test/metax/test_physics.py
```

## 开发入口

- `cmake/MetaX.cmake` 选择 mxcc，配置 MACA 源文件和跨编译单元的设备链接。
- `src/cudautil/mumax_{runtime,fft,rand}.hpp` 适配 MXMACA 运行时、mcFFT 和 mcRAND。
- `src/physics/spinops.hpp` 是主机测试与实际内核共同使用的计算函数。
- 普通 CMake 构建选择 `-DMUMAXPLUS_BACKEND=METAX -DMUMAXPLUS_VARIANT=V05`。通过 setuptools 构建时设置环境变量 `MUMAXPLUS_BACKEND=METAX`、`MUMAXPLUS_VARIANT=V05` 和 `MUMAXPLUS_FP_PRECISION=SINGLE`。建议为不同版本使用独立虚拟环境，避免安装同名扩展时覆盖原版。

参考 [mxcc 编译器指南](https://developer.metax-tech.com/api/client/document/preview/554/C500_mxccCompilerGuide_CN.html)、[MXMACA 运行时 API](https://developer.metax-tech.com/api/client/document/preview/885/index.html) 和 [mcRAND API](https://developer.metax-tech.com/api/client/document/preview/361/mcRAND_API_Reference_CN.html)。
