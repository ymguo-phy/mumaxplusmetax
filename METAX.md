# MuMax+ 沐曦后端构建指南

本分支基于 [mumax/plus 的 20d8980](https://github.com/mumax/plus/commit/20d8980f3edfddfb1952f0f4bdfad92478d3ba0d)，使用原版 Python API。直接调用 CMake 或 pip 时默认选择 CUDA。这里的检查脚本默认选择 METAX。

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
export MUMAXPLUS_VARIANT=V04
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
export PYTHONPATH="$PWD/build/check/METAX/V04/SINGLE/src/bindings:$PWD"
python3 -P -c 'import mumaxplus as m; assert (m.GPU_BACKEND, m.GPU_VARIANT) == ("METAX", "V04"); print(m.GPU_BACKEND, m.GPU_VARIANT, m.FP_PRECISION)'
python3 -P test/metax/test_physics.py
```

## 开发入口

- `cmake/MetaX.cmake` 选择 mxcc，配置 MACA 源文件和跨编译单元的设备链接。
- `src/cudautil/mumax_{runtime,fft,rand}.hpp` 适配 MXMACA 运行时、mcFFT 和 mcRAND。
- `src/physics/spinops.hpp` 是主机测试与实际内核共同使用的计算函数。
- 普通 CMake 构建选择 `-DMUMAXPLUS_BACKEND=METAX -DMUMAXPLUS_VARIANT=V04`。通过 setuptools 构建时设置环境变量 `MUMAXPLUS_BACKEND=METAX`、`MUMAXPLUS_VARIANT=V04` 和 `MUMAXPLUS_FP_PRECISION=SINGLE`。建议为不同版本使用独立虚拟环境，避免安装同名扩展时覆盖原版。

参考 [mxcc 编译器指南](https://developer.metax-tech.com/api/client/document/preview/554/C500_mxccCompilerGuide_CN.html)、[MXMACA 运行时 API](https://developer.metax-tech.com/api/client/document/preview/885/index.html) 和 [mcRAND API](https://developer.metax-tech.com/api/client/document/preview/361/mcRAND_API_Reference_CN.html)。
