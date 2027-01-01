# 动态断层 GPU 实现三方性能对比（I-3）

## 测试环境与方法

- GPU：NVIDIA A40 46 GB（物理卡 1，`CUDA_VISIBLE_DEVICES=1`），CUDA 11.8，
  CUDA-aware OpenMPI 4.1.5，驱动与工具链见上文；所有正式计时均在卡空闲时
  串行执行。
- 三者：
  - `dynamic-zhangwq`：`/data/lihl/code/dynamic-zhangwq`，复制至
    `/home/lihl/.hermes/cache/scratch/perf_compare/zhangwq_repo` 后用其
    Makefile 编译（未修改源码）。
  - `gpu-CGFD3D-dynamic`：`/data/lihl/code/gpu-CGFD3D-dynamic`，复制至
    `.../perf_compare/old_repo` 后用 Makefile 编译（`SMCODE=sm_86`，未修改
    源码）。
  - `cgfd3d-dynamic-cuda`：当前仓库 Python/CUDA 实现。
- 公共参数：均匀弹性介质 `rho=2670, vp=6000, vs=3464`，自由顶面，
  CFSPML，slip-weakening `mu_d=0.275, Dc=0.4 m`；断层几何/初始应力采用
  同一组物理输入（`dynamic-zhangwq` 的初始应力文件在临时目录补了其读取器
  要求的 `dTx/dTy/dTz=0` 变量，几何与应力数值不变）；关闭 snapshot、导出
  网格/介质、台站输出和快照，断层时间序列关闭到仅保留每步循环外的初始帧。
- 单步耗时：用 200 步与 400 步两次运行的增量/200 得到斜率，扣除
  预处理、初始帧 I/O 和启动开销；同时给出 Nsight Systems 统计的纯 GPU
  kernel 总时间/步。`dynamic-zhangwq` 的循环为 `it=0..nt`（NT+1 次
  RK 步），`gpu-CGFD3D-dynamic` 的驱动循环为
  `number_of_time_steps+1` 次；新旧两版内部计时分别使用高精度/整秒
  `time_t`（旧版内部 `Runing Time of time` 为整秒精度，故旧版采用
  wall-clock 200↔400 差作为斜率，与 Nsight Systems 的 131.6/179.7 ms/步
  交叉校验一致）。
- 为覆盖唐山几何，另做一组可行的缩小唐山几何（`200×460×230`，从完整
  唐山断层中心截取 `j=476..935, k=80..309`，其余参数相同），因为未修改
  的 `dynamic-zhangwq` 在完整 `200×1007×310` 唐山网格触发非法显存访问
  （见下文原因）。`dynamic-zhangwq` 固定把断层放在 `i=NX/2=100`（0-based），
  故性能测试的唐山配置中 `cgfd3d`/old 的 `fault.x_index` 取 100 与之一致
  （相对正式唐山案例的 99 仅平移一个网格，不改变计算量）；缩小唐山网格
  的活跃断层区域也通过配置掩码对齐（new/zw 均为 `j=23..436,k=23..229`）。

## 单步耗时结果

### 1. 平面断层 TPV（`100×460×230`, `dt=0.004 s`）

| 实现 | 200 步 | 400 步 | 单步斜率 | Nsight GPU kernel/步 | kernel 启动/步 | `cudaDeviceSynchronize`/步 |
|---|---:|---:|---:|---:|---:|---:|
| `dynamic-zhangwq` | 105.54 ms/步 | 105.55 ms/步 | **105.56 ms/步** | 105.80 ms | 61.2 | 5.33 |
| `cgfd3d-dynamic-cuda` | 106.01 ms/步 | 105.96 ms/步 | **105.91 ms/步** | 106.12 ms | 54.1 | 9.05 |
| `gpu-CGFD3D-dynamic` | wall 32.05 s | wall 58.45 s | **132.01 ms/步** | 131.59 ms | 175.6 | 104.0 |

- 相对 `dynamic-zhangwq`：新 Python 版慢约 **0.33%**，旧版慢约
  **25.0%**。
- 新 Python 版 m/s 步与 Nsight kernel 时间之和一致（106.0 vs 106.1 ms），
  说明在该网格上 Python/pybind 调用空档 <1%；耗时几乎全部在 GPU kernel。

### 2. 缩小唐山几何（`200×460×230`, `dt=0.006 s`）

| 实现 | 单步斜率 | Nsight GPU kernel/步 | 相对 `dynamic-zhangwq` |
|---|---:|---:|---:|
| `dynamic-zhangwq` | **169.17 ms/步** | 169.73 ms | 基准 |
| `cgfd3d-dynamic-cuda` | **150.18 ms/步** | 150.46 ms | 快 11.2% |
| `gpu-CGFD3D-dynamic` | **180.04 ms/步** | 179.66 ms | 慢 6.4% |

在相同 `x=200` 的唐山几何上，新 Python 版比 `dynamic-zhangwq` 快约
11%，旧版最慢；原因见 kernel 占比与布局分析（新版的波场/PML 优势大于
其断层访存劣势）。

### 3. 完整唐山几何（`200×1007×310`, `dt=0.006 s`）

| 实现 | 单步斜率 | 说明 |
|---|---:|---|
| `cgfd3d-dynamic-cuda` | **456.28 ms/步** | solve 200/400 步分别 91.29/182.55 s |
| `gpu-CGFD3D-dynamic` | **532.08 ms/步** | wall 200/400 步分别 140.03/246.44 s |
| `dynamic-zhangwq` | 无法完成 | 未修改代码触发 illegal memory access |

`dynamic-zhangwq` 在完整唐山网格的失败定位：
`srcd/rk4.cu::fault_rk_stage2_cu` 用
`pos = (k1 * ny + j1) * 3` 访问 `Ts1/Ts2/Tn/tTs1/tTs2/tTn`，而这些数组
在 `alloc.cu` 中按 `nj*nk` 分配（`pos` 最大约为数组长度的 3 倍），在较小
的 TPV/缩小网格上越界写落在相邻 `cudaMalloc` 区域而未立刻触发错误，在
完整唐山网格上越界访问到未映射页导致失败。旧版/新版均可在完整唐山网格
运行；`dynamic-zhangwq` 唐山数据用缩小尺寸 `200×460×230` 对比，且三者的
活跃断层区域通过配置对齐（见上文配置：新/旧 `fault.grid` 与
`dynamic-zhangwq` `Fault_grid` 的掩码区域等价）。

## Nsight Systems 各内核占比

### TPV（20 步 profile；old 为 21 步循环，已按实际步数归一）

分类按每步毫秒数（以及占总 kernel 时间的百分比）：

| 类别 | `cgfd3d` 新 | `gpu-CGFD3D` 旧 | `dynamic-zhangwq` |
|---|---:|---:|---:|
| 断层速度/导数核 (`fault_velo` / `fault_dvelo`) | 37.17 ms (35.0%) | 36.04 ms (27.4%) | 2.01 ms (1.9%) |
| 断层应力核 (`fault_stress` / `fault_dstrs_f,b`) | 9.89 ms (9.3%) | 9.56 ms (7.3%) | 1.99 ms (1.9%) |
| 试探滑移弱化 (`trial`) | 3.01 ms (2.8%) | 2.87 ms (2.2%) | 0.48 ms (0.4%) |
| 断层-波场变换 (`wave2fault/fault2wave`) | 3.40 ms (3.2%) | 3.69 ms (2.8%) | 0.70 ms (0.7%) |
| 断层状态/RK 辅助 | 0.35 ms (0.3%) | 0.35 ms (0.3%) | 0.30 ms (0.3%) |
| 波场内部 (`rhs_inner` / `wave_deriv`) | 17.46 ms (16.5%) | 23.72 ms (18.0%) | 52.64 ms (49.8%) |
| 波场/PML RK 组合 (`rk_combine` / `wave_rk` / `wav_update`) | 22.77 ms (21.5%) | 27.76 ms (21.1%) | 24.29 ms (23.0%) |
| PML/自由面边界 | 11.78 ms (11.1%) | 27.14 ms (20.6%) | 23.21 ms (21.9%) |
| halo 打包/解包 | 0 (串行跳过) | 0.44 ms (0.3%) | 0 (串行跳过) |
| 初始化/其它 | 0.28 ms (0.2%) | 0.02 ms (0.0%) | 0.18 ms (0.2%) |
| 总计/步 | **106.12 ms** | **131.59 ms** | **105.80 ms** |

- 按“断层相关 kernel 家族”合计：新 **53.82 ms (50.7%)**，旧
  **52.51 ms (39.9%)**，`dynamic-zhangwq` **5.48 ms (5.2%)**。
- 按“波场内核+PML+RK 组合”合计：新 **52.02 ms (49.0%)**，旧
  **78.62 ms (59.7%)**，`dynamic-zhangwq` **100.15 ms (94.7%)**。

### 缩小唐山几何（`200×460×230`，20/21 步）

| 类别 | `cgfd3d` 新 | `gpu-CGFD3D` 旧 | `dynamic-zhangwq` |
|---|---:|---:|---:|
| 断层速度/导数核 | 52.34 ms (34.8%) | 45.70 ms (25.4%) | 3.20 ms (1.9%) |
| 断层应力核 | 13.33 ms (8.9%) | 11.23 ms (6.3%) | 3.18 ms (1.9%) |
| 试探滑移弱化 | 4.13 ms (2.7%) | 3.59 ms (2.0%) | 0.92 ms (0.5%) |
| 断层-波场变换 | 4.01 ms (2.7%) | 4.17 ms (2.3%) | 0.75 ms (0.4%) |
| 断层状态/辅助 | 0.39 ms (0.3%) | 0.35 ms (0.2%) | 0.45 ms (0.3%) |
| 波场内部 | 30.57 ms (20.3%) | 45.79 ms (25.5%) | 105.20 ms (62.0%) |
| 波场/PML RK 组合 | 33.42 ms (22.2%) | 40.71 ms (22.7%) | 35.59 ms (21.0%) |
| PML/自由面边界 | 11.82 ms (7.9%) | 27.47 ms (15.3%) | 20.26 ms (11.9%) |
| halo 打包/解包 | 0 | 0.60 ms (0.3%) | 0 |
| 初始化/其它 | 0.46 ms (0.3%) | 0.04 ms (0.0%) | 0.20 ms (0.1%) |
| 总计/步 | **150.46 ms** | **179.66 ms** | **169.73 ms** |

断层家族合计：新 **74.20 ms (49.3%)**，旧 **65.04 ms (36.2%)**，
`dynamic-zhangwq` **8.50 ms (5.0%)**；波场+PML+RK：新 **75.81 ms
(50.4%)**，旧 **113.97 ms (63.4%)**，`dynamic-zhangwq` **161.04 ms
(94.9%)**。

## 布局差别能解释多少慢的比例

### 关键证据：Nsight Compute 合并访问与存储吞吐

Nsight Systems 的 `gpukernsum`/`cudaapisum` 不提供逐 kernel 的 L1 sector
合并度与 DRAM 吞吐，故用同机 Nsight Compute（`--metrics`）补充了布局敏感
kernel 的指标（单步 replay；old 在 ncu 插桩下在初始化 `cudaMemcpy` 处
发生工具侧 segfault，未能采集；old 的 fault/transform kernel 源码与 new
相同，合并访问行为一致，nsys 时间也一致）。理想完全合并的 warp 一次
global load 应为约 **4 sectors/request**（32 lanes × 4 B = 128 B）。

| 实现/内核 | 每请求读取 sectors | 每请求写入 sectors | DRAM 吞吐 (%) | SM 吞吐 (%) | 说明 |
|---|---:|---:|---:|---:|---|
| new `sv_curv_col_el_iso_rhs_inner_kernel` | 4.04 | 3.70 | 95.6 | 25.6 | 波场主核，x 最快，完全合并 |
| new `trial_slipweakening_gpu` | 18.23 | 7.80 | 71.8 | 4.1 | 跨断层波场访问不合并 |
| new `sv_curv_col_el_iso_rhs_fault_velo_gpu` | **29.42** | **25.24** | 70.5 | 0.9 | 最严重，~7.4x load sector 膨胀 |
| new `sv_curv_col_el_iso_rhs_fault_stress_F_gpu` | **28.33** | **25.24** | 66.6 | 1.1 | ~7x load / ~6x store 膨胀 |
| zhangwq `wave_deriv_cu` | 5.73 | 5.96 | 21.1 | 82.0 | 计算受限（并非内存瓶颈） |
| zhangwq `trial_sw_cu` | 5.68 | 5.57 | 81.0 | 17.3 | 基本合并，仍略过取 |
| zhangwq `fault_dvelo_cu` | **5.68** | **5.81** | 75.3 | 45.6 | 比 new 少 5.2x/4.3x sectors |
| zhangwq `fault_dstrs_f_cu` | 15.63 | 5.81 | 71.4 | 30.8 | x/y/z 模板部分跨步，但仍优于 new |

结论：
- 断层面（j,k）在 new/old 的波场数组中按 `j*nx` 跨步，fault 区 6 个
  kernel（trial、fault_velo、fault_stress、fault2wave、wave2fault、
  fault_wave_combine）访问波场时每 warp 请求被拆成近 32 个 sector，而
  `dynamic-zhangwq` 的 y 最快布局下相邻线程沿 j 连续，请求约 5–6 个
  sector；前者 fault_velo 的 DRAM 读取量 4.32 GB/kernel（一次 launch）
  对比后者 0.218 GB（面积约 1/1.5），且 new 的 SM 吞吐仅 0.9%，表明它
  是典型的内存合并瓶颈。new trial 也因 18.23 sectors/request 而慢
  （3.01 ms vs 0.48 ms/step），fault_stress 同样膨胀。
- 定量拆分（TPV，nsys 每步时间）：
  - new 断层家族 53.82 ms vs zhangwq 5.48 ms，**多出 48.33 ms/步**，
    相当于 new 总时间 106.11 ms 的 **45.5%**。其中约 1.49 倍来自 new 的
    活跃区定义比 zhangwq 大（new `boundary_width=33` 覆盖 77,618 点，
    zhangwq `Fault_grid±10` 覆盖 52,002 点；这部分本身也带来约 1/3 的
    fault_velo 时间差），其余为同一活跃区域上的非合并访问与额外的
    fault2wave 调用/线程块形状差异。若只把布局和活跃区处理修正到
    zhangwq 水平，new 的断层家族可望降到约 5–8 ms/步，整体从 106 ms/步
    降到约 **58–60 ms/步**（约 1.8x 加速），比当前 zhangwq 的 105.6 ms/步
    快约 1.8x。
  - 但 new 的波场侧明显更快：new 波场+PML+RK = 52.02 ms vs zhangwq
    100.15 ms，**快 48.13 ms/步**（主要因为 new 的 8 个方向模板 inner
    核只算内点 4.3 ms/stage、PML 单核 2.85 ms/stage，而 zhangwq 的
    `wave_deriv_cu` 在单核内对全网格做 9 分量导数并乘除全局 PML 系数
    Bx/By/Bz（SM 82%），每 stage 约 13.2 ms，另有 6 个独立 PML kernel）。
  - 两者刚好抵消：TPV new 只比 zhangwq 慢 0.3 ms/步（0.33%）。
  - 缩小唐山几何上，三者的活跃断层区域已精确对齐（new/zw 均为
    j=23..436, k=23..229，共 85,698 点），new 波场侧快 85.2 ms/步，
    断层侧多 65.7 ms/步，净 new 比 zhangwq 快 19.3 ms/步（11.2%）；
    其中断层侧多出的 65.7 ms 相当于 new 总时间 150.46 ms 的
    **43.7%**。因此“布局慢”占新实现自身耗时的约 **44–46%**；它没有
    在总时间上表现为明显落后，是因为新实现的波场/PML 内核同时比参照
    实现快约 80 ms/步。
  - 布局惩罚随 x 方向长度放大：唐山缩小与 TPV 的断层面同为
    460×230，但 nx 从 106 增到 206 后，new `fault_velo` 从
    37.17 ms/步增到 52.34 ms/步（+41%，活跃点数仅 +10%），说明相邻
    j 间隔 `nx` 增大进一步降低缓存/合并效率；zhangwq 的 y-fastest
    布局没有这个问题。

### 其余慢在哪些内核（新代码相对于理想布局/参照）

1. **`sv_curv_col_el_iso_rhs_fault_velo_gpu`**：最大单项，35%（TPV）/
   34.8%（唐山缩小）；非合并访问 + 每线程遍历 7×7 邻域，ncu 显示
   29.4/25.2 sectors/request、DRAM 70.5%、SM 0.9%；而 zhangwq
   `fault_dvelo_cu` 仅 1.9% 总时间、0.5 ms/stage。改布局或为断层附近做
   共享内存转置块可消除绝大部分。
2. **波场 RK 组合（`rk_standard_combine_kernel` ×2：core 与 aux）**：
   新实现第 1 快项，21.5%（TPV）/22.2%（唐山缩小）。因为
   `solver_cuda.cu` 对 `dyn_fault` 显式关闭了融合 RK
   (`comb_exec.combine_enabled=0`)，导致每阶段需额外 2 个全网格 kernel
   遍历 104.9M + 84.7M 元素（TPV），新增约 5.7 ms/stage；zhangwq 的
   `wave_rk_cu` 也做独立全数组更新（23%），旧版 `wav_update/end` 为本
   21.1%。若为动态断层恢复融合 RK（或者至少把 wave+aux combine 合成
   一次），可直接省约 20 ms/步（TPV）。
3. **PML/自由面边界**：new 11.1% vs old 20.6%；new 已是单核合并面，
   比 old 的逐面 kernel 快 2.3x；但相对 zhangwq 的 21.9% 仍低，属于
   新版优势项，不是主要瓶颈（单核占用 10.7% 是因为网格中所有活跃 PML
   面都用同一 32×4×2 块）。
4. **波场内部核**：new 16.5%（8 个方向模板共 17.46 ms/步），速度优于
   old 18.0%（23.72）和 zhangwq 49.8%（52.64），不是慢项；但其 ncu
   DRAM 吞吐 95.6%，仍是带宽极限，后续可关注访存复用。
5. **`trial_slipweakening_gpu`**：2.8% vs zhangwq 0.4%；ncu 18.2/7.8
   sectors/request，仍受同一布局影响。
6. **`sv_curv_col_el_iso_rhs_fault_stress_F/B`**：9.3% vs 1.9%，同样
   受布局影响；method 1/2 分支在每点读取矩阵系数并乘加，ncu 28.3/25.2
   sectors/request。
7. **旧版额外慢点**：`sv_curv_col_el_iso_rhs_inner_gpu`（18.0% vs new
   16.5%）、逐面 PML（20.6% vs new 11.1%）、独立的多个 `wav_update/end`
   （21.1%）、以及每阶段 4 方向 × wave/fault 的 halo pack/unpack 和
   104 次/步 `cudaDeviceSynchronize`（旧版串行也执行这些 pack/unpack
   kernel）。这些解释了旧版比 new 慢约 25%（TPV）/17%（唐山完整）/
   20%（唐山缩小）。
8. **Python/torch 开销**：new 的 `timing solve` 与 nsys kernel 时间一致
   （TPV 106.0 vs 106.1；唐山缩小 150.2 vs 150.5），说明当前网格上
   Python/pybind 调用与每步 `set_levels`、chunk 收尾均未形成 GPU 空闲；
   但 new 每步有 9 次 `cudaDeviceSynchronize`（每阶段 fault 核内 2 次 +
   `sample_step` 1 次）和 54 次 kernel 启动，GPU 侧无法跨阶段/跨步重叠，
   在小网格或提高 I/O 频率时会是固定开销。zhangwq 为 5.3 次/步同步、
   61 次启动（PML 多 kernel），old 为 104 次/步同步、176 次启动（大量
   1D/小 pack/unpack kernel）。

## 改为 y 最快布局的改动范围评估（只评估，不改）

若把 `cgfd3d-dynamic-cuda` 的全局波场布局改成 `dynamic-zhangwq` 的
`pos = j + k*ny + i*ny*nz`（y 最快、j 连续、fault 平面 `(j,k)` 在内存
中连续）：

1. **CUDA 侧（约 20 个文件、约 60+ 个 `__global__`/模板核）**：
   - 所有波场内核的 `iptr = ix + iy*nx + iz*nx*ny`、`siz_iy`/`siz_iz`
     语义、线程映射（`threadIdx.x→j`、`threadIdx.y→k`、`threadIdx.z→i`）
     需逐个重写/重命名：`inner_drp.cuh`、`sv_curv_col_el_iso_gpu.cu`、
     `_vti`/`_aniso`/`_vis_iso`/`_ac_iso`、`sv_curv_col_boundary_gpu.cu`、
     `source_gpu.cu`、`solver_cuda.cu`（组合/采样/PG/快照/断层台站）、
     `fault_elastic_gpu.cu`、`fault_slipweakening_gpu.cu`、
     `fault_transform_gpu.cu`、`fault_wave_update_gpu.cu`、
     `fault_halo.cu`、`halo_exchange.cu` 及对应头文件
     `fault_compat.hpp`/`fd_t.h`/`grid.hpp`/`simulation.hpp`。
   - 其中 `fault_*.cu` 的 fault 平面数组本身已经 j 最快
     (`iptr_f = j + k*ny`)，但所有对 `w_tr` 的访问都假设 x 步长 1、
     y 步长 `siz_iy`、z 步长 `siz_iz`；改成 y 最快后需同步交换 x/y 的
     步长角色（fault 附近 x 方向变成大跨步、y 方向变 1），并确认
     `fault_dstrs_f/b`、`fault_dvelo` 的 7 点 x/y/z 模板偏移、自由面
     z 镜像、`united/rup_index` 判断、halo pack/unpack 的 y/z 步长。
   - 边界 PML/free-surface 的列循环（当前以 x 行为单位）与 `PmlFaceDesc`
     的 `abs_ni1/nj1/nk1`、全局 MPI 分区 block 形状均需改。
2. **Python 侧（约 15–20 个模块）**：
   - `cgfd3d/grid.py`（当前文档明确 x-fastest `(nz,ny,nx)` 张量）、
     `metric`/`medium*.py`、`boundary.py`、`fault.py`、`source.py`、
     `locate.py`、`io/fault.py`/`station.py`、`solver/allocation.py`、
     `solver/setup.py`、`solver/interface.py`、`solver/outputs.py`、
     `solver/runner.py` 中的张量形状、`.reshape/.permute/.transpose`、
     扁平指针表与 NetCDF 轴顺序都要改；输出文件/后处理/坐标导出对外
     维度的兼容性也需逐项核对（建议只在内部设备缓冲使用 y-fastest，
     输出时转置回现有 `(time,k,j)` 约定，避免破坏 post 接口）。
3. **测试与验证**：需要重跑所有单元测试、TPV/唐山短步逐字段对比、
   MPI y/z 拆分 bitwise 一致性、能源/边界回归；预计改动规模为
   **中等偏高（约 35–45 个文件，核心索引/模板改动数百处）**，风险集中在
   遗漏某个 kernel 的步长假设导致局部错值，收益是断层家族从约
   50% 总时间降到约 5–8%（预估 TPV 可快约 1.8x）。
4. **低风险替代路径**（不改全局布局）：
   - 只在断层邻域做共享内存块转置：fault kernel 以 8×8 或 16×8 的
     (i,j) tile 读入共享内存后沿 j 连续写 fault 数组、沿 x 连续读
     wavefield，可保留现有全局布局和其余内核不变，预计覆盖
     fault_velo/fault_stress/trial/fault2wave 等主要慢项；
   - 或把 fault kernel 的线程块改为 `threadIdx.x→i`（wavefield x 连续），
     每个线程负责一个 (j,k) 列的多个 i 点，配合共享内存转置；改动范围
     仅 `fault_*.cu` 与 `fault_compat.hpp`，远小于全局布局迁移；
   - 同时把 `rk_standard_combine_kernel` 与核心核的 RK 更新重新融合（或
     把 core+aux combine 合并），可再省约 20 ms/步（TPV）。
