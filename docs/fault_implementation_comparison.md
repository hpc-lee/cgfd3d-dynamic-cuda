# 动态断层实现差异对比（张伟强旧版 vs 新版 cgfd3d-dynamic-cuda）

> 说明：本文对应任务 I-2，对比对象是旧实现
> `/data/lihl/code/gpu-CGFD3D-dynamic`。张伟强
> `/data/lihl/code/dynamic-zhangwq` 作为快参照的三方实测性能、内存布局
> 合并访问统计与 y 最快布局改造评估，见
> `docs/fault_performance_comparison.md`。

本文逐项对比旧实现 `/data/lihl/code/gpu-CGFD3D-dynamic`（张伟强版，
`src/forward/*.cu`、`trial_slipweakening.cu`、`drv_rk_curv_col.cu`、
`gd_t.cu`）与当前仓库的新实现（`src_cuda/cuda/` 与 `cgfd3d/solver/`）。
对比只针对算法、数值实现、并行交换、内存布局和每步开销；不包含优化改动。

## 相同 / 不同总表

| 项目 | 旧实现（gpu-CGFD3D-dynamic） | 新实现（cgfd3d-dynamic-cuda） | 结论 | 影响 |
|---|---|---|---|---|
| 试探牵引力公式 | `trial_slipweakening_gpu`：`2*(M0*M1*dV/dt + M0*R1 - M1*R0)/(a0*(M0+M1))`，含 `M0*M1*dV/dt` 项；`Mrho=0.5*jac*rho`，`a0=1.2500392377` | `fault_slipweakening_gpu.cu` 同名内核保留同一公式和系数；`Mrho`、`jacvec`、`T0`、`Tau_c` 逻辑一致 | **相同**（串行数值一致）；MPI z 拆分时自由面距离改用 `free_offset` | 两者都保留 `M0*M1*dV/dt` 项（对滑移速率有一阶阻尼/罚项效果）；无新增数值差异 |
| 滑移积分方式 | `fault_var_update_gpu` 在每个时间步结束后用一步末速度差计算 `Vs1,Vs2,Vs=sqrt(...)`，直接 `Slip += Vs*dt`、`Slip1/2 += Vs1/2*dt`；四阶段内摩擦定律均用旧 `Slip` | `fault_var_stage_update_gpu` 在每个 RK 阶段用该阶段断层两侧速度计算 `Vs/Vs1/Vs2`，按 RK 权重 `[1/6,1/3,1/3,1/6]` 累加，仅第 4 阶段提交 `Slip += dt*Vs_RK`；摩擦定律在所有阶段仍用旧 `Slip`；另有 `fault_dt1_stage_update` 每阶段更新 method 2 的 `dT1/dt` | **不同** | 新实现是 RK4 权重积分，旧实现是一阶末态积分；Task C 的对比显示破裂时间/最终滑移有小幅变化（如唐山 dt 相同下中位破裂时间约 +0.024 s、最大滑移约 +0.0014 m）。旧 method 2 的 `dT1/dt` 每步只算一次（下一步四阶段复用），新实现每阶段更新，属有意修正 |
| 近断层 DRP / 镜像模板 | `trial_slipweakening_gpu` 用 3 点牵引力镜像 `l=1..3` 与 `a1..a3` 加权；`sv_curv_col_el_iso_fault_gpu.cu` 在 `rup_index_y/z` 内用 2 阶短模板 `MAC22`，外区用 5 点 DRP；自由面附近 `km<=3` 做 z 向镜像；split node 两侧分别更新 | `fault_slipweakening_gpu.cu` 与 `fault_elastic_gpu.cu` 保留同一镜像/短模板/自由面镜像公式；抽取 `fault_stress_update_tail` 共享尾部；自由面距离改为全局 `free_offset - iz`；波场内部核改用编译期方向模板和 3D 分块，自由面/边界拆成独立核 | **近断层公式相同，波场内核组织不同** | 串行断层结果与旧版一致（Task E 对比最大差异 Tn 24 Pa / Slip 8.9e-8 m）；`free_offset` 修正了 z 向 MPI 子块自由面判断；新波场核更利于编译期展开和占用率，但也改变了线程块形状与启动数 |
| PML | 旧 `sv_curv_col_el_iso_rhs_cfspml_gpu` 按面启动（最多 6 个面），`bdrypml` 每面独立 aux 数组，另用 `wav_update` 更新 aux；PML 与波场内核算术相同 | 新 `sv_curv_col_boundary_gpu.cu` 用单核 `boundary_pml_kernel<KIND>` 处理全部活跃面，`PmlWaveRhs` 在寄存器内累加多面贡献后一次写回；aux 统一展平为 `(4, aux_layer_len)`，非断层情形与主 RK 融合；断层情形关闭融合后走独立 combine | **方程/参数相同，核组织不同** | 单面/多面重叠角点避免多次全局读改写，启动次数减少；对断层工况因 `dyn_fault` 路径 `comb_exec.combine_enabled=0`，PML 核不融合 RK，仍保留独立 combine 核 |
| RK 组合 | 4 阶段 RK4 (`a=[0.5,0.5,1.0]`, `b=[1/6,1/3,1/3,1/6]`)；8 组方向对交替；每阶段单独启动 `wav_update/wav_update_end`、`fault_wav_update(_end)`、PML aux `wav_update` 等全数组更新核 | RK4 系数与 8 组方向对相同；非断层时将 RK 组合融合进 inner/free/PML 核；**但动态断层路径显式禁用融合**（`if (visco_gmb || dyn_fault) comb_exec.combine_enabled = 0`），改用 `rk_standard_combine_kernel`（wave 核心+aux）、`fault_wave_combine_kernel`、`rk_standard_combine_kernel` 单独处理，并增加每阶段 `fault_var_stage_update` 与 `fault_dt1_stage_update`（method 2） | **格式相同，组合路径不同** | 相同 RK 系数保证时间离散一致；动态断层工况新旧都要做独立全数组 RK 更新，但新实现多出每步/每阶段的 fault stage update、method 2 dt1 更新和多个独立组合核，增加了 kernel 数和访存遍历 |
| 边缘交换 | 旧 `macdrp_pack_mesg_gpu` / `macdrp_pack_fault_mesg_gpu` 与 unpack 函数对 y/z 四个方向逐个启动 pack/unpack 核，每个核后 `cudaDeviceSynchronize()`；每阶段 `MPI_Startall` + `MPI_Waitall` 同步等待；波场与断层 halo 各有 4 个请求；旧代码在串行 nprocs=1 时仍会调用这些 pack/unpack 核 | 新 `halo_exchange.cu` / `fault_halo.cu` 用独立非阻塞 stream 和 `compute_done/pack_done/unpack_done` 事件，先 y 后 z 分阶段交换；默认流通过 `cudaStreamWaitEvent(unpack_done)` 接收解包结果，不再使用设备级 `cudaDeviceSynchronize` 做解包等待；但 `halo_mpi_send/finish` 与 `fault_halo_send/finish` 仍在 y/z pack 后 `cudaEventSynchronize(pack_done)`，`begin()` 还会等待上一次 `unpack_done`；此外 `fault_elastic_gpu.cu` 每阶段仍显式 `cudaDeviceSynchronize()`，`sample_step` 每步也 `cudaDeviceSynchronize()` | **不同，且仍有同步点** | 新实现的边界交换不是完全异步：y/z 打包后仍有主机等待事件同步；但串行跳过 halo 核，MPI 下用事件替代部分设备级同步。旧实现每个 pack/unpack 核后强制整卡同步，串行也付出代价，通常更慢 |
| 内存布局 | 全部 FP32 SoA；GPU 数组由自定义 `cuda_malloc` 分配：波场 `v5d` 为 `4*ncmp*nx*ny*nz` 连续块，断层波场 `4*F*9*2*ny*nz`，断层输出 11 场独立数组；PML aux 每面独立数组；介质、度量、断层系数各自独立数组；CPU 侧保留 metadata/结构体 | 同样 FP32 SoA、x 最快（`nx`→`ny`→`nz`）；由 PyTorch 在 `allocate_device_buffers` 中分配 `(4,ncmp,siz_icmp)` wave、`(4,aux_layer_len)` pml_aux、`(F,11,nz,ny)` fault output 等张量，再把裸指针打包成扁平指针表传给 C++ `Simulation`；`fault_compat.hpp` 保存旧式结构体指针；PML aux 展平为单缓冲按面偏移 | **布局与数值类型相同，分配/生命周期不同** | 显存占用基本相当；新实现通过 PyTorch 缓存分配器管理，并多出 Python 侧 `WaveLevels` 视图与每步 `set_levels` 调用开销；旧实现主机/设备结构体复制更手工 |
| 每步 Python 开销与 I/O | 纯 C++ 主循环：`drv_rk_curv_col_allstep` 直接循环时间步和 RK 阶段；无 Python；I/O 在 C++ 内直接执行，每 `io_time_skip` 帧对 9 个断层变量逐个 `io_fault_pack_buff` 核 + `cudaMemcpy` D2H + `nc_put_vara_float`，且每次 `io_fault_nc_put` 都 `cudaMalloc/cudaFree` 临时设备缓冲；快照/切片/台站也在 C++ 直接写 | Python `runner.py` 每步循环 4 个 RK 阶段，每阶段调用 `sim.onestage`（pybind）；每步调用 `sim.sample_step`（内部 `fault_var_update` + `cudaDeviceSynchronize`）、`levels.rotate_levels`、`sim.set_levels`；每 `chunk_steps=10` 调用 `finish_chunk`，Python `gather_chunk_outputs`/`outputs.py` 用 netCDF4 写文件；断层输出按 chunk 缓存后每 `io_skip` 帧通过 `cudaMemcpy2D` 取回并批量写入，避免逐帧临时分配 | **不同** | 新实现每个时间步有约 6 次 Python/pybind 调用及每步设备同步；总步数大、网格小或 I/O 频繁时 Python/chunk 开销更明显；旧实现无 Python 开销但 I/O 逐帧同步且每帧分配/释放设备缓冲。I/O 关闭时主要差异是 Python 调用开销、额外独立核与每步同步；I/O 开启时新实现批量写通常优于旧实现逐帧分配 |

## 关键算法细节说明

### 1. 试探牵引力公式

旧 `src/forward/trial_slipweakening.cu` 与新
`src_cuda/cuda/fault_slipweakening_gpu.cu` 使用同一公式（`m=0` 为负侧，
`m=1` 为正侧）：

```text
Mrho[m] = 0.5 * jac * rho_f[m]
R[m]    = 0.5 * ( (2m-1) * R1[m] + DyT2[m] + DzT3[m] )
R1[0]   = a1*T1(i0-1) + a2*T1(i0-2) + a3*T1(i0-3)
R1[1]   = a1*T1(i0+1) + a2*T1(i0+2) + a3*T1(i0+3)
Trial   = 2 * (Mrho0*Mrho1*dV/dt + Mrho0*R[1] - Mrho1*R[0])
          / (a0 * (Mrho0 + Mrho1))
```

其中 `a0=1.2500392377, a1=1.5417647610, a2=-0.3334118088, a3=0.0416862855`，
`dV = V(+) - V(-)`，`T1` 为断层面上按 `jac*vec_n` 缩放的牵引力波场。
`M0 = Mrho0`、`M1 = Mrho1`，因此 `M0*M1*dV/dt` 项在新旧两版都保留。
新版本的改动仅是：新增 `free_offset` 使自由面镜像索引在 z 向 MPI 子块上
按全局自由面位置判断（旧版用局部 `nk - (iz+1)`，在 z 分解时会错位）；
以及结构体类型适配（`fault_gd_t` 等）。串行单卡上两者公式逐项相同。

摩擦定律也相同：按 `Tau_c = -friction*Tau_n + C0`，`friction` 在
`Slip <= Dc` 时线性弱化，`Trial_s0 >= Tau_c` 时钳制并置 `flag_rup=1`；
断层不能张开时把正法向牵引力置零。法向/剪切分量用 `vec_n/vec_s1/vec_s2`
投影。

### 2. 滑移积分与 method 2

旧实现：
- 每步末尾 `fault_var_update_gpu` 用 `f_end` 速度计算 `Vs,Vs1,Vs2`，
  并立即 `Slip += Vs*dt`、`Slip1 += Vs1*dt`、`Slip2 += Vs2*dt`；
- `fault_var_stage_update_gpu` 只把四阶段的 `tTn/tTs1/tTs2` 按
  `rk_b` 权重累加到输出 `Tn/Ts1/Ts2`；
- method 2 的 `hT1 = (T1_fault - mT1)/dt` 在 `fault_var_update_gpu`
  每步计算一次，下一步四个阶段都使用同一个 `hT1`。

新实现：
- `fault_var_stage_update_gpu` 在每阶段用该阶段 `f_cur` 两侧速度差计算
  `Vs1/Vs2/Vs`，按 RK 权重 `[1/6,1/3,1/3,1/6]` 累加；
- 仅在第 4 阶段执行
  `Slip += dt*Vs_RK`, `Slip1 += dt*Vs1_RK`, `Slip2 += dt*Vs2_RK`；
- 四阶段内试探牵引力仍读取上一时间步的 `Slip`（与旧实现一致，保证试验
  应力与摩擦力在同一阶段使用同一弱化状态）；
- 新 `fault_dt1_stage_update` 在 method 2 下每阶段用当前阶段断层牵引力与
  上一步 `mT1` 计算 `hT1`，`sample_step` 中的 `fault_var_update` 只负责
  步末 `Vs/Peak_vs/Init_t0/mT1` 更新，不再累积 `Slip`。

因此 Task C 之后：
- 滑移积分从一阶末态推进变为 RK4 权重推进，长期累积误差更小，但相同
  dt 下最终滑移/破裂时刻会有小幅差异；
- method 2 的 `dT1/dt` 从“一步一次、下一步四阶段复用”变为“每阶段更新”，
  这正是 Task C 的修正项，会改变断层两侧应力传递的瞬态细节。

### 3. 近断层 DRP / 镜像模板

两者相同部分：
- `trial_slipweakening_gpu` 中 `l=1..3` 的三点镜像牵引力，`Rx[m]` 用
  `a1..a3` 组合；
- 断层邻域速度/应力更新中，`rup_index_y=1/z=1` 区域用 `MAC22` 二阶
  短模板，其他区域用 5 点 DRP 模板；
- 自由面附近 `km<=3` 的 z 向镜像（`vecT3[n_free]=0`，之后反对称延拓）；
- 断层两侧 `split node`（`m=0/1`）使用相同镜像 traction image；
- 系数表、法向/切向向量、`jac` 的存储公式一致。

不同部分：
- 新版把断层邻域应力尾部公共逻辑抽成 `fault_stress_update_tail`，避免
  在 `fault_elastic_gpu.cu` 中重复维护两套公式；
- 新版的自由面距离用 `free_offset = global_nk - 1 - gk0`（串行时等价于
  旧版 `nk - (iz+1)`），修复了 z 向 MPI 分块时自由面镜像错位；
- 波场主内核：旧版 `sv_curv_col_el_iso_rhs_inner_gpu` 传运行时
  `lfdx/lfdy/lfdz` 表和 `fd_op_t`，一个 8×8×8 核覆盖所有点；新版用
  `template<int DX,int DY,int DZ>` 编译期方向展开、32×4×2 线程块和
  `launch_bounds(256)`，并把自由面/边界从主内核中分离；旧版在网格内部
  直接用运行时系数数组访存，新版用常量系数数组 `c_drp_coef`。

影响：断层面附近的离散公式新旧一致，串行输出一致（Task E 实测差异处于
浮点舍入量级）；波场 kernel 组织影响寄存器/占用率和指令缓存，是速度
差异的主要来源之一。但新版动态断层路径关闭了波场 RK 融合，因此主内核
仍需单独启动 combine 核，抵消了部分融合收益。

### 4. PML

- 方程相同：CFS-PML（CFS 参数 `alpha_max`, `beta_max`, `ref_vel`），
  六面按 `idim/iside` 配置，自由顶面不做 PML。
- 旧实现 `sv_curv_col_el_iso_rhs_cfspml_gpu` 按面循环启动 kernel，PML
  辅助变量按面独立分配；每阶段各面还要分别启动 `wav_update` 更新 aux。
- 新实现 `boundary_pml_kernel<KIND>` 一次处理所有活跃 PML 面，把同一
  网格点可能归属多个面的 RHS 在寄存器 `PmlWaveRhs` 中累加后只写一次；
  aux 展平成一份 `(4, aux_layer_len)` 缓冲，面偏移由 `PmlFaceDesc` 给出；
  PML 计算在非断层跑法中可与 RK 组合融合；但对 `dyn_fault` 明确关闭
  融合（`comb_exec.combine_enabled=0`），改由 `rk_standard_combine_kernel`
  单独组合 wave 核心和 aux。
- 影响：数值公式一致；新实现减少面核启动次数和重复全局读改写，尤其在
  多个 PML 面重叠的角区更少访存；但在断层工况下不能把 RK 更新融合进
  PML 核，PML 核本身仍按 `KIND` 模板分发。

### 5. RK 组合与时间推进

- RK4 系数、四阶段划分、8 组方向对 (`B/F` alternation) 与旧实现一致；
  旧版 `wav_update` 和 `wav_update_end` 分别实现
  `tmp = pre + a*rhs`、`end = pre + b*rhs`、`end += b*rhs`；
- 新实现把相同逻辑写入 `rk_combine_t`，在非断层时由 inner/free/PML 核
  在计算完每个点 RHS 后直接写 `tmp/end`，省去整场额外的 RK 核；
- 但 `solver_cuda.cu::onestage` 中 `if (visco_gmb || dyn_fault)` 明确
  `comb_exec.combine_enabled=0`，因此**本任务所有断层工况没有使用融合
  RK**，而是每阶段额外启动 `rk_standard_combine_kernel` 处理核心数组、
  aux 数组，并启动 `fault_wave_combine_kernel` 处理断层波场；
- 另外新实现每阶段在 `sv_curv_col_el_iso_fault_onestage` 之后调用
  `fault_var_stage_update`（包含 `Vs/Vs1/Vs2` 计算与累加、第 4 阶段提交
  `Slip`），method 2 额外调用 `fault_dt1_stage_update`；旧实现
  `fault_var_stage_update` 仅累加三个牵引力输出分量，method 2 的
  `hT1` 在步末统一计算一次。

影响：融合在断层工况被关闭后，新实现与旧实现同样有单独的 RK 更新遍，
且多出 stage update/dt1 update 等小核；这些额外的核在全网格尺度很小
（断层平面大小），但会导致每步 kernel 启动次数和 host 同步次数增加。

### 6. 边缘交换是否仍在同步

新实现确实比旧实现减少了设备级同步，但**断层边缘交换仍未完全异步**：

- `fault_halo.cu`：
  - `fault_halo_send` 在默认流记录 `compute_done`，让 halo stream 等待
    后启动 y 方向 pack 核，随后 `cudaEventSynchronize(pack_done)` 在主线程
    等待打包完成，再发 `MPI_Isend`；
  - `fault_halo_finish` 先 `MPI_Wait` y 收发，解包 y 并打包 z，再次
    `cudaEventSynchronize(pack_done)` 后发 z 的 `MPI_Isend`，`MPI_Wait` z
    收发后解包 z，记录 `unpack_done`，并让默认流
    `cudaStreamWaitEvent(0, unpack_done)`（这一步不阻塞主机）；
  - 下一个阶段 `fault_halo_begin` 调用 `fault_halo_wait_previous`，若上次
    unpack 未完成会 `cudaEventSynchronize(unpack_done)`。
- `halo_exchange.cu` 同样在 x/y/z 三阶段 pack 后调用
  `cudaEventSynchronize(pack_done)`，在下一阶段 `begin` 等待上一次
  `unpack_done`。
- 更关键的是：新 `fault_elastic_gpu.cu::sv_curv_col_el_iso_fault_onestage`
  在启动断层速度核和断层应力核后**各自显式
  `CUDACHECK(cudaDeviceSynchronize())`**；`solver_cuda.cu::sample_step`
  每步调用 `fault_var_update` 后也显式 `cudaDeviceSynchronize()`（即使
  `io_skip` 未到、没有帧输出）。这些是整卡同步，串行和 MPI 都会执行。

因此不能把新实现描述为“断层边缘交换已完全异步”：它只是把旧的“每个
pack/unpack 核后整卡同步 + 同步 MPI”改成“独立流/事件分阶段交换 +
少量主机事件等待”，但 fault 计算内部和每步采样处仍存在整卡同步。旧实现
的 `macdrp_pack_mesg_gpu` / `macdrp_pack_fault_mesg_gpu` 及 unpack 在
每个方向核后调用 `cudaDeviceSynchronize()`，且串行也会执行这些核。

### 7. 内存布局

- 两者均使用 FP32、分量优先（SoA）布局，x 方向步长 1，其次 y，再 z：
  `iptr = i + j*nx + k*nx*ny`（旧 `siz_iy=nx, siz_iz=nx*ny`）。
- 旧实现由 `alloc.cu` 用 `cuda_malloc` 分配多块独立数组：波场 4 层
  `v5d`、断层波场 4 层每断层 9 分量 `2*ny*nz`、PML aux 每面一份、
  断层输出 11 个字段、断层系数（`D21_1..head` 等每项一块
  `ny*nz*9`）、度量 10 个数组和介质数组；CPU 端保留大量 C 结构指针。
- 新实现由 `allocate_device_buffers` 在 PyTorch CUDA 上分配张量：
  `wave (4,ncmp,siz_icmp)`、`pml_aux (4,aux_layer_len)`、每个断层场
  `(F,...)` 张量，然后 `interface.py` 将所有设备指针压成扁平
  `ptr` 表 + 标量参数表传入 C++ `Simulation`；`solver_cuda.cu` 把指针
  重新装配到 `fault_compat.hpp` 的旧式结构体。PML aux 由多面独立块改为
  单块按面偏移。
- 影响：显存占用同量级，数值布局兼容旧内核写法；区别在分配器、
  生命周期和 Python 侧张量视图。新实现保留 `WaveLevels` 的多个
  PyTorch 视图并在每步 `set_levels` 重新传入指针，增加少量主机开销。

### 8. 每步 Python 开销与 I/O

新实现每步（`runner.py::run_time_step`）执行：
1. 4 次 RK 阶段的 Python 循环，每次调用 `sim.onestage(...)`（pybind），
   中间阶段调用 `levels.swap_tmp_rhs()`，最后阶段检查 ABLEXP；
2. `sim.sample_step(it)`（pybind）：内部 `fault_var_update` +
   `cudaDeviceSynchronize`，之后可能做 fault station kernel、采样核、
   PG 更新核和（命中 `io_skip` 时的）fault 帧拷贝；
3. `levels.rotate_levels()`（Python 对象交换）和 `sim.set_levels(...)`
   （pybind，传入 4 个（或有 aux 时 8 个）tensor）；
4. 每 `chunk_steps=10` 步调用 `sim.finish_chunk()`，Python
   `gather_chunk_outputs`/`OutputWriters.write` 把 chunk 转 numpy 并写
   NetCDF（断层输出在 `io_skip` 命中时用 `cudaMemcpy2D` 批量取回）。

旧实现的所有步骤在 C++ `drv_rk_curv_col_allstep` 中完成，没有 Python
调用；断层 I/O 每帧执行 9 次 `io_fault_pack_buff` 核 +
`cudaMemcpy` D2H + `nc_put_vara_float`（且每帧分配/释放一个设备临时
缓冲），台站/快照/切片同样在 C++ 内直接写。

影响：
- 关闭 I/O 时，新实现仍有约 6 次/步 Python→C++ 调用、每步一次
  `cudaDeviceSynchronize`（`sample_step`）以及每阶段断层核内同步，
  小网格/短步数时这些固定开销占比高；旧实现没有 Python/ pybind 开销，
  但串行也会启动多组 halo pack/unpack 核并做大量 `cudaDeviceSynchronize`
  （仅在 MPI 需要时理论可跳过，旧代码未跳过）。
- 开启 I/O（唐山案例 `io_skip=2`、`chunk_steps=10`、快照每 100 步）时，
  旧实现逐帧同步写 NetCDF 且逐帧 `cudaMalloc/cudaFree`；新实现把帧复制
  集中到 chunk 完成时再写，减少逐帧分配，但 Python 侧 chunk 转换和
  netCDF4 写入本身有开销，且断层时间序列的 `cudaMemcpy2D` 仍需在
  `sample_step` 中等待设备完成。

## 结论要点

- **数值层面**：试探牵引力公式（含 `M0*M1*dV/dt` 项）、摩擦定律、
  近断层镜像/DRP 模板和 RK 系数两版一致；有意改变的是滑移积分改为
  RK 权重积分、method 2 的 `dT1/dt` 改为每阶段更新，以及 MPI z 拆分
  的自由面距离修正。
- **性能层面**：新实现的差异不只在 Python 外壳；它保留了断层核内每
  阶段两次整卡同步、每步 `sample_step` 整卡同步，且在动态断层路径
  禁用了波场 RK 融合，并增加若干独立小核和每步 `set_levels` 调用；
  旧实现则在串行路径也会做大量 pack/unpack 同步核。因此两款实现的
  单步耗时需按实际 GPU、网格和 I/O 设置测量，不能只看 Python 调用或
  单个 kernel。
