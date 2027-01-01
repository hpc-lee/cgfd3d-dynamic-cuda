/*
 * CUDA simulation object for cgfd3d: persistent device state plus
 * time-stepping operators, boundary dispatch, sampling and snapshots.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <mpi.h>

#include "simulation.hpp"

#include "constants.h"
#include "constants.hpp"
#include "fd_t.h"
#include "cuda_common.h"
#include "medium_view.hpp"
#include "scaled_views.cuh"
#include "inner_drp.cuh"

#include "sv_curv_col_el_iso_gpu.h"
#include "sv_curv_col_boundary_gpu.cuh"
#include "halo_exchange.cuh"
#include "fault_halo.cuh"
#include "sv_curv_col_ac_iso_gpu.h"
#include "sv_curv_col_el_vti_gpu.h"
#include "sv_curv_col_el_aniso_gpu.h"
#include "sv_curv_col_vis_iso_gpu.h"
#include "fault_kernels.cuh"

namespace cgfd3d {

namespace {


int local_rank_from_env() {
  const char* keys[] = {
      "OMPI_COMM_WORLD_LOCAL_RANK",
      "PMI_LOCAL_RANK",
      "SLURM_LOCALID",
  };
  for (const char* key : keys) {
    const char* raw = std::getenv(key);
    if (raw == nullptr || *raw == '\0') continue;
    char* end = nullptr;
    long value = std::strtol(raw, &end, 10);
    if (end == raw) continue;
    if (value >= 0) return static_cast<int>(value);
  }
  return -1;
}

int mpi_local_rank_cpp(int mpi_rank, int mpi_size) {
  const int env_rank = local_rank_from_env();
  if (env_rank >= 0) return env_rank;
  if (mpi_size <= 1) return mpi_rank >= 0 ? mpi_rank : 0;
  int initialized = 0;
  MPI_Initialized(&initialized);
  if (!initialized) {
    int provided = 0;
    MPI_Init_thread(nullptr, nullptr, MPI_THREAD_FUNNELED, &provided);
  }
  char local_name[MPI_MAX_PROCESSOR_NAME];
  std::memset(local_name, 0, sizeof(local_name));
  int name_len = 0;
  MPI_Get_processor_name(local_name, &name_len);
  int world_size = 0;
  int world_rank = 0;
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
  if (world_size <= 1) return 0;
  std::vector<char> mine(MPI_MAX_PROCESSOR_NAME, '\0');
  std::strncpy(mine.data(), local_name, MPI_MAX_PROCESSOR_NAME - 1);
  std::vector<char> all(
      static_cast<size_t>(world_size) * MPI_MAX_PROCESSOR_NAME, '\0');
  MPI_Allgather(
      mine.data(), MPI_MAX_PROCESSOR_NAME, MPI_CHAR,
      all.data(), MPI_MAX_PROCESSOR_NAME, MPI_CHAR, MPI_COMM_WORLD);
  int local_rank = 0;
  for (int r = 0; r < world_rank; ++r) {
    const char* other = all.data()
        + static_cast<size_t>(r) * MPI_MAX_PROCESSOR_NAME;
    if (std::strncmp(other, local_name, MPI_MAX_PROCESSOR_NAME) == 0) {
      ++local_rank;
    }
  }
  return local_rank;
}

enum BufferIndex : int {
  kBufWave = 0,
  kBufPmlAux,
  kBufMetricJac, kBufMetricXiX, kBufMetricXiY, kBufMetricXiZ,
  kBufMetricEtaX, kBufMetricEtaY, kBufMetricEtaZ,
  kBufMetricZetaX, kBufMetricZetaY, kBufMetricZetaZ,
  kBufMdRho, kBufMdKappa, kBufMdLambda, kBufMdMu,
  kBufMdC11, kBufMdC13, kBufMdC15, kBufMdC33, kBufMdC35, kBufMdC55,
  kBufMdC66,
  kBufSourceMask, kBufSourceCombine,
  kBufSrcItBegin, kBufSrcItEnd, kBufSrcExtNum, kBufSrcExtIndx,
  kBufSrcExtCoef,
  kBufSrcFx, kBufSrcFy, kBufSrcFz,
  kBufSrcMxx, kBufSrcMyy, kBufSrcMzz,
  kBufSrcMxy, kBufSrcMxz, kBufSrcMyz,
  kBufBoundaryMatVx2Vz, kBufBoundaryMatVy2Vz, kBufBoundaryMatD,
  kBufPmlA, // 6 faces * 3 = 18 entries
  kBufFdFdxIndx = kBufPmlA + 18,
  kBufFdFdxCoef, kBufFdFdxShift, kBufFdFdxLen,
  kBufFdFdyIndx, kBufFdFdyCoef, kBufFdFdyShift, kBufFdFdyLen,
  kBufFdFdzIndx, kBufFdFdzCoef, kBufFdFdzShift, kBufFdFdzLen,
  kBufHaloSendX, kBufHaloRecvX,
  kBufHaloSendY, kBufHaloRecvY,
  kBufHaloSendZ, kBufHaloRecvZ,
  kBufSampleIndex, kBufSampleWeights, kBufSampleAccum,
  kBufAblexpEx, kBufAblexpEy, kBufAblexpEz,
  kBufSnapshotBase,
};

const char* const kCmpNames[NCMP] = {
    "Vx", "Vy", "Vz", "Txx", "Tyy", "Tzz", "Txy", "Txz", "Tyz",
};

LocalSnapBlock compute_local_snap_block(const SnapshotInfo& snap,
                                        const Grid& gd) {
  LocalSnapBlock lb;
  if (snap.ni <= 0 || snap.nj <= 0 || snap.nk <= 0) return lb;
  int cfirst = -1, clast = -1;
  for (int c = 0; c < snap.ni; ++c) {
    const int gi = (snap.i1 - gd.fdx_nghosts) + c * snap.di;
    if (gi >= gd.gi0 && gi < gd.gi0 + gd.ni) {
      if (cfirst < 0) cfirst = c;
      clast = c;
    }
  }
  int jfirst = -1, jlast = -1;
  for (int c = 0; c < snap.nj; ++c) {
    const int gj = (snap.j1 - gd.fdy_nghosts) + c * snap.dj;
    if (gj >= gd.gj0 && gj < gd.gj0 + gd.nj) {
      if (jfirst < 0) jfirst = c;
      jlast = c;
    }
  }
  int kfirst = -1, klast = -1;
  for (int c = 0; c < snap.nk; ++c) {
    const int gk = (snap.k1 - gd.fdz_nghosts) + c * snap.dk;
    if (gk >= gd.gk0 && gk < gd.gk0 + gd.nk) {
      if (kfirst < 0) kfirst = c;
      klast = c;
    }
  }
  if (cfirst < 0 || jfirst < 0 || kfirst < 0) return lb;
  lb.active = 1;
  lb.lni = clast - cfirst + 1;
  lb.lnj = jlast - jfirst + 1;
  lb.lnk = klast - kfirst + 1;
  lb.out_i0 = cfirst;
  lb.out_j0 = jfirst;
  lb.out_k0 = kfirst;
  lb.i1 = snap.i1 + cfirst * snap.di - gd.gi0;
  lb.j1 = snap.j1 + jfirst * snap.dj - gd.gj0;
  lb.k1 = snap.k1 + kfirst * snap.dk - gd.gk0;
  lb.di = snap.di;
  lb.dj = snap.dj;
  lb.dk = snap.dk;
  return lb;
}

int compute_snap_max_frames(const SnapshotInfo& snap, int nt_total,
                            int chunk_steps) {
  if (snap.dit <= 0) return 0;
  int max_frames = 0;
  for (int cs = 0; cs < nt_total; cs += chunk_steps) {
    const int ce = std::min(nt_total, cs + chunk_steps);
    int cnt = 0;
    for (int it = cs; it < ce; ++it) {
      if (it < snap.it1) continue;
      const int mod = (it - snap.it1) % snap.dit;
      const int num = (it - snap.it1) / snap.dit;
      const int steps = (nt_total - snap.it1) / snap.dit;
      if (mod == 0 && num <= steps) ++cnt;
    }
    if (cnt > max_frames) max_frames = cnt;
  }
  return max_frames;
}

// ---------------------------------------------------------------------------
// Sampling kernel: trilinear station interpolation (including its corner-5
// duplicate), plus line nodes.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float sample_load_index(
    const float* w_end, size_t idx, size_t siz_icmp) {
  (void)siz_icmp;
  return w_end[idx];
}

__device__ __forceinline__ void sample_accum_body(
    const float* __restrict__ w_end,
    const int* __restrict__ raw_idx,
    const float* __restrict__ recv_w,
    float* __restrict__ accum,
    int recv_slots, int line_slots, int stride, int local,
    size_t siz_icmp) {
  const int slot = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (slot >= recv_slots + line_slots) return;
  float val;
  if (slot < recv_slots) {
    const int* __restrict__ p = raw_idx + slot * 8;
    const float* __restrict__ w = recv_w + slot * 6;
    const float b0 = sample_load_index(w_end, p[0], siz_icmp);
    const float b1 = sample_load_index(w_end, p[1], siz_icmp);
    const float b2 = sample_load_index(w_end, p[2], siz_icmp);
    const float b3 = sample_load_index(w_end, p[3], siz_icmp);
    const float b5 = sample_load_index(w_end, p[5], siz_icmp);
    const float b6 = sample_load_index(w_end, p[6], siz_icmp);
    const float b7 = sample_load_index(w_end, p[7], siz_icmp);
    const float Lx1 = w[0], Lx2 = w[1];
    const float Ly1 = w[2], Ly2 = w[3];
    const float Lz1 = w[4], Lz2 = w[5];
    const float t0 = __fmul_rn(__fmul_rn(__fmul_rn(b0, Lx1), Ly1), Lz1);
    const float t1 = __fmul_rn(__fmul_rn(__fmul_rn(b1, Lx2), Ly1), Lz1);
    const float t2 = __fmul_rn(__fmul_rn(__fmul_rn(b2, Lx1), Ly2), Lz1);
    const float t3 = __fmul_rn(__fmul_rn(__fmul_rn(b3, Lx2), Ly2), Lz1);
    const float t5a = __fmul_rn(__fmul_rn(__fmul_rn(b5, Lx1), Ly1), Lz2);
    const float t5b = __fmul_rn(__fmul_rn(__fmul_rn(b5, Lx2), Ly1), Lz2);
    const float t6 = __fmul_rn(__fmul_rn(__fmul_rn(b6, Lx1), Ly2), Lz2);
    const float t7 = __fmul_rn(__fmul_rn(__fmul_rn(b7, Lx2), Ly2), Lz2);
    val = __fadd_rn(
        __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(t0, t1),
                                                          t2), t3), t5a),
                           t5b), t6), t7);
  } else {
    const int ls = slot - recv_slots;
    const int idx = raw_idx[recv_slots * 8 + ls];
    val = sample_load_index(
        w_end, static_cast<size_t>(idx), siz_icmp);
  }
  accum[static_cast<size_t>(local) * static_cast<size_t>(stride)
        + static_cast<size_t>(slot)] = val;
}

__global__ void __launch_bounds__(256) sample_accum_kernel(
    const float* __restrict__ w_end,
    const int* __restrict__ raw_idx,
    const float* __restrict__ recv_w,
    float* __restrict__ accum,
    int recv_slots, int line_slots, int stride, int local,
    size_t siz_icmp) {
  
    sample_accum_body(
        w_end, raw_idx, recv_w, accum, recv_slots, line_slots,
        stride, local, siz_icmp);
  
}

// ---------------------------------------------------------------------------
// Snapshot frame staging kernel
// ---------------------------------------------------------------------------
__device__ __forceinline__ bool solve6x6(
    double a[6][6], double b[6], double x[6]) {
  for (int col = 0; col < 6; ++col) {
    int piv = col;
    double maxv = fabs(a[col][col]);
    for (int r = col + 1; r < 6; ++r) {
      const double v = fabs(a[r][col]);
      if (v > maxv) { maxv = v; piv = r; }
    }
    if (maxv == 0.0) return false;
    if (piv != col) {
      for (int c = 0; c < 6; ++c) {
        const double tmp = a[col][c];
        a[col][c] = a[piv][c];
        a[piv][c] = tmp;
      }
      const double tb = b[col]; b[col] = b[piv]; b[piv] = tb;
    }
    const double diag = a[col][col];
    for (int c = col; c < 6; ++c) a[col][c] /= diag;
    b[col] /= diag;
    for (int r = 0; r < 6; ++r) {
      if (r == col) continue;
      const double f = a[r][col];
      if (f == 0.0) continue;
      for (int c = col; c < 6; ++c) a[r][c] -= f * a[col][c];
      b[r] -= f * b[col];
    }
  }
  for (int i = 0; i < 6; ++i) x[i] = b[i];
  return true;
}

__device__ __forceinline__ void stress_to_strain(
    const cgfd3d::ScaledMediumView& mv, size_t iptr,
    float Txx, float Tyy, float Tzz, float Txy, float Txz, float Tyz,
    float& Exx, float& Eyy, float& Ezz,
    float& Exy, float& Exz, float& Eyz) {
  if (mv.kind == 2 || mv.kind == 5) {
    const float lam = mv.lambda[iptr];
    const float mu = mv.mu[iptr];
    const float E1 = (lam + mu) / (mu * (3.0f * lam + 2.0f * mu));
    const float E2 = -lam / (2.0f * mu * (3.0f * lam + 2.0f * mu));
    const float E3 = 1.0f / mu;
    const float E0 = E2 * (Txx + Tyy + Tzz);
    const float diff = E2 - E1;
    Exx = E0 - diff * Txx;
    Eyy = E0 - diff * Tyy;
    Ezz = E0 - diff * Tzz;
    Exy = 0.5f * E3 * Txy;
    Exz = 0.5f * E3 * Txz;
    Eyz = 0.5f * E3 * Tyz;
    return;
  }
  double C[6][6];
  for (int r = 0; r < 6; ++r) for (int c = 0; c < 6; ++c) C[r][c] = 0.0;
  if (mv.kind == 3) {
    const double c11 = mv.c11[iptr], c13 = mv.c13[iptr],
                 c33 = mv.c33[iptr], c55 = mv.c55[iptr],
                 c66 = mv.c66[iptr];
    const double c12 = c11 - 2.0 * c66;
    C[0][0] = c11; C[0][1] = c12; C[0][2] = c13;
    C[1][0] = c12; C[1][1] = c11; C[1][2] = c13;
    C[2][0] = c13; C[2][1] = c13; C[2][2] = c33;
    C[3][3] = c55; C[4][4] = c55; C[5][5] = c66;
  } else {
    const double c11 = mv.c11[iptr], c12 = mv.c12[iptr],
                 c13 = mv.c13[iptr], c14 = mv.c14[iptr],
                 c15 = mv.c15[iptr], c16 = mv.c16[iptr],
                 c22 = mv.c22[iptr], c23 = mv.c23[iptr],
                 c24 = mv.c24[iptr], c25 = mv.c25[iptr],
                 c26 = mv.c26[iptr], c33 = mv.c33[iptr],
                 c34 = mv.c34[iptr], c35 = mv.c35[iptr],
                 c36 = mv.c36[iptr], c44 = mv.c44[iptr],
                 c45 = mv.c45[iptr], c46 = mv.c46[iptr],
                 c55 = mv.c55[iptr], c56 = mv.c56[iptr],
                 c66 = mv.c66[iptr];
    C[0][0] = c11; C[0][1] = c12; C[0][2] = c13; C[0][3] = c14; C[0][4] = c15; C[0][5] = c16;
    C[1][0] = c12; C[1][1] = c22; C[1][2] = c23; C[1][3] = c24; C[1][4] = c25; C[1][5] = c26;
    C[2][0] = c13; C[2][1] = c23; C[2][2] = c33; C[2][3] = c34; C[2][4] = c35; C[2][5] = c36;
    C[3][0] = c14; C[3][1] = c24; C[3][2] = c34; C[3][3] = c44; C[3][4] = c45; C[3][5] = c46;
    C[4][0] = c15; C[4][1] = c25; C[4][2] = c35; C[4][3] = c45; C[4][4] = c55; C[4][5] = c56;
    C[5][0] = c16; C[5][1] = c26; C[5][2] = c36; C[5][3] = c46; C[5][4] = c56; C[5][5] = c66;
  }
  double rhs[6] = {Txx, Tyy, Tzz, Tyz, Txz, Txy};
  double sol[6] = {0, 0, 0, 0, 0, 0};
  solve6x6(C, rhs, sol);
  Exx = static_cast<float>(sol[0]);
  Eyy = static_cast<float>(sol[1]);
  Ezz = static_cast<float>(sol[2]);
  Eyz = static_cast<float>(sol[3]);
  Exz = static_cast<float>(sol[4]);
  Exy = static_cast<float>(sol[5]);
}

__device__ __forceinline__ void snapshot_frame_body(
    const float* __restrict__ w_end,
    cgfd3d::MediumView mv,
    float* __restrict__ out_buf,
    int frame_idx, int frame_elems, int lni, int lnj, int lnk,
    int i1, int j1, int k1, int di, int dj, int dk,
    size_t siz_iy, size_t siz_iz, size_t siz_icmp,
    int out_vel, int out_stress, int out_strain, int ncomp) {
  const cgfd3d::WaveConst cur(w_end, siz_icmp);
  const cgfd3d::ScaledMediumView smv(mv);
  const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= frame_elems) return;
  const int plane = lni * lnj;
  const int n3 = idx / plane;
  const int rem = idx - n3 * plane;
  const int n2 = rem / lni;
  const int n1 = rem - n2 * lni;
  const int i = i1 + n1 * di;
  const int j = j1 + n2 * dj;
  const int k = k1 + n3 * dk;
  const size_t iptr = static_cast<size_t>(i)
                    + static_cast<size_t>(j) * siz_iy
                    + static_cast<size_t>(k) * siz_iz;
  const size_t fe = static_cast<size_t>(frame_elems);
  const size_t base = static_cast<size_t>(frame_idx)
                    * static_cast<size_t>(ncomp) * fe
                    + static_cast<size_t>(idx);
  auto Vx = cur.Vx;
  auto Vy = cur.Vy;
  auto Vz = cur.Vz;
  auto Txx = cur.Txx;
  auto Tyy = cur.Tyy;
  auto Tzz = cur.Tzz;
  auto Txy = cur.Txy;
  auto Txz = cur.Txz;
  auto Tyz = cur.Tyz;
  int c = 0;
  if (out_vel) {
    out_buf[base + static_cast<size_t>(c++) * fe] = Vx[iptr];
    out_buf[base + static_cast<size_t>(c++) * fe] = Vy[iptr];
    out_buf[base + static_cast<size_t>(c++) * fe] = Vz[iptr];
  }
  if (out_stress) {
    if (mv.kind == 1) {
      out_buf[base + static_cast<size_t>(c++) * fe] = Txx[iptr];
    } else {
      out_buf[base + static_cast<size_t>(c++) * fe] = Txx[iptr];
      out_buf[base + static_cast<size_t>(c++) * fe] = Tyy[iptr];
      out_buf[base + static_cast<size_t>(c++) * fe] = Tzz[iptr];
      out_buf[base + static_cast<size_t>(c++) * fe] = Txy[iptr];
      out_buf[base + static_cast<size_t>(c++) * fe] = Txz[iptr];
      out_buf[base + static_cast<size_t>(c++) * fe] = Tyz[iptr];
    }
  }
  if (out_strain && mv.kind != 1) {
    float Exx, Eyy, Ezz, Exy, Exz, Eyz;
    stress_to_strain(smv, iptr, Txx[iptr], Tyy[iptr], Tzz[iptr],
                     Txy[iptr], Txz[iptr], Tyz[iptr],
                     Exx, Eyy, Ezz, Exy, Exz, Eyz);
    out_buf[base + static_cast<size_t>(c++) * fe] = Exx;
    out_buf[base + static_cast<size_t>(c++) * fe] = Eyy;
    out_buf[base + static_cast<size_t>(c++) * fe] = Ezz;
    out_buf[base + static_cast<size_t>(c++) * fe] = Exy;
    out_buf[base + static_cast<size_t>(c++) * fe] = Exz;
    out_buf[base + static_cast<size_t>(c++) * fe] = Eyz;
  }
}

__global__ void __launch_bounds__(256) snapshot_frame_kernel(
    const float* __restrict__ w_end,
    cgfd3d::MediumView mv,
    float* __restrict__ out_buf,
    int frame_idx, int frame_elems, int lni, int lnj, int lnk,
    int i1, int j1, int k1, int di, int dj, int dk,
    size_t siz_iy, size_t siz_iz, size_t siz_icmp,
    int out_vel, int out_stress, int out_strain, int ncomp) {
  
    snapshot_frame_body(
        w_end, mv, out_buf, frame_idx, frame_elems, lni, lnj, lnk,
        i1, j1, k1, di, dj, dk, siz_iy, siz_iz, siz_icmp,
        out_vel, out_stress, out_strain, ncomp);
  
}

__device__ __forceinline__ void pg_update_body(
    const float* __restrict__ w_end,
    const float* __restrict__ w_pre,
    size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk2, int ni, int nj,
    float* __restrict__ PG, float* __restrict__ Dis_accu, float dt) {
  const int ix = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int iy = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
  if (ix >= ni || iy >= nj) return;
  const size_t iptr = static_cast<size_t>(ix + ni1)
                    + static_cast<size_t>(iy + nj1) * siz_iy
                    + static_cast<size_t>(nk2) * siz_iz;
  const size_t iptr1 = static_cast<size_t>(ix + ni1)
                     + static_cast<size_t>(iy + nj1) * siz_iy;
  auto Vx1 = wave_cview(w_end, kCmpVx, siz_icmp);
  auto Vy1 = wave_cview(w_end, kCmpVy, siz_icmp);
  auto Vz1 = wave_cview(w_end, kCmpVz, siz_icmp);
  auto Vx0 = wave_cview(w_pre, kCmpVx, siz_icmp);
  auto Vy0 = wave_cview(w_pre, kCmpVy, siz_icmp);
  auto Vz0 = wave_cview(w_pre, kCmpVz, siz_icmp);
  float* PGV = PG + 0 * siz_iz;
  float* PGVh = PG + 1 * siz_iz;
  float* PGVx = PG + 2 * siz_iz;
  float* PGVy = PG + 3 * siz_iz;
  float* PGVz = PG + 4 * siz_iz;
  float* PGA = PG + 5 * siz_iz;
  float* PGAh = PG + 6 * siz_iz;
  float* PGAx = PG + 7 * siz_iz;
  float* PGAy = PG + 8 * siz_iz;
  float* PGAz = PG + 9 * siz_iz;
  float* PGD = PG + 10 * siz_iz;
  float* PGDh = PG + 11 * siz_iz;
  float* PGDx = PG + 12 * siz_iz;
  float* PGDy = PG + 13 * siz_iz;
  float* PGDz = PG + 14 * siz_iz;
  float* D_x = Dis_accu + 0 * siz_iz;
  float* D_y = Dis_accu + 1 * siz_iz;
  float* D_z = Dis_accu + 2 * siz_iz;

  const float vx1 = Vx1[iptr], vy1 = Vy1[iptr], vz1 = Vz1[iptr];
  const float vx0 = Vx0[iptr], vy0 = Vy0[iptr], vz0 = Vz0[iptr];
  const float Ax = fabsf((vx1 - vx0) / dt);
  const float Ay = fabsf((vy1 - vy0) / dt);
  const float Az = fabsf((vz1 - vz0) / dt);
  D_x[iptr1] += 0.5f * (vx1 + vx0) * dt;
  D_y[iptr1] += 0.5f * (vy1 + vy0) * dt;
  D_z[iptr1] += 0.5f * (vz1 + vz0) * dt;
  const float V = sqrtf(vx1 * vx1 + vy1 * vy1 + vz1 * vz1);
  const float Vh = sqrtf(vx1 * vx1 + vy1 * vy1);
  const float A = sqrtf(Ax * Ax + Ay * Ay + Az * Az);
  const float Ah = sqrtf(Ax * Ax + Ay * Ay);
  const float D = sqrtf(D_x[iptr1] * D_x[iptr1]
                      + D_y[iptr1] * D_y[iptr1]
                      + D_z[iptr1] * D_z[iptr1]);
  const float Dh = sqrtf(D_x[iptr1] * D_x[iptr1]
                       + D_y[iptr1] * D_y[iptr1]);
  if (PGVx[iptr1] < fabsf(vx1)) PGVx[iptr1] = fabsf(vx1);
  if (PGVy[iptr1] < fabsf(vy1)) PGVy[iptr1] = fabsf(vy1);
  if (PGVz[iptr1] < fabsf(vz1)) PGVz[iptr1] = fabsf(vz1);
  if (PGAx[iptr1] < Ax) PGAx[iptr1] = Ax;
  if (PGAy[iptr1] < Ay) PGAy[iptr1] = Ay;
  if (PGAz[iptr1] < Az) PGAz[iptr1] = Az;
  if (PGDx[iptr1] < fabsf(D_x[iptr1])) PGDx[iptr1] = fabsf(D_x[iptr1]);
  if (PGDy[iptr1] < fabsf(D_y[iptr1])) PGDy[iptr1] = fabsf(D_y[iptr1]);
  if (PGDz[iptr1] < fabsf(D_z[iptr1])) PGDz[iptr1] = fabsf(D_z[iptr1]);
  if (PGV[iptr1] < V) PGV[iptr1] = V;
  if (PGVh[iptr1] < Vh) PGVh[iptr1] = Vh;
  if (PGA[iptr1] < A) PGA[iptr1] = A;
  if (PGAh[iptr1] < Ah) PGAh[iptr1] = Ah;
  if (PGD[iptr1] < D) PGD[iptr1] = D;
  if (PGDh[iptr1] < Dh) PGDh[iptr1] = Dh;
}

__global__ void __launch_bounds__(256) pg_update_kernel(
    const float* __restrict__ w_end,
    const float* __restrict__ w_pre,
    size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk2, int ni, int nj,
    float* __restrict__ PG, float* __restrict__ Dis_accu, float dt) {
  
    pg_update_body(
        w_end, w_pre, siz_icmp, siz_iy, siz_iz,
        ni1, nj1, nk2, ni, nj, PG, Dis_accu, dt);
  
}

__device__ __forceinline__ void rk_combine_all_wave_body(
    const rk_combine_t& c, size_t siz_icmp, size_t n) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x;
  if (idx >= n) return;
  const int comp = static_cast<int>(idx / siz_icmp);
  const size_t iptr = idx - static_cast<size_t>(comp) * siz_icmp;
  auto rhs_arr = wave_cview(c.rhs, comp, siz_icmp);
  const float rv = static_cast<float>(rhs_arr[iptr]);
  rk_combine_comp(c, comp, siz_icmp, iptr, rv);
}

__global__ void __launch_bounds__(256) rk_combine_all_wave_kernel(
    rk_combine_t c, size_t siz_icmp, size_t n) {
  
    rk_combine_all_wave_body(c, siz_icmp, n);
  
}

__global__ void __launch_bounds__(256) rk_combine_all_aux_kernel(
    rk_combine_aux_t c, size_t n) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x;
  if (idx >= n) return;
  const float rv = c.rhs[idx];
  rk_combine_aux_elem(c, idx, rv);
}


__global__ void __launch_bounds__(256) rk_standard_combine_kernel(
    const float* __restrict__ pre, float* __restrict__ tmp,
    float* __restrict__ end, const float* __restrict__ rhs,
    size_t n, float coef_a, float coef_b, int stage_kind) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  if (stage_kind == 0) {
    const float pv = pre[idx];
    tmp[idx] = pv + coef_a * rhs[idx];
    end[idx] = pv + coef_b * rhs[idx];
  } else if (stage_kind == 1) {
    end[idx] = end[idx] + coef_b * rhs[idx];
    tmp[idx] = pre[idx] + coef_a * rhs[idx];
  } else if (stage_kind == 2) {
    end[idx] = end[idx] + coef_b * rhs[idx];
  }
}

__global__ void __launch_bounds__(256) fault_wave_combine_kernel(
    const int* __restrict__ united, int nj, int nk, int nj1, int nk1,
    int ny, size_t siz_slice_yz, int num_of_vars,
    const float* __restrict__ pre, float* __restrict__ tmp,
    float* __restrict__ end, const float* __restrict__ rhs,
    float coef_a, float coef_b, int stage_kind) {
  const size_t ix = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t iy = static_cast<size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
  const size_t iz = static_cast<size_t>(blockIdx.z) * blockDim.z + threadIdx.z;
  if (ix >= static_cast<size_t>(2 * num_of_vars) || iy >= static_cast<size_t>(nj)
      || iz >= static_cast<size_t>(nk)) return;
  const size_t iptr_f = (iy + static_cast<size_t>(nj1))
                      + (iz + static_cast<size_t>(nk1)) * static_cast<size_t>(ny);
  if (united[iptr_f] != 0) return;
  const size_t off = iptr_f + ix * siz_slice_yz;
  if (stage_kind == 0) {
    const float pv = pre[off];
    tmp[off] = pv + coef_a * rhs[off];
    end[off] = pv + coef_b * rhs[off];
  } else if (stage_kind == 1) {
    end[off] = end[off] + coef_b * rhs[off];
    tmp[off] = pre[off] + coef_a * rhs[off];
  } else if (stage_kind == 2) {
    end[off] = end[off] + coef_b * rhs[off];
  }
}


struct FaultStationDev {
  int fault;
  int j;
  int k;
  float dj;
  float dk;
};

__global__ void __launch_bounds__(256) fault_station_sample_kernel(
    fault_t F, fault_gd_t gd, int nsta,
    const FaultStationDev* __restrict__ sta,
    float* __restrict__ out) {
  const int tid = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= nsta * 9) return;
  const int ist = tid / 9;
  const int comp = tid % 9;
  const FaultStationDev s = sta[ist];
  const fault_one_t* fo = F.fault_one + s.fault;
  const int j = s.j + gd.nj1;
  const int k = s.k + gd.nk1;
  const size_t p00 = static_cast<size_t>(j)
                   + static_cast<size_t>(k) * static_cast<size_t>(gd.ny);
  const size_t p10 = p00 + 1;
  const size_t p01 = p00 + static_cast<size_t>(gd.ny);
  const size_t p11 = p01 + 1;
  const float* comp_ptr = fo->Tn
      + static_cast<size_t>(comp) * gd.siz_slice_yz;
  const float Ly1 = 1.0f - s.dj;
  const float Ly2 = s.dj;
  const float Lz1 = 1.0f - s.dk;
  const float Lz2 = s.dk;
  out[tid] = comp_ptr[p00] * Ly1 * Lz1
           + comp_ptr[p10] * Ly2 * Lz1
           + comp_ptr[p01] * Ly1 * Lz2
           + comp_ptr[p11] * Ly2 * Lz2;
}

} // namespace

struct Simulation::Impl {
  int ncmp = NCMP;
  int nbase = NCMP;
  int visco_kind_ = 0;
  int nmaxwell_ = 0;
  float qs_freq_ = 0.0f;
  MediumView mv_;
  int nt_total = 0;
  float dt = 0.0f;
  float t0 = 0.0f;
  bool is_acoustic = false;
  int chunk_steps = 10;
  int step_cursor = 0;
  bool chunk_open = false;
  int chunk_start = 0;
  int chunk_len = 0;
  int local_ni = 0, local_nj = 0, local_nk = 0;
  int gi0 = 0, gj0 = 0, gk0 = 0;
  Grid gd_copy;
  FdScheme fd;

  std::vector<std::string> cmp_names;
  std::vector<ReceiverInfo> receivers;
  std::vector<int> owned_receiver_indices;
  std::vector<LineInfo> lines;
  std::vector<std::vector<LocalLineSample>> local_line_samples;
  std::vector<SnapshotInfo> snapshots;
  std::vector<LocalSnapBlock> local_snap_blocks;
  std::vector<SnapshotChunk> local_snap_chunks;
  SimulationChunk chunk;

  struct SnapGpu {
    int max_frames = 0;
    int ncomp = 0;
    int frames_used = 0;
    size_t frame_elems = 0;
    float* buf = nullptr;
  };
  std::vector<SnapGpu> snap_gpu;

  struct FaultStation {
    std::string name;
    int fault = 0;
    int j = 0;
    int k = 0;
    float dj = 0.0f;
    float dk = 0.0f;
  };
  bool fault_active = false;
  int fault_count = 0;
  int fault_method = 1;
  int fault_is_free = 0;
  int fault_io_skip = 1;
  FaultStationDev* fault_station_dev = nullptr;
  float* fault_station_buf = nullptr;
  std::vector<int> fault_x_index;
  std::vector<FaultStation> fault_stations;
  fault_gd_t f_gd{};
  fault_metric_t f_metric{};
  fault_md_t f_md{};
  fault_bdryfree_t f_bdry{};
  fault_wavfield_t f_wav{};
  fault_fd_op_t f_fdx{};
  fault_fd_op_t f_fdy{};
  fault_fd_op_t f_fdz{};
  fault_t f_F{};
  fault_coef_t f_FC{};
  fault_wav_t f_FW{};
  float* f_pre_d = nullptr;
  float* f_tmp_d = nullptr;
  float* f_rhs_d = nullptr;
  float* f_end_d = nullptr;
  size_t f_siz_slice_yz = 0;
  size_t f_siz_ilevel = 0;

  std::vector<uintptr_t> ptrs_;
  int medium_kind_ = 0;
  int top_free_ = 0;
  int ablexp_enable_ = 0;
  float* matVx2Vz_d = nullptr;
  float* matVy2Vz_d = nullptr;
  PmlLaunchDesc pml_base{};
  int src_total_number = 0;
  int src_max_nt = 0;
  int src_max_stage = 0;
  int src_max_ext = 0;
  int src_force_actived = 0;
  int src_moment_actived = 0;
  int source_combine_count = 0;
  bool src_windowed = false;
  int src_window_start = 0;

  float* w_pre_d = nullptr;
  float* w_tmp_d = nullptr;
  float* w_rhs_d = nullptr;
  float* w_end_d = nullptr;
  float* w_pre_aux_d = nullptr;
  float* w_tmp_aux_d = nullptr;
  float* w_rhs_aux_d = nullptr;
  float* w_end_aux_d = nullptr;
  size_t core_layer_len_ = 0;
  size_t aux_layer_len_ = 0;
  int sample_accum_stride = 0;
  size_t sample_capacity = 0;
  std::vector<int> sample_raw_index;
  int* sample_index_d = nullptr;
  size_t recv_slots = 0;
  size_t line_slots = 0;
  size_t total_slots = 0;
  float* sample_weights_d = nullptr;
  float* sample_accum_d = nullptr;
  std::vector<float> sample_accum_host;
  std::vector<size_t> line_slot_offsets;

  bool halo_active_mpi = false;
  size_t halo_xcount = 0, halo_ycount = 0, halo_zcount = 0;
  HaloMpiState halo_;
  FaultHaloState fhalo_;
  float* pg_d = nullptr;
  float* dis_d = nullptr;
  size_t pg_numel = 0;

  template <typename T>
  T* ptr(int index) const {
    if (index < 0 || static_cast<size_t>(index) >= ptrs_.size()) {
      throw std::runtime_error("invalid device buffer index");
    }
    return reinterpret_cast<T*>(ptrs_[static_cast<size_t>(index)]);
  }

  Impl(std::vector<int64_t> vi, std::vector<double> vf,
       std::vector<uint64_t> ptrs, std::vector<std::string> names) {
    ptrs_.reserve(ptrs.size());
    for (uint64_t p : ptrs) ptrs_.push_back(static_cast<uintptr_t>(p));
    size_t ip = 0, fp = 0, np = 0;
    auto next_raw = [&]() -> int64_t {
      if (ip >= vi.size()) {
        throw std::runtime_error("truncated solver setup integers");
      }
      return vi[ip++];
    };
    auto next_i = [&]() -> int { return static_cast<int>(next_raw()); };
    auto next_f = [&]() -> float {
      if (fp >= vf.size()) {
        throw std::runtime_error("truncated solver setup floats");
      }
      return static_cast<float>(vf[fp++]);
    };
    auto next_name = [&]() -> std::string {
      if (np >= names.size()) {
        throw std::runtime_error(
            "truncated solver setup names (ip=" + std::to_string(ip)
            + ", vi=" + std::to_string(vi.size()) + ", np="
            + std::to_string(np) + ")");
      }
      return names[np++];
    };

    Grid& gd = gd_copy;
    gd.ni = next_i();
    gd.nj = next_i();
    gd.nk = next_i();
    gd.nx = next_i();
    gd.ny = next_i();
    gd.nz = next_i();
    gd.ni1 = next_i();
    gd.ni2 = next_i();
    gd.nj1 = next_i();
    gd.nj2 = next_i();
    gd.nk1 = next_i();
    gd.nk2 = next_i();
    gd.fdx_nghosts = next_i();
    gd.fdy_nghosts = next_i();
    gd.fdz_nghosts = next_i();
    gd.global_ni = next_i();
    gd.global_nj = next_i();
    gd.global_nk = next_i();
    gd.gi0 = next_i();
    gd.gj0 = next_i();
    gd.gk0 = next_i();
    gd.mpi_rank = next_i();
    gd.mpi_size = next_i();
    gd.mpi_launched = next_i() != 0;
    gd.neigh_x_low = next_i();
    gd.neigh_x_high = next_i();
    gd.neigh_y_front = next_i();
    gd.neigh_y_back = next_i();
    gd.neigh_z_low = next_i();
    gd.neigh_z_high = next_i();
    gd.siz_iy = static_cast<size_t>(gd.nx);
    gd.siz_iz = static_cast<size_t>(gd.nx) * static_cast<size_t>(gd.ny);
    gd.siz_icmp = gd.siz_iz * static_cast<size_t>(gd.nz);

    const int env_local_rank = local_rank_from_env();
    if (gd.mpi_launched || gd.mpi_size > 1 || env_local_rank >= 0) {
      int dev_count = 0;
      const cudaError_t derr = cudaGetDeviceCount(&dev_count);
      if (derr != cudaSuccess || dev_count <= 0) {
        throw std::runtime_error(
            "cannot query visible CUDA devices for MPI rank " +
            std::to_string(gd.mpi_rank));
      }
      const int local_rank = (env_local_rank >= 0)
          ? env_local_rank
          : mpi_local_rank_cpp(gd.mpi_rank, gd.mpi_size);
      const int dev = local_rank % dev_count;
      const cudaError_t serr = cudaSetDevice(dev);
      if (serr != cudaSuccess) {
        throw std::runtime_error(
            "cannot select CUDA device " + std::to_string(dev) + ": " +
            cudaGetErrorString(serr));
      }
    }

    const int medium_kind_in = next_i();
    const int visco_kind_in = next_i();
    const int nmaxwell_in = next_i();
    nt_total = next_i();
    chunk_steps = next_i();
    src_total_number = next_i();
    src_max_nt = next_i();
    src_max_stage = next_i();
    src_max_ext = next_i();
    src_force_actived = next_i();
    src_moment_actived = next_i();
    source_combine_count = next_i();
    top_free_ = next_i();
    sample_capacity = static_cast<size_t>(next_i());
    sample_accum_stride = next_i();
    ablexp_enable_ = next_i();
    dt = next_f();
    t0 = next_f();
    qs_freq_ = next_f();

    if (medium_kind_in < 1 || medium_kind_in > 5) {
      throw std::runtime_error(
          "cgfd3d CUDA solver: unsupported medium kind " +
          std::to_string(medium_kind_in));
    }
    if (medium_kind_in == 5) {
      if (visco_kind_in == 1) {
        if (nmaxwell_in != 0) {
          throw std::runtime_error(
              "Graves viscoelastic medium must use nmaxwell = 0");
        }
      } else if (visco_kind_in == 2) {
        if (nmaxwell_in < 1 || nmaxwell_in > kMaxMaxwell) {
          throw std::runtime_error(
              "GMB number_of_maxwell must be in [1, 10]");
        }
      } else {
        throw std::runtime_error(
            "cgfd3d CUDA solver: unsupported viscoelastic kind " +
            std::to_string(visco_kind_in));
      }
    } else if (visco_kind_in != 0) {
      throw std::runtime_error(
          "viscoelastic configuration supplied for non-viscoelastic medium");
    }
    if (chunk_steps < 1) {
      throw std::runtime_error("chunk_steps must be >= 1");
    }
    medium_kind_ = medium_kind_in;
    visco_kind_ = (medium_kind_in == 5) ? visco_kind_in : 0;
    nmaxwell_ = (medium_kind_in == 5 && visco_kind_ == 2)
                    ? nmaxwell_in : 0;
    is_acoustic = (medium_kind_in == 1);
    nbase = is_acoustic ? 4 : NCMP;
    ncmp = solver_ncmp_for(medium_kind_, nmaxwell_);
    if (is_acoustic) {
      cmp_names = {"Vx", "Vy", "Vz", "P"};
    } else {
      cmp_names.assign(kCmpNames, kCmpNames + NCMP);
      if (visco_kind_ == 2) {
        for (int m = 0; m < nmaxwell_; ++m) {
          cmp_names.push_back("Jxx" + std::to_string(m));
          cmp_names.push_back("Jyy" + std::to_string(m));
          cmp_names.push_back("Jzz" + std::to_string(m));
          cmp_names.push_back("Jxy" + std::to_string(m));
          cmp_names.push_back("Jxz" + std::to_string(m));
          cmp_names.push_back("Jyz" + std::to_string(m));
        }
      }
    }
    local_ni = gd.ni;
    local_nj = gd.nj;
    local_nk = gd.nk;
    gi0 = gd.gi0;
    gj0 = gd.gj0;
    gk0 = gd.gk0;

    // Finite-difference metadata.
    const int num_pairs = next_i();
    const int num_stages = next_i();
    const int num_ops = next_i();
    const int kmax = next_i();
    if (num_pairs != NUM_RK_PAIRS || num_stages != NUM_RK_STAGES ||
        num_ops != NUM_FD_OP || kmax != kMaxStencil) {
      throw std::runtime_error("unexpected finite-difference table shape");
    }
    for (int ipair = 0; ipair < num_pairs; ++ipair) {
      for (int istage = 0; istage < num_stages; ++istage) {
        for (int ilay = 0; ilay < num_ops; ++ilay) {
          const int len = next_i();
          if (len < 0 || len > kmax) {
            throw std::runtime_error("invalid fdx stencil length");
          }
          fd.len[0][ipair][istage][ilay] = len;
        }
      }
    }
    for (int ipair = 0; ipair < num_pairs; ++ipair) {
      for (int istage = 0; istage < num_stages; ++istage) {
        fd.dir[0][ipair][istage] = next_i();
      }
    }
    for (int ipair = 0; ipair < num_pairs; ++ipair) {
      for (int istage = 0; istage < num_stages; ++istage) {
        for (int ilay = 0; ilay < num_ops; ++ilay) {
          const int len = next_i();
          if (len < 0 || len > kmax) {
            throw std::runtime_error("invalid fdy stencil length");
          }
          fd.len[1][ipair][istage][ilay] = len;
        }
      }
    }
    for (int ipair = 0; ipair < num_pairs; ++ipair) {
      for (int istage = 0; istage < num_stages; ++istage) {
        fd.dir[1][ipair][istage] = next_i();
      }
    }
    for (int ipair = 0; ipair < num_pairs; ++ipair) {
      for (int istage = 0; istage < num_stages; ++istage) {
        for (int ilay = 0; ilay < num_ops; ++ilay) {
          const int len = next_i();
          if (len < 0 || len > kmax) {
            throw std::runtime_error("invalid fdz stencil length");
          }
          fd.len[2][ipair][istage][ilay] = len;
        }
      }
    }
    for (int ipair = 0; ipair < num_pairs; ++ipair) {
      for (int istage = 0; istage < num_stages; ++istage) {
        fd.dir[2][ipair][istage] = next_i();
      }
    }
    for (int ipair = 0; ipair < num_pairs; ++ipair) {
      for (int istage = 0; istage < num_stages; ++istage) {
        for (int ilay = 0; ilay < num_ops; ++ilay) {
          fd.last[2][ipair][istage][ilay] = next_i();
        }
      }
    }
    // Fill last offsets for x/y from the DRP directions (only used for QC).
    for (int axis = 0; axis < 2; ++axis) {
      for (int ipair = 0; ipair < num_pairs; ++ipair) {
        for (int istage = 0; istage < num_stages; ++istage) {
          const int last = (fd.dir[axis][ipair][istage] == 0) ? 1 : 3;
          for (int ilay = 0; ilay < num_ops; ++ilay) {
            fd.last[axis][ipair][istage][ilay] = last;
          }
        }
      }
    }

    // PML face geometry and auxiliary-layer offsets.
    const size_t pml_aux_layer_len =
        static_cast<size_t>(next_raw());
    pml_base = PmlLaunchDesc{};
    size_t aux_layer_off = 0;
    for (int idim = 0; idim < 3; ++idim) {
      for (int iside = 0; iside < 2; ++iside) {
        const int is_pml = next_i();
        (void)next_i(); // num_layers
        const int pni1 = next_i();
        const int pni2 = next_i();
        const int pnj1 = next_i();
        const int pnj2 = next_i();
        const int pnk1 = next_i();
        const int pnk2 = next_i();
        const size_t layer_offset = static_cast<size_t>(next_raw());
        if (is_pml != 1) continue;
        PmlFaceDesc& f = pml_base.faces[pml_base.nfaces++];
        f.idim = idim;
        f.iside = iside;
        f.abs_ni1 = pni1;
        f.abs_ni2 = pni2;
        f.abs_nj1 = pnj1;
        f.abs_nj2 = pnj2;
        f.abs_nk1 = pnk1;
        f.abs_nk2 = pnk2;
        f.abs_ni = f.abs_ni2 - f.abs_ni1 + 1;
        f.abs_nj = f.abs_nj2 - f.abs_nj1 + 1;
        f.abs_nk = f.abs_nk2 - f.abs_nk1 + 1;
        f.grid_x = (f.abs_ni + 31) / 32;
        f.grid_y = (f.abs_nj + 3) / 4;
        f.grid_z = (f.abs_nk + 1) / 2;
        f.block_start = pml_base.total_blocks;
        pml_base.total_blocks += f.grid_x * f.grid_y * f.grid_z;
        const int face_idx = idim * 2 + iside;
        f.A = ptr<float>(kBufPmlA + face_idx * 3 + 0);
        f.B = ptr<float>(kBufPmlA + face_idx * 3 + 1);
        f.D = ptr<float>(kBufPmlA + face_idx * 3 + 2);
        f.aux_cur = nullptr;
        f.aux_rhs = nullptr;
        f.layer_offset = layer_offset;
        f.aux_siz = static_cast<size_t>(f.abs_ni)
                  * static_cast<size_t>(f.abs_nj)
                  * static_cast<size_t>(f.abs_nk);
        aux_layer_off += static_cast<size_t>(ncmp) * f.aux_siz;
      }
    }
    if (aux_layer_off != pml_aux_layer_len) {
      throw std::runtime_error("PML auxiliary layer length mismatch");
    }
    aux_layer_len_ = pml_aux_layer_len;

    // Receiver setup.
    const size_t nsta = static_cast<size_t>(next_i());
    for (size_t gi_st = 0; gi_st < nsta; ++gi_st) {
      ReceiverInfo one;
      one.name = next_name();
      one.i = next_i();
      one.j = next_i();
      one.k = next_i();
      one.x = next_f();
      one.y = next_f();
      one.z = next_f();
      one.di = next_f();
      one.dj = next_f();
      one.dk = next_f();
      one.owned = false;
      const int gphy_i = one.i - gd.fdx_nghosts;
      const int gphy_j = one.j - gd.fdy_nghosts;
      const int gphy_k = one.k - gd.fdz_nghosts;
      const bool owned = (gphy_i >= gd.gi0 && gphy_i < gd.gi0 + gd.ni &&
                          gphy_j >= gd.gj0 && gphy_j < gd.gj0 + gd.nj &&
                          gphy_k >= gd.gk0 && gphy_k < gd.gk0 + gd.nk);
      if (owned) {
        const int li = one.i - gd.gi0;
        const int lj = one.j - gd.gj0;
        const int lk = one.k - gd.gk0;
        const int base = li + lj * static_cast<int>(gd.siz_iy)
                            + lk * static_cast<int>(gd.siz_iz);
        const int sy = static_cast<int>(gd.siz_iy);
        const int sz = static_cast<int>(gd.siz_iz);
        one.owned = true;
        one.indx1d[0] = base;
        one.indx1d[1] = base + 1;
        one.indx1d[2] = base + sy;
        one.indx1d[3] = base + 1 + sy;
        one.indx1d[4] = base + sz;
        one.indx1d[5] = base + 1 + sz;
        one.indx1d[6] = base + sy + sz;
        one.indx1d[7] = base + 1 + sy + sz;
        const float* md_lambda = ptr<float>(kBufMdLambda);
        const float* md_mu = ptr<float>(kBufMdMu);
        one.lam0 = 0.0f;
        one.mu0 = 0.0f;
        if (md_lambda != nullptr && md_mu != nullptr) {
          CUDACHECK(cudaMemcpy(&one.lam0, md_lambda + one.indx1d[0],
                               sizeof(float), cudaMemcpyDeviceToHost));
          CUDACHECK(cudaMemcpy(&one.mu0, md_mu + one.indx1d[0],
                               sizeof(float), cudaMemcpyDeviceToHost));
        }
        owned_receiver_indices.push_back(static_cast<int>(gi_st));
      }
      receivers.push_back(std::move(one));
    }

    // Receiver lines setup.
    const size_t nlines = static_cast<size_t>(next_i());
    for (size_t n = 0; n < nlines; ++n) {
      const std::string line_name = next_name();
      const int start_i = next_i();
      const int start_j = next_i();
      const int start_k = next_i();
      const int inc_i = next_i();
      const int inc_j = next_i();
      const int inc_k = next_i();
      const int count = next_i();
      const int ncoords = next_i();
      std::vector<int> coord_slots(static_cast<size_t>(ncoords));
      std::vector<float> coord_x(static_cast<size_t>(ncoords));
      std::vector<float> coord_y(static_cast<size_t>(ncoords));
      std::vector<float> coord_z(static_cast<size_t>(ncoords));
      for (int ic = 0; ic < ncoords; ++ic) {
        coord_slots[static_cast<size_t>(ic)] = next_i();
        coord_x[static_cast<size_t>(ic)] = next_f();
        coord_y[static_cast<size_t>(ic)] = next_f();
        coord_z[static_cast<size_t>(ic)] = next_f();
      }
      std::vector<int> seqs, gi_list, gj_list, gk_list;
      for (int ipt = 0; ipt < count; ++ipt) {
        const int gi = start_i + ipt * inc_i;
        const int gj = start_j + ipt * inc_j;
        const int gk = start_k + ipt * inc_k;
        if (gi < 0 || gi >= gd.global_ni ||
            gj < 0 || gj >= gd.global_nj ||
            gk < 0 || gk >= gd.global_nk) {
          continue;
        }
        seqs.push_back(ipt);
        gi_list.push_back(gi);
        gj_list.push_back(gj);
        gk_list.push_back(gk);
      }
      const int nr = static_cast<int>(seqs.size());
      if (nr == 0) continue;
      LineInfo line;
      line.name = line_name;
      line.seq = static_cast<int>(n);
      line.nr = nr;
      line.recv_seq = seqs;
      line.recv_x.assign(nr, 0.0f);
      line.recv_y.assign(nr, 0.0f);
      line.recv_z.assign(nr, 0.0f);
      std::vector<char> has_coord(static_cast<size_t>(count), 0);
      std::vector<float> cx(static_cast<size_t>(count), 0.0f);
      std::vector<float> cy(static_cast<size_t>(count), 0.0f);
      std::vector<float> cz(static_cast<size_t>(count), 0.0f);
      for (int ic = 0; ic < ncoords; ++ic) {
        const int slot = coord_slots[static_cast<size_t>(ic)];
        if (slot >= 0 && slot < count) {
          has_coord[static_cast<size_t>(slot)] = 1;
          cx[static_cast<size_t>(slot)] = coord_x[static_cast<size_t>(ic)];
          cy[static_cast<size_t>(slot)] = coord_y[static_cast<size_t>(ic)];
          cz[static_cast<size_t>(slot)] = coord_z[static_cast<size_t>(ic)];
        }
      }
      std::vector<LocalLineSample> local;
      for (int s = 0; s < nr; ++s) {
        const int gi = gi_list[s];
        const int gj = gj_list[s];
        const int gk = gk_list[s];
        if (gi >= gd.gi0 && gi < gd.gi0 + gd.ni &&
            gj >= gd.gj0 && gj < gd.gj0 + gd.nj &&
            gk >= gd.gk0 && gk < gd.gk0 + gd.nk) {
          const int i = gi - gd.gi0 + gd.fdx_nghosts;
          const int j = gj - gd.gj0 + gd.fdy_nghosts;
          const int k = gk - gd.gk0 + gd.fdz_nghosts;
          const int iptr = i + j * static_cast<int>(gd.siz_iy)
                             + k * static_cast<int>(gd.siz_iz);
          const int slot = seqs[static_cast<size_t>(s)];
          if (slot >= 0 && slot < count && has_coord[slot]) {
            line.recv_x[s] = cx[slot];
            line.recv_y[s] = cy[slot];
            line.recv_z[s] = cz[slot];
          }
          local.push_back(LocalLineSample{s, iptr});
        }
      }
      lines.push_back(std::move(line));
      local_line_samples.push_back(std::move(local));
    }

    // Compact sample index list (station corners and line points).
    sample_raw_index.clear();
    for (size_t ir = 0; ir < owned_receiver_indices.size(); ++ir) {
      const ReceiverInfo& r =
          receivers[static_cast<size_t>(owned_receiver_indices[ir])];
      for (int icmp = 0; icmp < ncmp; ++icmp) {
        const size_t base = static_cast<size_t>(icmp) * gd.siz_icmp;
        for (int q = 0; q < 8; ++q) {
          sample_raw_index.push_back(
              static_cast<int>(base + static_cast<size_t>(r.indx1d[q])));
        }
      }
    }
    for (size_t ln = 0; ln < local_line_samples.size(); ++ln) {
      for (const auto& sample : local_line_samples[ln]) {
        for (int icmp = 0; icmp < ncmp; ++icmp) {
          sample_raw_index.push_back(static_cast<int>(
              static_cast<size_t>(icmp) * gd.siz_icmp
              + static_cast<size_t>(sample.iptr)));
        }
      }
    }
    if (sample_raw_index.size() > sample_capacity) {
      throw std::runtime_error(
          "device sample buffer capacity is smaller than the sample count");
    }
    sample_index_d = ptr<int>(kBufSampleIndex);
    if (!sample_raw_index.empty()) {
      if (sample_index_d == nullptr) {
        throw std::runtime_error("device sample buffer is missing");
      }
      CUDACHECK(cudaMemcpy(sample_index_d, sample_raw_index.data(),
                           sample_raw_index.size() * sizeof(int),
                           cudaMemcpyHostToDevice));
    }
    recv_slots = owned_receiver_indices.size() * static_cast<size_t>(ncmp);
    line_slots = 0;
    line_slot_offsets.resize(lines.size() + 1, 0);
    for (size_t ln = 0; ln < lines.size(); ++ln) {
      line_slot_offsets[ln] = line_slots;
      line_slots += local_line_samples[ln].size()
                    * static_cast<size_t>(ncmp);
    }
    line_slot_offsets[lines.size()] = line_slots;
    total_slots = recv_slots + line_slots;
    if (recv_slots > 0) {
      std::vector<float> weights(recv_slots * 6);
      for (size_t ir = 0; ir < owned_receiver_indices.size(); ++ir) {
        const ReceiverInfo& r =
            receivers[static_cast<size_t>(owned_receiver_indices[ir])];
        const float Lx2 = r.di, Lx1 = 1.0f - Lx2;
        const float Ly2 = r.dj, Ly1 = 1.0f - Ly2;
        const float Lz2 = r.dk, Lz1 = 1.0f - Lz2;
        for (int icmp = 0; icmp < ncmp; ++icmp) {
          const size_t slot = ir * static_cast<size_t>(ncmp)
                            + static_cast<size_t>(icmp);
          float* w = weights.data() + slot * 6;
          w[0] = Lx1; w[1] = Lx2;
          w[2] = Ly1; w[3] = Ly2;
          w[4] = Lz1; w[5] = Lz2;
        }
      }
      sample_weights_d = ptr<float>(kBufSampleWeights);
      if (sample_weights_d == nullptr) {
        throw std::runtime_error("missing sample weights buffer");
      }
      CUDACHECK(cudaMemcpy(sample_weights_d, weights.data(),
                           weights.size() * sizeof(float),
                           cudaMemcpyHostToDevice));
    }
    if (total_slots > 0) {
      sample_accum_d = ptr<float>(kBufSampleAccum);
      if (sample_accum_d == nullptr ||
          sample_accum_stride < static_cast<int>(total_slots)) {
        throw std::runtime_error(
            "sample accumulation buffer is missing or too small");
      }
    }

    // Snapshot setup.
    const size_t nsnap = static_cast<size_t>(next_i());
    std::vector<size_t> snap_numels;
    std::vector<int> snap_original_index;
    for (size_t n = 0; n < nsnap; ++n) {
      const std::string snap_name = next_name();
      const int start_i = next_i();
      const int start_j = next_i();
      const int start_k = next_i();
      const int count_i = next_i();
      const int count_j = next_i();
      const int count_k = next_i();
      const int inc_i = next_i();
      const int inc_j = next_i();
      const int inc_k = next_i();
      const int time_start = next_i();
      const int time_incre = next_i();
      const int save_velocity = next_i();
      const int save_stress = next_i();
      const int save_strain = next_i();
      const int64_t numel = next_raw();
      snap_numels.push_back(static_cast<size_t>(numel));
      int gk1 = -1, ngk = 0, k_in_nc = 0;
      for (int n3 = 0; n3 < count_k; ++n3) {
        const int gk = start_k + n3 * inc_k;
        if (gk >= 0 && gk < gd.global_nk) {
          if (gk1 == -1) {
            gk1 = gk;
            k_in_nc = n3;
          }
          ngk++;
        }
        if (gk > gd.global_nk - 1) break;
      }
      int gj1 = -1, ngj = 0, j_in_nc = 0;
      for (int n2 = 0; n2 < count_j; ++n2) {
        const int gj = start_j + n2 * inc_j;
        if (gj >= 0 && gj < gd.global_nj) {
          if (gj1 == -1) {
            gj1 = gj;
            j_in_nc = n2;
          }
          ngj++;
        }
        if (gj > gd.global_nj - 1) break;
      }
      int gi1 = -1, ngi = 0, i_in_nc = 0;
      for (int n1 = 0; n1 < count_i; ++n1) {
        const int gi = start_i + n1 * inc_i;
        if (gi >= 0 && gi < gd.global_ni) {
          if (gi1 == -1) {
            gi1 = gi;
            i_in_nc = n1;
          }
          ngi++;
        }
        if (gi > gd.global_ni - 1) break;
      }
      if (ngi > 0 && ngj > 0 && ngk > 0) {
        SnapshotInfo snap;
        snap.name = snap_name;
        snap.i1 = gi1 + gd.fdx_nghosts;
        snap.j1 = gj1 + gd.fdy_nghosts;
        snap.k1 = gk1 + gd.fdz_nghosts;
        snap.ni = ngi;
        snap.nj = ngj;
        snap.nk = ngk;
        snap.di = inc_i;
        snap.dj = inc_j;
        snap.dk = inc_k;
        snap.it1 = time_start;
        snap.dit = time_incre;
        snap.out_vel = save_velocity;
        snap.out_stress = save_stress;
        snap.out_strain = save_strain;
        snap.is_acoustic = is_acoustic ? 1 : 0;
        snap.i1_to_glob = i_in_nc;
        snap.j1_to_glob = j_in_nc;
        snap.k1_to_glob = k_in_nc;
        LocalSnapBlock lb = compute_local_snap_block(snap, gd);
        snapshots.push_back(std::move(snap));
        local_snap_blocks.push_back(lb);
        snap_original_index.push_back(static_cast<int>(n));
      }
    }
    // Dynamic-fault metadata appended after snapshot metadata.
    fault_count = next_i();
    fault_active = (fault_count > 0);
    if (fault_active) {
      if (fault_count > 5) {
        throw std::runtime_error("fault_count exceeds supported maximum 5");
      }
      fault_method = next_i();
      fault_is_free = next_i();
      fault_io_skip = next_i();
      if (fault_io_skip < 1) {
        throw std::runtime_error("fault io_skip must be >= 1");
      }
      fault_x_index.resize(static_cast<size_t>(fault_count));
      for (int fid = 0; fid < fault_count; ++fid) {
        fault_x_index[static_cast<size_t>(fid)] = next_i();
      }
      const size_t nfsta = static_cast<size_t>(next_i());
      fault_stations.resize(nfsta);
      for (size_t i = 0; i < nfsta; ++i) {
        FaultStation st;
        st.name = next_name();
        st.fault = next_i();
        st.j = next_i();
        st.k = next_i();
        st.dj = next_f();
        st.dk = next_f();
        fault_stations[i] = std::move(st);
      }
    }
    if (ip != vi.size() || fp != vf.size() || np != names.size()) {
      throw std::runtime_error("solver setup metadata size mismatch");
    }
    local_snap_chunks.resize(snapshots.size());
    snap_gpu.resize(snapshots.size());
    for (size_t sn = 0; sn < snapshots.size(); ++sn) {
      const SnapshotInfo& snap = snapshots[sn];
      const LocalSnapBlock& lb = local_snap_blocks[sn];
      SnapGpu& sg = snap_gpu[sn];
      int ncomp = 0;
      if (snap.out_vel == 1) ncomp += 3;
      if (snap.out_stress == 1) ncomp += is_acoustic ? 1 : 6;
      if (snap.out_strain == 1 && !is_acoustic) ncomp += 6;
      sg.ncomp = ncomp;
      sg.max_frames = compute_snap_max_frames(snap, nt_total, chunk_steps);
      sg.frame_elems = 0;
      sg.buf = nullptr;
      if (lb.active && lb.lni > 0 && lb.lnj > 0 && lb.lnk > 0 &&
          ncomp > 0 && sg.max_frames > 0) {
        sg.frame_elems = static_cast<size_t>(lb.lni)
                       * static_cast<size_t>(lb.lnj)
                       * static_cast<size_t>(lb.lnk);
        const size_t elems = sg.frame_elems * static_cast<size_t>(sg.ncomp)
                           * static_cast<size_t>(sg.max_frames);
        const int orig = snap_original_index[sn];
        float* frame_buf = ptr<float>(kBufSnapshotBase + orig);
        if (orig < static_cast<int>(snap_numels.size()) &&
            frame_buf != nullptr && snap_numels[orig] >= elems) {
          sg.buf = frame_buf;
        } else {
          throw std::runtime_error(
              "snapshot staging buffer is missing or too small");
        }
      }
    }

    // Raw parameter views into PyTorch-owned tensors.
    matVx2Vz_d = ptr<float>(kBufBoundaryMatVx2Vz);
    matVy2Vz_d = ptr<float>(kBufBoundaryMatVy2Vz);
    size_t extra_count = 0;
    if (medium_kind_ == 4) {
      extra_count = 14;
    } else if (medium_kind_ == 5 && visco_kind_ == 2) {
      extra_count = 3 + 2 * static_cast<size_t>(nmaxwell_);
    } else if (medium_kind_ == 5 && visco_kind_ == 1) {
      extra_count = 1;
    }
    const size_t fault_ptr_count = fault_active ? 79u : 0u;
    const size_t expected_ptrs = static_cast<size_t>(kBufSnapshotBase)
                               + nsnap + extra_count + fault_ptr_count;
    if (ptrs_.size() != expected_ptrs) {
      throw std::runtime_error(
          "device buffer address table size mismatch: got " +
          std::to_string(ptrs_.size()) + ", expected " +
          std::to_string(expected_ptrs));
    }
    if (fault_active && !fault_stations.empty()) {
      std::vector<FaultStationDev> hst(fault_stations.size());
      for (size_t i = 0; i < fault_stations.size(); ++i) {
        hst[i].fault = fault_stations[i].fault;
        hst[i].j = fault_stations[i].j;
        hst[i].k = fault_stations[i].k;
        hst[i].dj = fault_stations[i].dj;
        hst[i].dk = fault_stations[i].dk;
      }
      CUDACHECK(cudaMalloc(
          reinterpret_cast<void**>(&fault_station_dev),
          hst.size() * sizeof(FaultStationDev)));
      CUDACHECK(cudaMemcpy(
          fault_station_dev, hst.data(),
          hst.size() * sizeof(FaultStationDev), cudaMemcpyHostToDevice));
      CUDACHECK(cudaMalloc(
          reinterpret_cast<void**>(&fault_station_buf),
          hst.size() * 9 * sizeof(float)));
    }
    mv_ = MediumView{};
    mv_.kind = medium_kind_;
    mv_.visco_kind = visco_kind_;
    mv_.ncmp = ncmp;
    mv_.nbase = nbase;
    mv_.nmaxwell = nmaxwell_;
    mv_.jac = ptr<float>(kBufMetricJac);
    mv_.slw = ptr<float>(kBufMdRho);
    mv_.kappa = ptr<float>(kBufMdKappa);
    mv_.lambda = ptr<float>(kBufMdLambda);
    mv_.mu = ptr<float>(kBufMdMu);
    mv_.c11 = ptr<float>(kBufMdC11);
    mv_.c13 = ptr<float>(kBufMdC13);
    mv_.c15 = ptr<float>(kBufMdC15);
    mv_.c33 = ptr<float>(kBufMdC33);
    mv_.c35 = ptr<float>(kBufMdC35);
    mv_.c55 = ptr<float>(kBufMdC55);
    mv_.c66 = ptr<float>(kBufMdC66);
    size_t ep = static_cast<size_t>(kBufSnapshotBase) + nsnap;
    auto next_extra = [&]() -> float* {
      if (ep >= ptrs_.size()) {
        throw std::runtime_error("truncated extra medium pointer table");
      }
      return reinterpret_cast<float*>(ptrs_[ep++]);
    };
    if (medium_kind_ == 4) {
      mv_.c12 = next_extra();
      mv_.c14 = next_extra();
      mv_.c16 = next_extra();
      mv_.c22 = next_extra();
      mv_.c23 = next_extra();
      mv_.c24 = next_extra();
      mv_.c25 = next_extra();
      mv_.c26 = next_extra();
      mv_.c34 = next_extra();
      mv_.c36 = next_extra();
      mv_.c44 = next_extra();
      mv_.c45 = next_extra();
      mv_.c46 = next_extra();
      mv_.c56 = next_extra();
    } else if (medium_kind_ == 5 && visco_kind_ == 2) {
      mv_.Qp = next_extra();
      mv_.Qs = next_extra();
      mv_.wl = next_extra();
      for (int m = 0; m < nmaxwell_; ++m) {
        mv_.Ylam[m] = next_extra();
        mv_.Ymu[m] = next_extra();
      }
    } else if (medium_kind_ == 5 && visco_kind_ == 1) {
      mv_.Qs = next_extra();
    }
    if (fault_active) {
      if (ep + fault_ptr_count != ptrs_.size()) {
        throw std::runtime_error("fault pointer table size mismatch");
      }
      std::vector<uintptr_t> fpv;
      fpv.reserve(fault_ptr_count);
      for (size_t i = 0; i < fault_ptr_count; ++i) fpv.push_back(ptrs_[ep + i]);
      auto fptr = [&](size_t idx) -> float* {
        return reinterpret_cast<float*>(fpv[idx]);
      };
      auto fiptr = [&](size_t idx) -> int* {
        return reinterpret_cast<int*>(fpv[idx]);
      };
      auto foff = [&](size_t idx, size_t per_fault, int fid) -> float* {
        return fptr(idx) + static_cast<size_t>(fid) * per_fault;
      };
      const int ny_f = gd.ny;
      const int nz_f = gd.nz;
      const int nj_f = gd.nj;
      const int nk_f = gd.nk;
      const size_t plane = static_cast<size_t>(nz_f)
                         * static_cast<size_t>(ny_f);
      const size_t mat_per = plane * 9;
      const size_t vec_per = plane * 3;
      const size_t side_per = plane * 2;
      const size_t face_per = static_cast<size_t>(ny_f) * 9;
      const size_t out_per = plane * 11;
      f_siz_slice_yz = plane;
      f_siz_ilevel = side_per * 9;
      f_gd.ni = gd.ni; f_gd.nj = nj_f; f_gd.nk = nk_f;
      f_gd.gk0 = gd.gk0; f_gd.global_nk = gd.global_nk;
      f_gd.nx = gd.nx; f_gd.ny = ny_f; f_gd.nz = nz_f;
      f_gd.ni1 = gd.ni1; f_gd.ni2 = gd.ni2;
      f_gd.nj1 = gd.nj1; f_gd.nj2 = gd.nj2;
      f_gd.nk1 = gd.nk1; f_gd.nk2 = gd.nk2;
      f_gd.siz_iy = gd.siz_iy; f_gd.siz_iz = gd.siz_iz;
      f_gd.siz_slice_yz = plane;

      f_metric.jac = const_cast<float*>(ptr<float>(kBufMetricJac));
      f_metric.xi_x = const_cast<float*>(ptr<float>(kBufMetricXiX));
      f_metric.xi_y = const_cast<float*>(ptr<float>(kBufMetricXiY));
      f_metric.xi_z = const_cast<float*>(ptr<float>(kBufMetricXiZ));
      f_metric.eta_x = const_cast<float*>(ptr<float>(kBufMetricEtaX));
      f_metric.eta_y = const_cast<float*>(ptr<float>(kBufMetricEtaY));
      f_metric.eta_z = const_cast<float*>(ptr<float>(kBufMetricEtaZ));
      f_metric.zeta_x = const_cast<float*>(ptr<float>(kBufMetricZetaX));
      f_metric.zeta_y = const_cast<float*>(ptr<float>(kBufMetricZetaY));
      f_metric.zeta_z = const_cast<float*>(ptr<float>(kBufMetricZetaZ));
      f_md.lambda = ptr<float>(kBufMdLambda);
      f_md.mu = ptr<float>(kBufMdMu);
      f_md.rho = ptr<float>(kBufMdRho);
      f_bdry.matVx2Vz2 = matVx2Vz_d;
      f_bdry.matVy2Vz2 = matVy2Vz_d;
      const size_t siz_icmp_f = gd.siz_icmp;
      f_wav.Vx_pos = 0 * siz_icmp_f;
      f_wav.Vy_pos = 1 * siz_icmp_f;
      f_wav.Vz_pos = 2 * siz_icmp_f;
      f_wav.Txx_pos = 3 * siz_icmp_f;
      f_wav.Tyy_pos = 4 * siz_icmp_f;
      f_wav.Tzz_pos = 5 * siz_icmp_f;
      f_wav.Txy_pos = 6 * siz_icmp_f;
      f_wav.Txz_pos = 7 * siz_icmp_f;
      f_wav.Tyz_pos = 8 * siz_icmp_f;

      f_F.number_fault = fault_count;
      f_F.fault_index = fiptr(0);
      f_F.ncmp = 11;
      f_F.cmp_pos = nullptr;
      f_F.cmp_name = nullptr;
      f_FC.number_fault = fault_count;
      f_FC.fault_index = fiptr(0);
      f_FW.ny = ny_f; f_FW.nz = nz_f; f_FW.ncmp = 9; f_FW.nlevel = 4;
      f_FW.siz_slice_yz = plane;
      f_FW.siz_slice_yz_2 = 2 * plane;
      f_FW.siz_ilevel = f_siz_ilevel;
      f_FW.number_fault = fault_count;
      f_FW.fault_index = fiptr(0);
      f_FW.v5d = fptr(1);
      f_FW.T1x = fptr(2); f_FW.T1y = fptr(3); f_FW.T1z = fptr(4);
      f_FW.hT1x = fptr(5); f_FW.hT1y = fptr(6); f_FW.hT1z = fptr(7);
      f_FW.mT1x = fptr(8); f_FW.mT1y = fptr(9); f_FW.mT1z = fptr(10);
      f_FW.Vx_pos = 0 * side_per; f_FW.Vy_pos = 1 * side_per;
      f_FW.Vz_pos = 2 * side_per;
      f_FW.T2x_pos = 3 * side_per; f_FW.T2y_pos = 4 * side_per;
      f_FW.T2z_pos = 5 * side_per;
      f_FW.T3x_pos = 6 * side_per; f_FW.T3y_pos = 7 * side_per;
      f_FW.T3z_pos = 8 * side_per;
      f_pre_d = f_FW.v5d + 0 * static_cast<size_t>(fault_count) * f_siz_ilevel;
      f_tmp_d = f_FW.v5d + 1 * static_cast<size_t>(fault_count) * f_siz_ilevel;
      f_rhs_d = f_FW.v5d + 2 * static_cast<size_t>(fault_count) * f_siz_ilevel;
      f_end_d = f_FW.v5d + 3 * static_cast<size_t>(fault_count) * f_siz_ilevel;

      const size_t mat_ptrs[28] = {
        37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48,
        49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60,
        61, 62, 63, 64,
      };
      const size_t face_ptrs[14] = {
        65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78,
      };
      for (int fid = 0; fid < fault_count; ++fid) {
        fault_one_t& fo = f_F.fault_one[fid];
        fo.T0x = foff(20, plane, fid);
        fo.T0y = foff(21, plane, fid);
        fo.T0z = foff(22, plane, fid);
        fo.mu_s = foff(23, plane, fid);
        fo.mu_d = foff(24, plane, fid);
        fo.Dc = foff(25, plane, fid);
        fo.C0 = foff(26, plane, fid);
        fo.output = foff(27, out_per, fid);
        fo.Tn = fo.output + 0 * plane;
        fo.Ts1 = fo.output + 1 * plane;
        fo.Ts2 = fo.output + 2 * plane;
        fo.Vs = fo.output + 3 * plane;
        fo.Vs1 = fo.output + 4 * plane;
        fo.Vs2 = fo.output + 5 * plane;
        fo.Slip = fo.output + 6 * plane;
        fo.Slip1 = fo.output + 7 * plane;
        fo.Slip2 = fo.output + 8 * plane;
        fo.Peak_vs = fo.output + 9 * plane;
        fo.Init_t0 = fo.output + 10 * plane;
        fo.tTn = foff(28, plane, fid);
        fo.tTs1 = foff(29, plane, fid);
        fo.tTs2 = foff(30, plane, fid);
        const size_t mask_stride = plane;
        fo.united = fiptr(31) + static_cast<size_t>(fid) * mask_stride;
        fo.faultgrid = fiptr(32) + static_cast<size_t>(fid) * mask_stride;
        fo.rup_index_y = fiptr(33) + static_cast<size_t>(fid) * mask_stride;
        fo.rup_index_z = fiptr(34) + static_cast<size_t>(fid) * mask_stride;
        fo.flag_rup = fiptr(35) + static_cast<size_t>(fid) * mask_stride;
        fo.init_t0_flag = fiptr(36) + static_cast<size_t>(fid) * mask_stride;

        fault_coef_one_t& fc = f_FC.fault_coef_one[fid];
        fc.D21_1 = foff(mat_ptrs[0], mat_per, fid);
        fc.D22_1 = foff(mat_ptrs[1], mat_per, fid);
        fc.D23_1 = foff(mat_ptrs[2], mat_per, fid);
        fc.D31_1 = foff(mat_ptrs[3], mat_per, fid);
        fc.D32_1 = foff(mat_ptrs[4], mat_per, fid);
        fc.D33_1 = foff(mat_ptrs[5], mat_per, fid);
        fc.D21_2 = foff(mat_ptrs[6], mat_per, fid);
        fc.D22_2 = foff(mat_ptrs[7], mat_per, fid);
        fc.D23_2 = foff(mat_ptrs[8], mat_per, fid);
        fc.D31_2 = foff(mat_ptrs[9], mat_per, fid);
        fc.D32_2 = foff(mat_ptrs[10], mat_per, fid);
        fc.D33_2 = foff(mat_ptrs[11], mat_per, fid);
        fc.matPlus2Min1 = foff(mat_ptrs[12], mat_per, fid);
        fc.matPlus2Min2 = foff(mat_ptrs[13], mat_per, fid);
        fc.matPlus2Min3 = foff(mat_ptrs[14], mat_per, fid);
        fc.matPlus2Min4 = foff(mat_ptrs[15], mat_per, fid);
        fc.matPlus2Min5 = foff(mat_ptrs[16], mat_per, fid);
        fc.matMin2Plus1 = foff(mat_ptrs[17], mat_per, fid);
        fc.matMin2Plus2 = foff(mat_ptrs[18], mat_per, fid);
        fc.matMin2Plus3 = foff(mat_ptrs[19], mat_per, fid);
        fc.matMin2Plus4 = foff(mat_ptrs[20], mat_per, fid);
        fc.matMin2Plus5 = foff(mat_ptrs[21], mat_per, fid);
        fc.matT1toVx_Min = foff(mat_ptrs[22], mat_per, fid);
        fc.matVytoVx_Min = foff(mat_ptrs[23], mat_per, fid);
        fc.matVztoVx_Min = foff(mat_ptrs[24], mat_per, fid);
        fc.matT1toVx_Plus = foff(mat_ptrs[25], mat_per, fid);
        fc.matVytoVx_Plus = foff(mat_ptrs[26], mat_per, fid);
        fc.matVztoVx_Plus = foff(mat_ptrs[27], mat_per, fid);
        fc.matVx2Vz1 = foff(face_ptrs[0], face_per, fid);
        fc.matVy2Vz1 = foff(face_ptrs[1], face_per, fid);
        fc.matVx2Vz2 = foff(face_ptrs[2], face_per, fid);
        fc.matVy2Vz2 = foff(face_ptrs[3], face_per, fid);
        fc.matPlus2Min1f = foff(face_ptrs[4], face_per, fid);
        fc.matPlus2Min2f = foff(face_ptrs[5], face_per, fid);
        fc.matPlus2Min3f = foff(face_ptrs[6], face_per, fid);
        fc.matMin2Plus1f = foff(face_ptrs[7], face_per, fid);
        fc.matMin2Plus2f = foff(face_ptrs[8], face_per, fid);
        fc.matMin2Plus3f = foff(face_ptrs[9], face_per, fid);
        fc.matT1toVxf_Min = foff(face_ptrs[10], face_per, fid);
        fc.matVytoVxf_Min = foff(face_ptrs[11], face_per, fid);
        fc.matT1toVxf_Plus = foff(face_ptrs[12], face_per, fid);
        fc.matVytoVxf_Plus = foff(face_ptrs[13], face_per, fid);
        fc.rho_f = foff(11, side_per, fid);
        fc.lam_f = foff(12, side_per, fid);
        fc.mu_f = foff(13, side_per, fid);
        fc.vec_n = foff(14, vec_per, fid);
        fc.vec_s1 = foff(15, vec_per, fid);
        fc.vec_s2 = foff(16, vec_per, fid);
        fc.x_et = foff(17, plane, fid);
        fc.y_et = foff(18, plane, fid);
        fc.z_et = foff(19, plane, fid);
      }
    } else if (ep != ptrs_.size()) {
      throw std::runtime_error("extra medium pointer table size mismatch");
    }
    if (fault_active && gd_copy.mpi_size > 1) {
      fault_halo_create(
          &fhalo_, fault_count, f_gd.ny, f_gd.nz,
          f_gd.nj, f_gd.nk, f_gd.nj1, f_gd.nj2, f_gd.nk1, f_gd.nk2,
          gd_copy.neigh_y_front, gd_copy.neigh_y_back,
          gd_copy.neigh_z_low, gd_copy.neigh_z_high);
    }
    mv_.qs_freq = qs_freq_;
    mv_.dt = dt;
    mv_.matVx2Vz = matVx2Vz_d;
    mv_.matVy2Vz = matVy2Vz_d;
    mv_.matD = ptr<float>(kBufBoundaryMatD);
    float* wave = ptr<float>(kBufWave);
    if (wave == nullptr) {
      throw std::runtime_error("missing wavefield device buffer");
    }
    core_layer_len_ = static_cast<size_t>(ncmp) * gd.siz_icmp;
    const size_t wave_layer_len = core_layer_len_;
    w_pre_d = wave + wave_layer_len * 0;
    w_tmp_d = wave + wave_layer_len * 1;
    w_rhs_d = wave + wave_layer_len * 2;
    w_end_d = wave + wave_layer_len * 3;
    if (aux_layer_len_ > 0) {
      float* aux = ptr<float>(kBufPmlAux);
      if (aux == nullptr) {
        throw std::runtime_error("missing PML auxiliary buffer");
      }
      w_pre_aux_d = aux + aux_layer_len_ * 0;
      w_tmp_aux_d = aux + aux_layer_len_ * 1;
      w_rhs_aux_d = aux + aux_layer_len_ * 2;
      w_end_aux_d = aux + aux_layer_len_ * 3;
    }

    halo_active_mpi = gd.mpi_size > 1;
    halo_xcount = static_cast<size_t>(ncmp) * gd.nz * gd.ny * 3;
    halo_ycount = static_cast<size_t>(ncmp) * gd.nz * 3 * gd.nx;
    halo_zcount = static_cast<size_t>(ncmp) * 3 * gd.ny * gd.nx;
    if (halo_active_mpi) {
      float* hsx = ptr<float>(kBufHaloSendX);
      float* hrx = ptr<float>(kBufHaloRecvX);
      float* hsy = ptr<float>(kBufHaloSendY);
      float* hry = ptr<float>(kBufHaloRecvY);
      float* hsz = ptr<float>(kBufHaloSendZ);
      float* hrz = ptr<float>(kBufHaloRecvZ);
      if (hsx == nullptr || hrx == nullptr ||
          hsy == nullptr || hry == nullptr ||
          hsz == nullptr || hrz == nullptr) {
        throw std::runtime_error("missing MPI halo device buffers");
      }
      float* send_ptrs[6] = {
          hsx, hsx + halo_xcount,
          hsy, hsy + halo_ycount,
          hsz, hsz + halo_zcount,
      };
      float* recv_ptrs[6] = {
          hrx, hrx + halo_xcount,
          hry, hry + halo_ycount,
          hrz, hrz + halo_zcount,
      };
      const int neighbors[6] = {
          gd.neigh_x_low, gd.neigh_x_high,
          gd.neigh_y_front, gd.neigh_y_back,
          gd.neigh_z_low, gd.neigh_z_high,
      };
      halo_mpi_create(
          &halo_, ncmp, gd.nx, gd.ny, gd.nz,
          gd.ni1, gd.ni2, gd.nj1, gd.nj2, gd.nk1, gd.nk2,
          neighbors, send_ptrs, recv_ptrs);
    }

    if (top_free_) {
      pg_numel = static_cast<size_t>(15) * gd.ny * gd.nx;
      const size_t dis_numel = static_cast<size_t>(3) * gd.ny * gd.nx;
      CUDACHECK(cudaMalloc(reinterpret_cast<void**>(&pg_d),
                           pg_numel * sizeof(float)));
      CUDACHECK(cudaMalloc(reinterpret_cast<void**>(&dis_d),
                           dis_numel * sizeof(float)));
      CUDACHECK(cudaMemset(pg_d, 0, pg_numel * sizeof(float)));
      CUDACHECK(cudaMemset(dis_d, 0, dis_numel * sizeof(float)));
    }
    init_chunk_storage();
  }

  ~Impl() {
    halo_mpi_destroy(&halo_);
    fault_halo_destroy(&fhalo_);
    if (fault_station_dev != nullptr) cudaFree(fault_station_dev);
    if (fault_station_buf != nullptr) cudaFree(fault_station_buf);
    if (pg_d != nullptr) cudaFree(pg_d);
    if (dis_d != nullptr) cudaFree(dis_d);
  }

  void init_chunk_storage() {
    chunk.times.reserve(static_cast<size_t>(chunk_steps));
    chunk.receivers.reserve(owned_receiver_indices.size() *
                            static_cast<size_t>(ncmp) *
                            static_cast<size_t>(chunk_steps));
    chunk.lines.resize(lines.size());
    chunk.line_nr.resize(lines.size(), 0);
    for (size_t l = 0; l < lines.size(); ++l) {
      const size_t local_nr = local_line_samples[l].size();
      chunk.line_nr[l] = static_cast<int>(local_nr);
      chunk.lines[l].reserve(local_nr * static_cast<size_t>(ncmp) *
                             static_cast<size_t>(chunk_steps));
    }
    chunk.snapshots.resize(snapshots.size());
    for (size_t sn = 0; sn < snapshots.size(); ++sn) {
      chunk.snapshots[sn].index = static_cast<int>(sn);
      chunk.snapshots[sn].ni = snapshots[sn].ni;
      chunk.snapshots[sn].nj = snapshots[sn].nj;
      chunk.snapshots[sn].nk = snapshots[sn].nk;
    }
    chunk.fault_station_count = static_cast<int>(fault_stations.size());
    chunk.faults.resize(static_cast<size_t>(fault_count));
    for (int fid = 0; fid < fault_count; ++fid) {
      FaultChunk& fc = chunk.faults[static_cast<size_t>(fid)];
      fc.index = fid;
      fc.gk0 = gd_copy.gk0;
      fc.gj0 = gd_copy.gj0;
      fc.nk = gd_copy.nk;
      fc.nj = gd_copy.nj;
      fc.global_nk = gd_copy.global_nk;
      fc.global_nj = gd_copy.global_nj;
    }
  }

  void open_chunk(int start) {
    if (chunk_open) return;
    chunk_open = true;
    chunk_start = start;
    chunk_len = 0;
    const size_t cap = static_cast<size_t>(chunk_steps);
    chunk.start_step = start;
    chunk.nsteps = 0;
    chunk.receiver_count = static_cast<int>(owned_receiver_indices.size());
    chunk.times.clear();
    chunk.times.reserve(cap);
    chunk.receivers.resize(owned_receiver_indices.size() *
                           static_cast<size_t>(ncmp) * cap);
    for (size_t l = 0; l < lines.size(); ++l) {
      const size_t local_nr = local_line_samples[l].size();
      chunk.line_nr[l] = static_cast<int>(local_nr);
      chunk.lines[l].resize(local_nr * static_cast<size_t>(ncmp) * cap);
    }
    auto clear_snapshot = [](SnapshotChunk& sc) {
      sc.times.clear();
      sc.Vx.clear(); sc.Vy.clear(); sc.Vz.clear();
      sc.Txx.clear(); sc.Tyy.clear(); sc.Tzz.clear();
      sc.Txy.clear(); sc.Txz.clear(); sc.Tyz.clear();
      sc.Exx.clear(); sc.Eyy.clear(); sc.Ezz.clear();
      sc.Exy.clear(); sc.Exz.clear(); sc.Eyz.clear();
    };
    for (size_t sn = 0; sn < snapshots.size(); ++sn) {
      SnapshotChunk& sc = local_snap_chunks[sn];
      sc.index = static_cast<int>(sn);
      sc.ni = local_snap_blocks[sn].lni;
      sc.nj = local_snap_blocks[sn].lnj;
      sc.nk = local_snap_blocks[sn].lnk;
      clear_snapshot(sc);
      clear_snapshot(chunk.snapshots[sn]);
    }
    for (auto& sg : snap_gpu) sg.frames_used = 0;
    for (FaultChunk& fc : chunk.faults) {
      fc.times.clear();
      fc.data.clear();
    }
    chunk.fault_station_count = static_cast<int>(fault_stations.size());
    chunk.fault_station_data.clear();
  }

  void sample_step(int it) {
    if (it < 0 || it >= nt_total) {
      throw std::runtime_error("sample_step step index out of range");
    }
    if (fault_active) {
      fault_var_update(f_end_d, it, dt, f_gd, f_F, f_FC, f_FW);
      CUDACHECK(cudaDeviceSynchronize());
      if (fault_active && fhalo_.active) {
        fault_output_exchange(&fhalo_, f_F);
      }
    }
    if (it != step_cursor) {
      throw std::runtime_error("sample_step called out of sequence");
    }
    if (!chunk_open) open_chunk(it);
    if (it != chunk_start + chunk_len) {
      throw std::runtime_error("sample_step chunk sequence mismatch");
    }
    if (chunk_len >= chunk_steps) {
      throw std::runtime_error("sample_step exceeds preallocated chunk_steps");
    }
    const int local = chunk_len;
    const float t_cur = it * dt + t0;
    const float t_end = t_cur + dt;
    chunk.times.push_back(t_end);

    if (fault_active && (it % fault_io_skip) == 0) {
      const int ny_f = gd_copy.ny;
      const int nj1_f = gd_copy.nj1;
      const int nk1_f = gd_copy.nk1;
      const size_t plane = static_cast<size_t>(gd_copy.nz)
                         * static_cast<size_t>(gd_copy.ny);
      const size_t frame_elems = static_cast<size_t>(gd_copy.nk)
                               * static_cast<size_t>(gd_copy.nj);
      for (int fid = 0; fid < fault_count; ++fid) {
        FaultChunk& fc = chunk.faults[static_cast<size_t>(fid)];
        fc.times.push_back(t_end);
        const size_t old_size = fc.data.size();
        fc.data.resize(old_size + 9 * frame_elems);
        fault_one_t& fo = f_F.fault_one[fid];
        for (int comp = 0; comp < 9; ++comp) {
          const float* src = fo.output + static_cast<size_t>(comp) * plane
                           + static_cast<size_t>(nk1_f) * ny_f + nj1_f;
          float* dst = fc.data.data() + old_size
                     + static_cast<size_t>(comp) * frame_elems;
          CUDACHECK(cudaMemcpy2D(
              dst, static_cast<size_t>(gd_copy.nj) * sizeof(float),
              src, static_cast<size_t>(ny_f) * sizeof(float),
              static_cast<size_t>(gd_copy.nj) * sizeof(float),
              static_cast<size_t>(gd_copy.nk), cudaMemcpyDeviceToHost));
        }
      }
      CUDACHECK(cudaDeviceSynchronize());
    }

    if (fault_active && !fault_stations.empty()) {
      const int nsta = static_cast<int>(fault_stations.size());
      dim3 block(256);
      dim3 grid(static_cast<unsigned>((nsta * 9 + 255) / 256));
      fault_station_sample_kernel<<<grid, block>>>(
          f_F, f_gd, nsta, fault_station_dev, fault_station_buf);
      CUDACHECK(cudaGetLastError());
      const size_t old_size = chunk.fault_station_data.size();
      chunk.fault_station_data.resize(old_size
                                      + static_cast<size_t>(nsta) * 9);
      CUDACHECK(cudaMemcpy(
          chunk.fault_station_data.data() + old_size,
          fault_station_buf, static_cast<size_t>(nsta) * 9 * sizeof(float),
          cudaMemcpyDeviceToHost));
      chunk.fault_station_count = nsta;
    }

    if (total_slots > 0 && sample_accum_d != nullptr) {
      const int nslots = static_cast<int>(total_slots);
      dim3 block(256);
      dim3 grid(static_cast<unsigned>((nslots + 255) / 256));
      sample_accum_kernel<<<grid, block>>>(
          w_end_d, sample_index_d, sample_weights_d, sample_accum_d,
          static_cast<int>(recv_slots), static_cast<int>(line_slots),
          sample_accum_stride, local, gd_copy.siz_icmp);
      CUDACHECK(cudaGetLastError());
    }

    if (pg_d != nullptr && dis_d != nullptr) {
      dim3 block(32, 8);
      dim3 grid((gd_copy.ni + block.x - 1) / block.x,
                (gd_copy.nj + block.y - 1) / block.y);
      pg_update_kernel<<<grid, block>>>(
          w_end_d, w_pre_d, gd_copy.siz_icmp,
          gd_copy.siz_iy, gd_copy.siz_iz,
          gd_copy.ni1, gd_copy.nj1, gd_copy.nk2,
          gd_copy.ni, gd_copy.nj, pg_d, dis_d, dt);
      CUDACHECK(cudaGetLastError());
    }

    for (size_t sn = 0; sn < snapshots.size(); ++sn) {
      const SnapshotInfo& snap = snapshots[sn];
      const LocalSnapBlock& lb = local_snap_blocks[sn];
      const int snap_it1 = snap.it1;
      const int snap_dit = snap.dit;
      if (it < snap_it1) continue;
      const int snap_it_mod = (it - snap_it1) % snap_dit;
      const int snap_it_num = (it - snap_it1) / snap_dit;
      const int snap_steps = (nt_total - snap_it1) / snap_dit;
      if (snap_it_num <= snap_steps && snap_it_mod == 0) {
        SnapshotChunk& sc = local_snap_chunks[sn];
        sc.times.push_back(t_end);
        if (!lb.active || lb.lni <= 0 || lb.lnj <= 0 || lb.lnk <= 0) {
          continue;
        }
        SnapGpu& sg = snap_gpu[sn];
        if (sg.buf == nullptr || sg.ncomp <= 0 || sg.max_frames <= 0) {
          continue;
        }
        if (sg.frames_used >= sg.max_frames) {
          throw std::runtime_error("snapshot GPU frame capacity exceeded");
        }
        const int frame_elems = static_cast<int>(sg.frame_elems);
        dim3 block(256);
        dim3 grid(static_cast<unsigned>((frame_elems + 255) / 256));
        snapshot_frame_kernel<<<grid, block>>>(
            w_end_d, mv_, sg.buf,
            sg.frames_used, frame_elems, lb.lni, lb.lnj, lb.lnk,
            lb.i1, lb.j1, lb.k1, lb.di, lb.dj, lb.dk,
            gd_copy.siz_iy, gd_copy.siz_iz, gd_copy.siz_icmp,
            snap.out_vel, snap.out_stress, snap.out_strain, sg.ncomp);
        CUDACHECK(cudaGetLastError());
        sg.frames_used++;
      }
    }
    chunk_len++;
    step_cursor = it + 1;
    if (fault_active) {
      std::swap(f_pre_d, f_end_d);
    }
  }

  const SimulationChunk& finish_chunk() {
    auto clear_snapshot = [](SnapshotChunk& sc) {
      sc.times.clear();
      sc.Vx.clear(); sc.Vy.clear(); sc.Vz.clear();
      sc.Txx.clear(); sc.Tyy.clear(); sc.Tzz.clear();
      sc.Txy.clear(); sc.Txz.clear(); sc.Tyz.clear();
      sc.Exx.clear(); sc.Eyy.clear(); sc.Ezz.clear();
      sc.Exy.clear(); sc.Exz.clear(); sc.Eyz.clear();
    };
    auto copy_local_snapshots = [&]() {
      for (size_t sn = 0; sn < snapshots.size(); ++sn) {
        SnapshotChunk& sc = local_snap_chunks[sn];
        sc.index = static_cast<int>(sn);
        sc.ni = local_snap_blocks[sn].lni;
        sc.nj = local_snap_blocks[sn].lnj;
        sc.nk = local_snap_blocks[sn].lnk;
        chunk.snapshots[sn] = sc;
        chunk.snapshots[sn].index = static_cast<int>(sn);
        chunk.snapshots[sn].ni = sc.ni;
        chunk.snapshots[sn].nj = sc.nj;
        chunk.snapshots[sn].nk = sc.nk;
      }
    };
    if (!chunk_open) {
      chunk.start_step = step_cursor;
      chunk.nsteps = 0;
      chunk.receiver_count = static_cast<int>(owned_receiver_indices.size());
      chunk.times.clear();
      chunk.receivers.clear();
      for (size_t l = 0; l < lines.size(); ++l) {
        chunk.line_nr[l] = static_cast<int>(local_line_samples[l].size());
        chunk.lines[l].clear();
      }
      for (size_t sn = 0; sn < snapshots.size(); ++sn) {
        clear_snapshot(local_snap_chunks[sn]);
        clear_snapshot(chunk.snapshots[sn]);
      }
      copy_local_snapshots();
      return chunk;
    }
    const int n = chunk_len;
    chunk.start_step = chunk_start;
    chunk.nsteps = n;
    chunk.receiver_count = static_cast<int>(owned_receiver_indices.size());

    if (n > 0 && total_slots > 0 && sample_accum_d != nullptr) {
      const size_t stride = static_cast<size_t>(sample_accum_stride);
      const size_t copy_elems = static_cast<size_t>(n) * stride;
      sample_accum_host.resize(copy_elems);
      CUDACHECK(cudaMemcpy(sample_accum_host.data(), sample_accum_d,
                           copy_elems * sizeof(float),
                           cudaMemcpyDeviceToHost));
      chunk.receivers.resize(recv_slots * static_cast<size_t>(n));
      for (size_t slot = 0; slot < recv_slots; ++slot) {
        for (int t = 0; t < n; ++t) {
          chunk.receivers[slot * static_cast<size_t>(n) + t] =
              sample_accum_host[static_cast<size_t>(t) * stride + slot];
        }
      }
      for (size_t l = 0; l < lines.size(); ++l) {
        const size_t lstart = recv_slots + line_slot_offsets[l];
        const size_t lslots = local_line_samples[l].size()
                            * static_cast<size_t>(ncmp);
        chunk.line_nr[l] = static_cast<int>(local_line_samples[l].size());
        chunk.lines[l].resize(lslots * static_cast<size_t>(n));
        for (size_t slot = 0; slot < lslots; ++slot) {
          for (int t = 0; t < n; ++t) {
            chunk.lines[l][slot * static_cast<size_t>(n) + t] =
                sample_accum_host[static_cast<size_t>(t) * stride +
                                  lstart + slot];
          }
        }
      }
    } else {
      chunk.receivers.clear();
      for (size_t l = 0; l < lines.size(); ++l) {
        chunk.line_nr[l] = static_cast<int>(local_line_samples[l].size());
        chunk.lines[l].clear();
      }
    }

    for (size_t sn = 0; sn < snapshots.size(); ++sn) {
      SnapshotChunk& sc = local_snap_chunks[sn];
      SnapGpu& sg = snap_gpu[sn];
      if (sg.frames_used > 0 && sg.buf != nullptr) {
        const SnapshotInfo& snap = snapshots[sn];
        const size_t fe = sg.frame_elems;
        const size_t frames = static_cast<size_t>(sg.frames_used);
        const size_t used = frames * static_cast<size_t>(sg.ncomp) * fe;
        std::vector<float> host_buf(used);
        CUDACHECK(cudaMemcpy(host_buf.data(), sg.buf,
                             used * sizeof(float),
                             cudaMemcpyDeviceToHost));
        sc.Vx.clear(); sc.Vy.clear(); sc.Vz.clear();
        sc.Txx.clear(); sc.Tyy.clear(); sc.Tzz.clear();
        sc.Txy.clear(); sc.Txz.clear(); sc.Tyz.clear();
        sc.Exx.clear(); sc.Eyy.clear(); sc.Ezz.clear();
        sc.Exy.clear(); sc.Exz.clear(); sc.Eyz.clear();
        const size_t frame_total = frames * fe;
        if (snap.out_vel == 1) {
          sc.Vx.resize(frame_total);
          sc.Vy.resize(frame_total);
          sc.Vz.resize(frame_total);
        }
        if (snap.out_stress == 1) {
          sc.Txx.resize(frame_total);
          if (!snap.is_acoustic) {
            sc.Tyy.resize(frame_total);
            sc.Tzz.resize(frame_total);
            sc.Txy.resize(frame_total);
            sc.Txz.resize(frame_total);
            sc.Tyz.resize(frame_total);
          }
        }
        if (snap.out_strain == 1 && !snap.is_acoustic) {
          sc.Exx.resize(frame_total);
          sc.Eyy.resize(frame_total);
          sc.Ezz.resize(frame_total);
          sc.Exy.resize(frame_total);
          sc.Exz.resize(frame_total);
          sc.Eyz.resize(frame_total);
        }
        for (size_t f = 0; f < frames; ++f) {
          const float* frame = host_buf.data()
                             + f * static_cast<size_t>(sg.ncomp) * fe;
          int c = 0;
          if (snap.out_vel == 1) {
            std::memcpy(sc.Vx.data() + f * fe,
                        frame + static_cast<size_t>(c++) * fe,
                        fe * sizeof(float));
            std::memcpy(sc.Vy.data() + f * fe,
                        frame + static_cast<size_t>(c++) * fe,
                        fe * sizeof(float));
            std::memcpy(sc.Vz.data() + f * fe,
                        frame + static_cast<size_t>(c++) * fe,
                        fe * sizeof(float));
          }
          if (snap.out_stress == 1) {
            std::memcpy(sc.Txx.data() + f * fe,
                        frame + static_cast<size_t>(c++) * fe,
                        fe * sizeof(float));
            if (!snap.is_acoustic) {
              std::memcpy(sc.Tyy.data() + f * fe,
                          frame + static_cast<size_t>(c++) * fe,
                          fe * sizeof(float));
              std::memcpy(sc.Tzz.data() + f * fe,
                          frame + static_cast<size_t>(c++) * fe,
                          fe * sizeof(float));
              std::memcpy(sc.Txy.data() + f * fe,
                          frame + static_cast<size_t>(c++) * fe,
                          fe * sizeof(float));
              std::memcpy(sc.Txz.data() + f * fe,
                          frame + static_cast<size_t>(c++) * fe,
                          fe * sizeof(float));
              std::memcpy(sc.Tyz.data() + f * fe,
                          frame + static_cast<size_t>(c++) * fe,
                          fe * sizeof(float));
            }
          }
          if (snap.out_strain == 1 && !snap.is_acoustic) {
            std::memcpy(sc.Exx.data() + f * fe,
                        frame + static_cast<size_t>(c++) * fe,
                        fe * sizeof(float));
            std::memcpy(sc.Eyy.data() + f * fe,
                        frame + static_cast<size_t>(c++) * fe,
                        fe * sizeof(float));
            std::memcpy(sc.Ezz.data() + f * fe,
                        frame + static_cast<size_t>(c++) * fe,
                        fe * sizeof(float));
            std::memcpy(sc.Exy.data() + f * fe,
                        frame + static_cast<size_t>(c++) * fe,
                        fe * sizeof(float));
            std::memcpy(sc.Exz.data() + f * fe,
                        frame + static_cast<size_t>(c++) * fe,
                        fe * sizeof(float));
            std::memcpy(sc.Eyz.data() + f * fe,
                        frame + static_cast<size_t>(c++) * fe,
                        fe * sizeof(float));
          }
        }
      }
      sg.frames_used = 0;
    }
    copy_local_snapshots();
    chunk_open = false;
    chunk_len = 0;
    return chunk;
  }

  float* halo_level_d(int stage_kind) {
    if (stage_kind < 0 || stage_kind > 2) {
      throw std::runtime_error("halo invalid stage_kind");
    }
    return (stage_kind == 2) ? w_end_d : w_tmp_d;
  }

  void halo_begin() {
    if (halo_active_mpi) halo_mpi_begin(&halo_);
    if (fault_active && fhalo_.active) fault_halo_begin(&fhalo_);
  }

  void halo_send(int stage_kind) {
    if (halo_active_mpi) {
      halo_mpi_send(&halo_, halo_level_d(stage_kind));
    }
    if (fault_active && fhalo_.active) {
      float* f_level = (stage_kind == 2) ? f_end_d : f_tmp_d;
      fault_halo_send(&fhalo_, f_level);
    }
  }

  void halo_finish(int stage_kind) {
    if (halo_active_mpi) halo_mpi_finish(&halo_, halo_level_d(stage_kind));
    if (fault_active && fhalo_.active) {
      float* f_level = (stage_kind == 2) ? f_end_d : f_tmp_d;
      fault_halo_finish(&fhalo_, f_level);
    }
  }

  void onestage(int it, int istage, float coef_a, float coef_b,
                int stage_kind) {
    if (it < 0 || it >= nt_total) {
      throw std::runtime_error("onestage step index out of range");
    }
    if (istage < 0 || istage >= fd.num_rk_stages) {
      throw std::runtime_error("onestage RK stage index out of range");
    }
    float* w_cur_d = (istage == 0) ? w_pre_d : w_tmp_d;
    float* aux_cur_d = (istage == 0) ? w_pre_aux_d : w_tmp_aux_d;
    const bool dyn_fault = fault_active;
    float* f_cur_d = dyn_fault
        ? ((istage == 0) ? f_pre_d : f_tmp_d) : nullptr;
    PmlLaunchDesc pml = pml_base;
    for (int fi = 0; fi < pml.nfaces; ++fi) {
      PmlFaceDesc& f = pml.faces[fi];
      f.aux_cur = aux_cur_d + f.layer_offset;
      f.aux_rhs = w_rhs_aux_d + f.layer_offset;
    }
    const int ipair = it % fd.num_of_pairs;
    const int dir_x = fd.dir[0][ipair][istage];
    const int dir_y = fd.dir[1][ipair][istage];
    const int dir_z = fd.dir[2][ipair][istage];
    const int fdz_last = fd.last[2][ipair][istage][fd.num_of_ops - 1];

    rk_combine_t comb{};
    comb.pre = w_pre_d;
    comb.tmp = w_tmp_d;
    comb.end = w_end_d;
    comb.rhs = w_rhs_d;
    comb.source_mask = ptr<unsigned char>(kBufSourceMask);
    comb.coef_a = coef_a;
    comb.coef_b = coef_b;
    comb.stage_kind = stage_kind;
    comb.combine_enabled = 1;
    comb.write_next = (stage_kind == 1) ? 1 : 0;
    comb.source_combine_index = ptr<int>(kBufSourceCombine);
    comb.source_combine_count = source_combine_count;

    rk_combine_aux_t aux_comb{};
    aux_comb.pre = w_pre_aux_d;
    aux_comb.tmp = w_tmp_aux_d;
    aux_comb.end = w_end_aux_d;
    aux_comb.rhs = w_rhs_aux_d;
    aux_comb.coef_a = coef_a;
    aux_comb.coef_b = coef_b;
    aux_comb.stage_kind = stage_kind;
    aux_comb.combine_enabled = 1;
    aux_comb.write_next = (stage_kind == 1) ? 1 : 0;

    const bool visco_gmb =
        (medium_kind_ == CONST_MEDIUM_VISCOELASTIC_ISO && visco_kind_ == 2);
    rk_combine_t comb_exec = comb;
    rk_combine_aux_t aux_comb_exec = aux_comb;
    if (visco_gmb || dyn_fault) {
      // Explicitly disable the fused interior RK-combination path: dynamic
      // fault and GMB runs combine the wavefield in separate kernels below.
      comb_exec.combine_enabled = 0;
      comb_exec.write_next = 0;
      comb_exec.source_combine_count = 0;
      comb_exec.source_combine_index = nullptr;
      aux_comb_exec.combine_enabled = 0;
      aux_comb_exec.write_next = 0;
    }

    const int top_free = top_free_;
    const int fdz_last_arg = fdz_last;
    const int stress_fs_min = top_free
        ? (gd_copy.nk2 - (fd.num_of_ops - 2)) : gd_copy.nk2 + 1;
    const float* xi_x = ptr<float>(kBufMetricXiX);
    const float* xi_y = ptr<float>(kBufMetricXiY);
    const float* xi_z = ptr<float>(kBufMetricXiZ);
    const float* eta_x = ptr<float>(kBufMetricEtaX);
    const float* eta_y = ptr<float>(kBufMetricEtaY);
    const float* eta_z = ptr<float>(kBufMetricEtaZ);
    const float* zeta_x = ptr<float>(kBufMetricZetaX);
    const float* zeta_y = ptr<float>(kBufMetricZetaY);
    const float* zeta_z = ptr<float>(kBufMetricZetaZ);
    const size_t siz_icmp = gd_copy.siz_icmp;
    const size_t siz_iy = gd_copy.siz_iy;
    const size_t siz_iz = gd_copy.siz_iz;

    if (dyn_fault) {
      if (is_acoustic || medium_kind_ != CONST_MEDIUM_ELASTIC_ISO) {
        throw std::runtime_error(
            "dynamic fault requires elastic_iso medium"
        );
      }
      wave2fault_onestage(
          w_cur_d, w_rhs_d, f_wav, f_cur_d, f_rhs_d,
          f_FW, f_F, f_metric, f_gd);
      f_fdy.dir = dir_y;
      f_fdz.dir = dir_z;
      trial_slipweakening_onestage(
          w_cur_d, f_cur_d, f_pre_d, fault_is_free, dt,
          f_gd, f_metric, f_wav, f_FW, f_F, f_FC,
          &f_fdy, &f_fdz, gd_copy.mpi_rank);
      if (fault_method == 2) {
        // method 2: evaluate dT1/dt at every RK stage using the current
        // stage fault traction and the previous-step mT1 reference.
        fault_dt1_stage_update(dt, f_gd, f_F, f_FW);
      }
      fault2wave_onestage(
          w_cur_d, f_wav, f_cur_d, f_FW, f_F, f_metric, f_gd);
    }

    if (is_acoustic) {
      if (top_free) {
        sv_curv_col_ac_iso_timg_pre(
            w_cur_d, gd_copy.ni, gd_copy.nj,
            gd_copy.ni1, gd_copy.nj1, gd_copy.nk2, gd_copy.nz,
            siz_iy, siz_iz);
      }
      sv_curv_col_ac_iso_rhs_inner(
          w_cur_d, w_rhs_d, siz_icmp, siz_iy, siz_iz,
          gd_copy.ni1, gd_copy.nj1, gd_copy.nk1,
          gd_copy.ni, gd_copy.nj, gd_copy.nk,
          xi_x, xi_y, xi_z, eta_x, eta_y, eta_z,
          zeta_x, zeta_y, zeta_z,
          mv_.kappa, mv_.slw,
          dir_x, dir_y, dir_z, comb_exec, top_free,
          gd_copy.nk2 + 1, stress_fs_min);
      if (top_free) {
        sv_curv_col_ac_iso_rhs_vlow(
            w_cur_d, w_rhs_d, siz_icmp, siz_iy, siz_iz,
            gd_copy.ni1, gd_copy.nj1, gd_copy.nk1,
            gd_copy.ni, gd_copy.nj, gd_copy.nk2,
            xi_x, xi_y, xi_z, eta_x, eta_y, eta_z,
            zeta_x, zeta_y, zeta_z, mv_.kappa,
            dir_x, dir_y, dir_z, comb_exec);
      }
    } else {
      const int vel_fs_min = top_free ? (gd_copy.nk2 - fdz_last_arg)
                                      : gd_copy.nk2 + 1;
      if (medium_kind_ == CONST_MEDIUM_ELASTIC_VTI) {
        sv_curv_col_el_vti_rhs_inner(
            w_cur_d, w_rhs_d, siz_icmp, siz_iy, siz_iz,
            gd_copy.ni1, gd_copy.nj1, gd_copy.nk1,
            gd_copy.ni, gd_copy.nj, gd_copy.nk,
            xi_x, xi_y, xi_z, eta_x, eta_y, eta_z,
            zeta_x, zeta_y, zeta_z,
            mv_.c11, mv_.c13, mv_.c33, mv_.c55, mv_.c66, mv_.slw,
            dir_x, dir_y, dir_z, comb_exec, top_free,
            vel_fs_min, stress_fs_min);
      } else if (medium_kind_ == CONST_MEDIUM_ELASTIC_ANISO) {
        sv_curv_col_el_aniso_rhs_inner(
            w_cur_d, w_rhs_d, siz_icmp, siz_iy, siz_iz,
            gd_copy.ni1, gd_copy.nj1, gd_copy.nk1,
            gd_copy.ni, gd_copy.nj, gd_copy.nk,
            xi_x, xi_y, xi_z, eta_x, eta_y, eta_z,
            zeta_x, zeta_y, zeta_z,
            mv_.c11, mv_.c12, mv_.c13, mv_.c14, mv_.c15, mv_.c16,
            mv_.c22, mv_.c23, mv_.c24, mv_.c25, mv_.c26,
            mv_.c33, mv_.c34, mv_.c35, mv_.c36,
            mv_.c44, mv_.c45, mv_.c46,
            mv_.c55, mv_.c56, mv_.c66, mv_.slw,
            dir_x, dir_y, dir_z, comb_exec, top_free,
            vel_fs_min, stress_fs_min);
      } else {
        sv_curv_col_el_iso_rhs_inner(
            w_cur_d, w_rhs_d, siz_icmp, siz_iy, siz_iz,
            gd_copy.ni1, gd_copy.nj1, gd_copy.nk1,
            gd_copy.ni, gd_copy.nj, gd_copy.nk,
            xi_x, xi_y, xi_z, eta_x, eta_y, eta_z,
            zeta_x, zeta_y, zeta_z,
            mv_.lambda, mv_.mu, mv_.slw,
            dir_x, dir_y, dir_z, comb_exec, top_free,
            vel_fs_min, stress_fs_min);
      }
      if (top_free) {
        sv_curv_col_boundary_free_elastic(
            w_cur_d, w_rhs_d, siz_icmp, siz_iy, siz_iz,
            gd_copy.ni1, gd_copy.nj1, gd_copy.nk1,
            gd_copy.ni, gd_copy.nj, gd_copy.nk, gd_copy.nk2,
            xi_x, xi_y, xi_z, eta_x, eta_y, eta_z,
            zeta_x, zeta_y, zeta_z, mv_,
            dir_x, dir_y, dir_z, comb_exec, top_free, fdz_last_arg);
      }
    }

    sv_curv_col_boundary_pml(
        w_cur_d, w_rhs_d, siz_icmp, siz_iy, siz_iz,
        xi_x, xi_y, xi_z, eta_x, eta_y, eta_z,
        zeta_x, zeta_y, zeta_z, mv_, nbase,
        dir_x, dir_y, dir_z, comb_exec, aux_comb_exec,
        pml, top_free, gd_copy.nk2);

    if (visco_gmb) {
      sv_curv_col_vis_iso_atten(
          w_cur_d, w_rhs_d, siz_icmp, siz_iy, siz_iz,
          gd_copy.ni1, gd_copy.nj1, gd_copy.nk1,
          gd_copy.ni, gd_copy.nj, gd_copy.nk,
          mv_);
    }

    sv_curv_col_boundary_source(
        w_rhs_d, siz_icmp,
        ptr<float>(kBufMetricJac), ptr<float>(kBufMdRho),
        src_total_number, src_max_nt, src_max_stage, src_max_ext,
        it, istage, src_windowed ? 1 : 0, src_window_start,
        src_force_actived, src_moment_actived,
        is_acoustic ? 1 : 0,
        ptr<int>(kBufSrcItBegin), ptr<int>(kBufSrcItEnd),
        ptr<int>(kBufSrcExtNum), ptr<int>(kBufSrcExtIndx),
        ptr<float>(kBufSrcExtCoef),
        ptr<float>(kBufSrcFx), ptr<float>(kBufSrcFy),
        ptr<float>(kBufSrcFz),
        ptr<float>(kBufSrcMxx), ptr<float>(kBufSrcMyy),
        ptr<float>(kBufSrcMzz),
        ptr<float>(kBufSrcMxy), ptr<float>(kBufSrcMxz),
        ptr<float>(kBufSrcMyz));

    if (comb_exec.combine_enabled && source_combine_count > 0 &&
        comb_exec.source_combine_index != nullptr) {
      sv_curv_col_boundary_source_combine(
          w_rhs_d, siz_icmp, nbase, source_combine_count,
          comb_exec.source_combine_index, comb_exec);
    }

    if (dyn_fault) {
      f_fdx.dir = dir_x;
      f_fdy.dir = dir_y;
      f_fdz.dir = dir_z;
      sv_curv_col_el_iso_fault_onestage(
          w_cur_d, w_rhs_d, f_cur_d, f_rhs_d,
          fault_is_free, fault_method, f_wav, f_FW, f_F, f_FC,
          f_gd, f_metric, f_md, f_bdry,
          &f_fdx, &f_fdy, &f_fdz, gd_copy.mpi_rank);
      if (core_layer_len_ > 0) {
        dim3 block(256);
        dim3 grid(static_cast<unsigned>(
            (core_layer_len_ + block.x - 1) / block.x));
        rk_standard_combine_kernel<<<grid, block>>>(
            comb.pre, comb.tmp, comb.end, w_rhs_d,
            core_layer_len_, coef_a, coef_b, stage_kind);
        CUDACHECK(cudaGetLastError());
      }
      if (aux_layer_len_ > 0 && w_pre_aux_d != nullptr) {
        dim3 block(256);
        dim3 grid(static_cast<unsigned>(
            (aux_layer_len_ + block.x - 1) / block.x));
        rk_standard_combine_kernel<<<grid, block>>>(
            aux_comb.pre, aux_comb.tmp, aux_comb.end, w_rhs_aux_d,
            aux_layer_len_, coef_a, coef_b, stage_kind);
        CUDACHECK(cudaGetLastError());
      }
      const float rk_b_raw = (istage == 0 || istage == 3)
          ? (1.0f / 6.0f) : (1.0f / 3.0f);
      // Read the stage velocity from f_cur_d before the fault level is
      // combined into the next RK stage state.
      fault_var_stage_update(rk_b_raw, istage, dt, f_cur_d,
                             f_gd, f_F, f_FC, f_FW);
      {
        dim3 block(4, 8, 8);
        dim3 grid;
        grid.x = (2 * 9 + block.x - 1) / block.x;
        grid.y = (f_gd.nj + block.y - 1) / block.y;
        grid.z = (f_gd.nk + block.z - 1) / block.z;
        for (int fid = 0; fid < fault_count; ++fid) {
          const size_t fo = static_cast<size_t>(fid) * f_siz_ilevel;
          fault_wave_combine_kernel<<<grid, block>>>(
              f_F.fault_one[fid].united,
              f_gd.nj, f_gd.nk, f_gd.nj1, f_gd.nk1, f_gd.ny,
              f_siz_slice_yz, 9,
              f_pre_d + fo, f_tmp_d + fo, f_end_d + fo, f_rhs_d + fo,
              coef_a, coef_b, stage_kind);
        }
        CUDACHECK(cudaGetLastError());
      }
      float* w_sync = (stage_kind == 2) ? w_end_d : w_tmp_d;
      float* f_sync = (stage_kind == 2) ? f_end_d : f_tmp_d;
      fault2wave_onestage(
          w_sync, f_wav, f_sync, f_FW, f_F, f_metric, f_gd);
      return;
    }

    if (visco_gmb && comb.combine_enabled) {
      if (core_layer_len_ > 0) {
        dim3 block(256);
        dim3 grid(static_cast<unsigned>(
            (core_layer_len_ + block.x - 1) / block.x));
        rk_combine_all_wave_kernel<<<grid, block>>>(
            comb, siz_icmp, core_layer_len_);
        CUDACHECK(cudaGetLastError());
      }
      if (aux_layer_len_ > 0 && w_pre_aux_d != nullptr) {
        dim3 block(256);
        dim3 grid(static_cast<unsigned>(
            (aux_layer_len_ + block.x - 1) / block.x));
        rk_combine_all_aux_kernel<<<grid, block>>>(
            aux_comb, aux_layer_len_);
        CUDACHECK(cudaGetLastError());
      }
    }

    if (medium_kind_ == CONST_MEDIUM_VISCOELASTIC_ISO &&
        visco_kind_ == 2 && top_free && comb.stage_kind == 2) {
      sv_curv_col_vis_iso_free_rotate(
          w_end_d, siz_icmp, siz_iy, siz_iz,
          gd_copy.ni1, gd_copy.nj1, gd_copy.nk2,
          gd_copy.ni, gd_copy.nj, mv_);
    }
    if (medium_kind_ == CONST_MEDIUM_VISCOELASTIC_ISO &&
        visco_kind_ == 1 && comb.stage_kind == 2) {
      sv_curv_col_vis_iso_graves_atten(
          w_end_d, siz_icmp, siz_iy, siz_iz,
          gd_copy.ni1, gd_copy.nj1, gd_copy.nk1,
          gd_copy.ni, gd_copy.nj, gd_copy.nk, mv_);
    }

    if (stage_kind == 1) {
      float* tmp = w_tmp_d;
      w_tmp_d = w_rhs_d;
      w_rhs_d = tmp;
      float* tmp_aux = w_tmp_aux_d;
      w_tmp_aux_d = w_rhs_aux_d;
      w_rhs_aux_d = tmp_aux;
    }
  }

  std::vector<float> fault_final_data() const {
    if (!fault_active) return {};
    const int ny_f = gd_copy.ny;
    const size_t plane = static_cast<size_t>(gd_copy.nz)
                       * static_cast<size_t>(ny_f);
    const size_t frame_elems = static_cast<size_t>(gd_copy.nk)
                             * static_cast<size_t>(gd_copy.nj);
    std::vector<float> out(static_cast<size_t>(fault_count) * 2 * frame_elems);
    for (int fid = 0; fid < fault_count; ++fid) {
      const fault_one_t& fo = f_F.fault_one[fid];
      for (int q = 0; q < 2; ++q) {
        const float* src = fo.output
                         + static_cast<size_t>(9 + q) * plane
                         + static_cast<size_t>(gd_copy.nk1) * ny_f
                         + gd_copy.nj1;
        float* dst = out.data()
                   + (static_cast<size_t>(fid) * 2 + q) * frame_elems;
        CUDACHECK(cudaMemcpy2D(
            dst, static_cast<size_t>(gd_copy.nj) * sizeof(float),
            src, static_cast<size_t>(ny_f) * sizeof(float),
            static_cast<size_t>(gd_copy.nj) * sizeof(float),
            static_cast<size_t>(gd_copy.nk), cudaMemcpyDeviceToHost));
      }
    }
    return out;
  }

  void apply_ablexp() {
    if (!ablexp_enable_) return;
    sv_curv_col_ablexp_apply(
        w_end_d, gd_copy.siz_icmp, gd_copy.siz_iy, gd_copy.siz_iz,
        gd_copy.ni1, gd_copy.nj1, gd_copy.nk1,
        gd_copy.ni, gd_copy.nj, gd_copy.nk,
        ptr<float>(kBufAblexpEx), ptr<float>(kBufAblexpEy),
        ptr<float>(kBufAblexpEz), nbase, ablexp_enable_);
  }
};

Simulation::Simulation(std::vector<int64_t> vi, std::vector<double> vf,
                       std::vector<uint64_t> ptrs,
                       std::vector<std::string> names)
    : impl_(new Impl(std::move(vi), std::move(vf), std::move(ptrs),
                     std::move(names))) {}

Simulation::~Simulation() = default;

void Simulation::onestage(int it, int istage, float coef_a, float coef_b,
                          int stage_kind) {
  impl_->onestage(it, istage, coef_a, coef_b, stage_kind);
}

void Simulation::set_source_window(int window_start, bool windowed) {
  impl_->src_window_start = window_start;
  impl_->src_windowed = windowed;
}

void Simulation::set_levels(float* pre, float* tmp, float* rhs, float* end,
                            float* aux_pre, float* aux_tmp,
                            float* aux_rhs, float* aux_end) {
  impl_->w_pre_d = pre;
  impl_->w_tmp_d = tmp;
  impl_->w_rhs_d = rhs;
  impl_->w_end_d = end;
  if (aux_pre != nullptr || aux_tmp != nullptr ||
      aux_rhs != nullptr || aux_end != nullptr) {
    impl_->w_pre_aux_d = aux_pre;
    impl_->w_tmp_aux_d = aux_tmp;
    impl_->w_rhs_aux_d = aux_rhs;
    impl_->w_end_aux_d = aux_end;
  }
}

void Simulation::apply_ablexp() { impl_->apply_ablexp(); }

void Simulation::sample_step(int it) { impl_->sample_step(it); }

const SimulationChunk& Simulation::finish_chunk() {
  return impl_->finish_chunk();
}

std::vector<float> Simulation::pgvad() const {
  if (impl_->pg_d == nullptr || impl_->pg_numel == 0) {
    return {};
  }
  std::vector<float> out(impl_->pg_numel);
  CUDACHECK(cudaMemcpy(out.data(), impl_->pg_d,
                       impl_->pg_numel * sizeof(float),
                       cudaMemcpyDeviceToHost));
  return out;
}

std::vector<float> Simulation::fault_final() const {
  return impl_->fault_final_data();
}

int Simulation::steps() const { return impl_->nt_total; }
int Simulation::ncmp() const { return impl_->ncmp; }
int Simulation::medium_type() const { return impl_->medium_kind_; }
int Simulation::visco_type() const { return impl_->visco_kind_; }
bool Simulation::is_acoustic() const { return impl_->is_acoustic; }
const std::vector<std::string>& Simulation::cmp_names() const {
  return impl_->cmp_names;
}
const std::vector<ReceiverInfo>& Simulation::receivers() const {
  return impl_->receivers;
}
const std::vector<LineInfo>& Simulation::lines() const {
  return impl_->lines;
}
const std::vector<SnapshotInfo>& Simulation::snapshots() const {
  return impl_->snapshots;
}
const Grid& Simulation::grid() const { return impl_->gd_copy; }
bool Simulation::halo_active() const { return impl_->halo_active_mpi; }
void Simulation::halo_begin() { impl_->halo_begin(); }
void Simulation::halo_send(int stage_kind) { impl_->halo_send(stage_kind); }
void Simulation::halo_finish(int stage_kind) { impl_->halo_finish(stage_kind); }
const std::vector<int>& Simulation::owned_receiver_indices() const {
  return impl_->owned_receiver_indices;
}
const std::vector<std::vector<LocalLineSample>>&
Simulation::local_line_samples() const {
  return impl_->local_line_samples;
}
const std::vector<LocalSnapBlock>& Simulation::local_snap_blocks() const {
  return impl_->local_snap_blocks;
}

} // namespace cgfd3d
