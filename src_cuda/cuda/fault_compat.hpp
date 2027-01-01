#pragma once

#include <math.h>
#include <stddef.h>

#include "cuda_common.h"

// Minimal host/device-compatible data structures for the ported dynamic-fault
// kernels.  All array pointers inside these structs point to device memory and
// are populated from the FP32 PyTorch buffers in solver_cuda.cu.

struct fault_gd_t {
  int ni, nj, nk;
  int gk0;
  int global_nk;
  int nx, ny, nz;
  int ni1, ni2, nj1, nj2, nk1, nk2;
  size_t siz_iy;
  size_t siz_iz;
  size_t siz_slice_yz;
};

struct fault_metric_t {
  float* jac;
  float* xi_x; float* xi_y; float* xi_z;
  float* eta_x; float* eta_y; float* eta_z;
  float* zeta_x; float* zeta_y; float* zeta_z;
};

struct fault_md_t {
  float* lambda;
  float* mu;
  float* rho;
};

struct fault_wavfield_t {
  size_t Vx_pos;
  size_t Vy_pos;
  size_t Vz_pos;
  size_t Txx_pos;
  size_t Tyy_pos;
  size_t Tzz_pos;
  size_t Tyz_pos;
  size_t Txz_pos;
  size_t Txy_pos;
};

struct fault_bdryfree_t {
  float* matVx2Vz2;
  float* matVy2Vz2;
};

struct fault_fd_op_t {
  int dir;
};

typedef struct {
  float* D21_1; float* D22_1; float* D23_1;
  float* D31_1; float* D32_1; float* D33_1;
  float* D21_2; float* D22_2; float* D23_2;
  float* D31_2; float* D32_2; float* D33_2;

  float* matPlus2Min1; float* matPlus2Min2; float* matPlus2Min3;
  float* matPlus2Min4; float* matPlus2Min5;
  float* matMin2Plus1; float* matMin2Plus2; float* matMin2Plus3;
  float* matMin2Plus4; float* matMin2Plus5;

  float* matT1toVx_Min; float* matVytoVx_Min; float* matVztoVx_Min;
  float* matT1toVx_Plus; float* matVytoVx_Plus; float* matVztoVx_Plus;

  float* matVx2Vz1; float* matVy2Vz1;
  float* matVx2Vz2; float* matVy2Vz2;

  float* matPlus2Min1f; float* matPlus2Min2f; float* matPlus2Min3f;
  float* matMin2Plus1f; float* matMin2Plus2f; float* matMin2Plus3f;

  float* matT1toVxf_Min; float* matVytoVxf_Min;
  float* matT1toVxf_Plus; float* matVytoVxf_Plus;

  float* lam_f; float* mu_f; float* rho_f;

  float* vec_n; float* vec_s1; float* vec_s2;
  float* x_et; float* y_et; float* z_et;
} fault_coef_one_t;

typedef struct {
  int number_fault;
  int* fault_index;
  fault_coef_one_t fault_coef_one[5];
} fault_coef_t;

typedef struct {
  float* T0x; float* T0y; float* T0z;
  float* mu_s; float* mu_d; float* Dc; float* C0;

  float* output;
  float* Tn; float* Ts1; float* Ts2;
  float* Slip; float* Slip1; float* Slip2;
  float* Vs; float* Vs1; float* Vs2;
  float* Peak_vs; float* Init_t0;

  float* tTn; float* tTs1; float* tTs2;
  int* united;
  int* faultgrid;
  int* rup_index_y;
  int* rup_index_z;
  int* flag_rup;
  int* init_t0_flag;
} fault_one_t;

typedef struct {
  size_t* cmp_pos;
  char** cmp_name;
  int ncmp;
  int number_fault;
  int* fault_index;
  fault_one_t fault_one[5];
} fault_t;

typedef struct {
  int ny, nz, ncmp, nlevel;
  size_t siz_slice_yz;
  size_t siz_slice_yz_2;
  size_t siz_ilevel;
  float* v5d;
  float* T1x; float* T1y; float* T1z;
  float* hT1x; float* hT1y; float* hT1z;
  float* mT1x; float* mT1y; float* mT1z;
  size_t Vx_pos; size_t Vy_pos; size_t Vz_pos;
  size_t T2x_pos; size_t T2y_pos; size_t T2z_pos;
  size_t T3x_pos; size_t T3y_pos; size_t T3z_pos;
  int number_fault;
  int* fault_index;
} fault_wav_t;

// ---------------------------------------------------------------------------
// Small math helpers used by the ported fault kernels.
// ---------------------------------------------------------------------------
__host__ __device__ inline float fdlib_math_norm3(float* A) {
  const float x2 = A[0] * A[0];
  const float y2 = A[1] * A[1];
  const float z2 = A[2] * A[2];
  return sqrtf(x2 + y2 + z2);
}

__host__ __device__ inline void fdlib_math_invert3x3(float m[][3]) {
  double inv[3][3];
  inv[0][0] = m[1][1] * m[2][2] - m[2][1] * m[1][2];
  inv[0][1] = m[2][1] * m[0][2] - m[0][1] * m[2][2];
  inv[0][2] = m[0][1] * m[1][2] - m[0][2] * m[1][1];
  inv[1][0] = m[1][2] * m[2][0] - m[1][0] * m[2][2];
  inv[1][1] = m[0][0] * m[2][2] - m[2][0] * m[0][2];
  inv[1][2] = m[1][0] * m[0][2] - m[0][0] * m[1][2];
  inv[2][0] = m[1][0] * m[2][1] - m[1][1] * m[2][0];
  inv[2][1] = m[2][0] * m[0][1] - m[0][0] * m[2][1];
  inv[2][2] = m[0][0] * m[1][1] - m[0][1] * m[1][0];
  double det = inv[0][0] * m[0][0]
             + inv[0][1] * m[1][0]
             + inv[0][2] * m[2][0];
  det = 1.0 / det;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      m[i][j] = static_cast<float>(inv[i][j] * det);
    }
  }
}

__host__ __device__ inline void fdlib_math_matmul3x3(
    float A[][3], float B[][3], float C[][3]) {
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      C[i][j] = 0.0f;
      for (int k = 0; k < 3; ++k) C[i][j] += A[i][k] * B[k][j];
    }
  }
}

__host__ __device__ inline void fdlib_math_matmul3x1(
    float A[][3], float* B, float* C) {
  C[0] = A[0][0] * B[0] + A[0][1] * B[1] + A[0][2] * B[2];
  C[1] = A[1][0] * B[0] + A[1][1] * B[1] + A[1][2] * B[2];
  C[2] = A[2][0] * B[0] + A[2][1] * B[1] + A[2][2] * B[2];
}

__host__ __device__ inline void fdlib_math_cross_product(
    float* A, float* B, float* C) {
  C[0] = A[1] * B[2] - A[2] * B[1];
  C[1] = A[2] * B[0] - A[0] * B[2];
  C[2] = A[0] * B[1] - A[1] * B[0];
}

__host__ __device__ inline float fdlib_math_dot_product(float* A, float* B) {
  float result = 0.0f;
  for (int i = 0; i < 3; ++i) result += A[i] * B[i];
  return result;
}

// ---------------------------------------------------------------------------
// FD macros used by the reference fault kernels.
// ---------------------------------------------------------------------------
#define a_0 1.2500392377f
#define a_1 1.5417647610f
#define a_2 -0.3334118088f
#define a_3 0.0416862855f

#define M_FD_SHIFT_PTR_MAC22(deriv, var_ptr, stride, FLAG) \
  ((FLAG == 1) ? MAC22_F(deriv, var_ptr, stride) : MAC22_B(deriv, var_ptr, stride))
#define MAC22_F(deriv, var_ptr, stride) (deriv = *(var_ptr + stride) - *(var_ptr))
#define MAC22_B(deriv, var_ptr, stride) (deriv = *(var_ptr) - *(var_ptr - stride))

#define b_1 (-7.0f / 6.0f)
#define b_2 (8.0f / 6.0f)
#define b_3 (-1.0f / 6.0f)
#define M_FD_SHIFT_PTR_MAC24(deriv, var_ptr, stride, FLAG) \
  ((FLAG == 1) ? MAC24_F(deriv, var_ptr, stride) : MAC24_B(deriv, var_ptr, stride))
#define MAC24_F(deriv, var_ptr, stride) \
  (deriv = (b_1 * *(var_ptr)) + (b_2 * *(var_ptr + stride)) \
         + (b_3 * *(var_ptr + 2 * stride)))
#define MAC24_B(deriv, var_ptr, stride) \
  (deriv = -(b_1 * *(var_ptr)) - (b_2 * *(var_ptr - stride)) \
         - (b_3 * *(var_ptr - 2 * stride)))
#define VEC_24_F(deriv, var_ptr) \
  (deriv = (b_1 * *(var_ptr)) + (b_2 * *(var_ptr + 1)) \
         + (b_3 * *(var_ptr + 2)))
#define VEC_24_B(deriv, var_ptr) \
  (deriv = -(b_3 * *(var_ptr)) - (b_2 * *(var_ptr + 1)) \
         - (b_1 * *(var_ptr + 2)))

#define c_1 (-0.291647047f)
#define c_2 (-0.666745142f)
#define c_3 (1.250117713f)
#define c_4 (-0.333411808f)
#define c_5 (0.041686285f)
#define M_FD_SHIFT_PTR_MACDRP(deriv, var_ptr, stride, FLAG) \
  ((FLAG == 1) ? MACDRP_F(deriv, var_ptr, stride) : MACDRP_B(deriv, var_ptr, stride))
#define MACDRP_F(deriv, var_ptr, stride) \
  (deriv = (c_1 * *(var_ptr - stride)) + (c_2 * *(var_ptr)) \
         + (c_3 * *(var_ptr + stride)) + (c_4 * *(var_ptr + 2 * stride)) \
         + (c_5 * *(var_ptr + 3 * stride)))
#define MACDRP_B(deriv, var_ptr, stride) \
  (deriv = -(c_1 * *(var_ptr + stride)) - (c_2 * *(var_ptr)) \
         - (c_3 * *(var_ptr - stride)) - (c_4 * *(var_ptr - 2 * stride)) \
         - (c_5 * *(var_ptr - 3 * stride)))
#define M_FD_VEC_DRP(deriv, var_ptr, FLAG) \
  ((FLAG == 1) ? VEC_DRP_F(deriv, var_ptr) : VEC_DRP_B(deriv, var_ptr))
#define VEC_DRP_F(deriv, var_ptr) \
  (deriv = (c_1 * *(var_ptr)) + (c_2 * *(var_ptr + 1)) \
         + (c_3 * *(var_ptr + 2)) + (c_4 * *(var_ptr + 3)) \
         + (c_5 * *(var_ptr + 4)))
#define VEC_DRP_B(deriv, var_ptr) \
  (deriv = -(c_5 * *(var_ptr)) - (c_4 * *(var_ptr + 1)) \
         - (c_3 * *(var_ptr + 2)) - (c_2 * *(var_ptr + 3)) \
         - (c_1 * *(var_ptr + 4)))
#define M_FD_VEC(deriv, var_ptr, FLAG) \
  ((FLAG == 1) ? VEC_F(deriv, var_ptr) : VEC_B(deriv, var_ptr))
#define VEC_F(deriv, var_ptr) \
  (deriv = (c_1 * *(var_ptr - 1)) + (c_2 * *(var_ptr)) \
         + (c_3 * *(var_ptr + 1)) + (c_4 * *(var_ptr + 2)) \
         + (c_5 * *(var_ptr + 3)))
#define VEC_B(deriv, var_ptr) \
  (deriv = -(c_1 * *(var_ptr + 1)) - (c_2 * *(var_ptr)) \
         - (c_3 * *(var_ptr - 1)) - (c_4 * *(var_ptr - 2)) \
         - (c_5 * *(var_ptr - 3)))
