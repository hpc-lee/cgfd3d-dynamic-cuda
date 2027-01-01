#include "fault_compat.hpp"
#include "cuda_common.h"
#include <cuda_runtime.h>
#include <math.h>

// Forward declarations for kernels defined in this file.
__global__ void
fault_var_update_gpu(float *f_Vx,float *f_Vy, float *f_Vz, 
                     float *f_T1x,float *f_T1y, float *f_T1z,
                     float *f_hT1x,float *f_hT1y, float *f_hT1z,
                     float *f_mT1x,float *f_mT1y, float *f_mT1z,
                     int nj, int nj1, int nk, int nk1, 
                     int ny, size_t siz_slice_yz,
                     int it, float dt, int id, 
                     fault_t F,  fault_coef_t FC);
__global__ void
fault_var_stage_update_gpu(int nj, int nj1, int nk, int nk1, int ny,
                           size_t siz_slice_yz, float coef, int istage,
                           float dt,
                           float* f_Vx, float* f_Vy, float* f_Vz,
                           int id, fault_t F, fault_coef_t FC);
__global__ void
fault_wav_update(fault_gd_t gd_d, int num_of_vars, 
                 float coef, int id, fault_t F,
                 float *w_update, float *w_input1, float *w_input2);
__global__ void
fault_wav_update_end(fault_gd_t gd_d, int num_of_vars, 
                     float coef, int id, fault_t F,
                     float *w_update, float *w_input2);

int fault_var_update(float* f_end_d, int it, float dt,
                     fault_gd_t gd_d, fault_t F,
                     fault_coef_t FC, fault_wav_t FW);

int fault_var_stage_update(float coef, int istage, float dt,
                           float* f_cur_d, fault_gd_t gd_d,
                           fault_t F, fault_coef_t FC, fault_wav_t FW);

__global__ void
fault_dt1_stage_update_gpu(int nj, int nj1, int nk, int nk1, int ny,
                           size_t siz_slice_yz, float dt,
                           float* f_T1x, float* f_T1y, float* f_T1z,
                           float* f_hT1x, float* f_hT1y, float* f_hT1z,
                           float* f_mT1x, float* f_mT1y, float* f_mT1z,
                           int id, fault_t F);

int fault_dt1_stage_update(float dt, fault_gd_t gd_d,
                           fault_t F, fault_wav_t FW);

int 
fault_var_update(float *f_end_d, int it, float dt,  
                 fault_gd_t gd_d, fault_t F, 
                 fault_coef_t FC, fault_wav_t FW)
{
  int nj  = gd_d.nj;
  int nj1 = gd_d.nj1;
  int nk  = gd_d.nk;
  int nk1 = gd_d.nk1;
  int ny  = gd_d.ny;
  size_t siz_slice_yz  = gd_d.siz_slice_yz;

  for(int id=0; id<FW.number_fault; id++)
  {
    float *f_T1x  = FW.T1x + id*7*siz_slice_yz;
    float *f_T1y  = FW.T1y + id*7*siz_slice_yz;
    float *f_T1z  = FW.T1z + id*7*siz_slice_yz;
    float *f_hT1x = FW.hT1x + id*siz_slice_yz;
    float *f_hT1y = FW.hT1y + id*siz_slice_yz;
    float *f_hT1z = FW.hT1z + id*siz_slice_yz;
    float *f_mT1x = FW.mT1x + id*siz_slice_yz;
    float *f_mT1y = FW.mT1y + id*siz_slice_yz;
    float *f_mT1z = FW.mT1z + id*siz_slice_yz;

    float *f_end_thisone = f_end_d + id*FW.siz_ilevel; 
    float *f_Vx = f_end_thisone + FW.Vx_pos; 
    float *f_Vy = f_end_thisone + FW.Vy_pos; 
    float *f_Vz = f_end_thisone + FW.Vz_pos; 
    {
      dim3 block(8,8);
      dim3 grid;
      grid.x = (nj + block.x - 1) / block.x;
      grid.y = (nk + block.y - 1) / block.y;
      fault_var_update_gpu<<<grid, block >>> ( f_Vx, f_Vy, f_Vz, 
                                               f_T1x, f_T1y, f_T1z,
                                               f_hT1x, f_hT1y, f_hT1z,
                                               f_mT1x, f_mT1y, f_mT1z,
                                               nj, nj1, nk, nk1, ny, 
                                               siz_slice_yz, it, dt, id, F, FC);
    }
  }

  return 0;
}

__global__ void
fault_var_update_gpu(float *f_Vx,float *f_Vy, float *f_Vz, 
                     float *f_T1x,float *f_T1y, float *f_T1z,
                     float *f_hT1x,float *f_hT1y, float *f_hT1z,
                     float *f_mT1x,float *f_mT1y, float *f_mT1z,
                     int nj, int nj1, int nk, int nk1, 
                     int ny, size_t siz_slice_yz,
                     int it, float dt, int id, 
                     fault_t F,  fault_coef_t FC)
{
  size_t iy = blockIdx.x * blockDim.x + threadIdx.x;
  size_t iz = blockIdx.y * blockDim.y + threadIdx.y;

  fault_one_t *F_thisone = F.fault_one + id;
  fault_coef_one_t *FC_thisone = FC.fault_coef_one + id;

  size_t iptr_f = (iy+nj1) + (iz+nk1)*ny;

  float Vs1, Vs2, Vs;
  float dVx, dVy, dVz;
  float vec_s1[3], vec_s2[3];

  if(iy<nj && iz<nk && F_thisone->united[iptr_f] == 0)
  {
    dVx = f_Vx[iptr_f + siz_slice_yz] - f_Vx[iptr_f];
    dVy = f_Vy[iptr_f + siz_slice_yz] - f_Vy[iptr_f];
    dVz = f_Vz[iptr_f + siz_slice_yz] - f_Vz[iptr_f];

    vec_s1[0] = FC_thisone->vec_s1[iptr_f*3 + 0];
    vec_s1[1] = FC_thisone->vec_s1[iptr_f*3 + 1];
    vec_s1[2] = FC_thisone->vec_s1[iptr_f*3 + 2];
    vec_s2[0] = FC_thisone->vec_s2[iptr_f*3 + 0];
    vec_s2[1] = FC_thisone->vec_s2[iptr_f*3 + 1];
    vec_s2[2] = FC_thisone->vec_s2[iptr_f*3 + 2];

    Vs1 = dVx * vec_s1[0] + dVy * vec_s1[1] + dVz * vec_s1[2];
    Vs2 = dVx * vec_s2[0] + dVy * vec_s2[1] + dVz * vec_s2[2];
    Vs  = sqrt(Vs2*Vs2 + Vs1*Vs1);
    F_thisone->Vs [iptr_f] = Vs;
    F_thisone->Vs1[iptr_f] = Vs1;
    F_thisone->Vs2[iptr_f] = Vs2; 
    // Slip is accumulated with RK weights in fault_var_stage_update; here
    // only the end-of-step slip-rate output and rupture diagnostics update.
    // Method 2 dT1/dt is evaluated per RK stage in fault_dt1_stage_update.
    f_mT1x[iptr_f] = f_T1x[iptr_f+3*siz_slice_yz];
    f_mT1y[iptr_f] = f_T1y[iptr_f+3*siz_slice_yz];
    f_mT1z[iptr_f] = f_T1z[iptr_f+3*siz_slice_yz];

    if(Vs > F_thisone->Peak_vs[iptr_f]) 
    {
      F_thisone->Peak_vs[iptr_f] = Vs;
    }

    if(F_thisone->init_t0_flag[iptr_f] == 0) {
      if (Vs > 1e-3) {
        F_thisone->Init_t0[iptr_f] = (it+1) * dt;;
        F_thisone->init_t0_flag[iptr_f] = 1;
        F_thisone->flag_rup[iptr_f] = 1;
      }
    }
  }
  return;
}

int
fault_var_stage_update(float coef, int istage, float dt,
                       float* f_cur_d, fault_gd_t gd_d,
                       fault_t F, fault_coef_t FC, fault_wav_t FW)
{
  int nj  = gd_d.nj;
  int nj1 = gd_d.nj1;
  int nk  = gd_d.nk;
  int nk1 = gd_d.nk1;
  int ny  = gd_d.ny;
  for(int id=0; id<F.number_fault; id++)
  {
    float* f_cur_thisone = f_cur_d + id*FW.siz_ilevel;
    float* f_Vx = f_cur_thisone + FW.Vx_pos;
    float* f_Vy = f_cur_thisone + FW.Vy_pos;
    float* f_Vz = f_cur_thisone + FW.Vz_pos;
    {
      dim3 block(8,8);
      dim3 grid;
      grid.x = (nj + block.x - 1) / block.x;
      grid.y = (nk + block.y - 1) / block.y;
      fault_var_stage_update_gpu <<<grid, block >>>(
                                 nj, nj1, nk, nk1, ny,
                                 gd_d.siz_slice_yz, coef, istage, dt,
                                 f_Vx, f_Vy, f_Vz, id, F, FC);
    }
  }
  return 0;
}

__global__ void
fault_var_stage_update_gpu(int nj, int nj1, int nk, int nk1, int ny,
                           size_t siz_slice_yz, float coef, int istage,
                           float dt,
                           float* f_Vx, float* f_Vy, float* f_Vz,
                           int id, fault_t F, fault_coef_t FC)
{
  size_t iy = blockIdx.x * blockDim.x + threadIdx.x;
  size_t iz = blockIdx.y * blockDim.y + threadIdx.y;

  fault_one_t *F_thisone = F.fault_one + id;
  fault_coef_one_t *FC_thisone = FC.fault_coef_one + id;
  size_t iptr_f = (iy+nj1) + (iz+nk1)*ny;

  if(iy<nj && iz<nk && F_thisone->united[iptr_f]==0)
  {
    if(istage == 0)
    {
      F_thisone->Tn [iptr_f] = coef * F_thisone->tTn [iptr_f];
      F_thisone->Ts1[iptr_f] = coef * F_thisone->tTs1 [iptr_f];
      F_thisone->Ts2[iptr_f] = coef * F_thisone->tTs2 [iptr_f];
    } else
    {
      F_thisone->Tn [iptr_f] += coef * F_thisone->tTn [iptr_f];
      F_thisone->Ts1[iptr_f] += coef * F_thisone->tTs1 [iptr_f];
      F_thisone->Ts2[iptr_f] += coef * F_thisone->tTs2 [iptr_f];
    }

    // Slip rate at this RK stage from the stage fault-side velocities.
    float dVx = f_Vx[iptr_f + siz_slice_yz] - f_Vx[iptr_f];
    float dVy = f_Vy[iptr_f + siz_slice_yz] - f_Vy[iptr_f];
    float dVz = f_Vz[iptr_f + siz_slice_yz] - f_Vz[iptr_f];
    float s1x = FC_thisone->vec_s1[iptr_f*3 + 0];
    float s1y = FC_thisone->vec_s1[iptr_f*3 + 1];
    float s1z = FC_thisone->vec_s1[iptr_f*3 + 2];
    float s2x = FC_thisone->vec_s2[iptr_f*3 + 0];
    float s2y = FC_thisone->vec_s2[iptr_f*3 + 1];
    float s2z = FC_thisone->vec_s2[iptr_f*3 + 2];
    float Vs1 = dVx * s1x + dVy * s1y + dVz * s1z;
    float Vs2 = dVx * s2x + dVy * s2y + dVz * s2z;
    float Vs = sqrtf(Vs1 * Vs1 + Vs2 * Vs2);
    if(istage == 0)
    {
      F_thisone->Vs [iptr_f] = coef * Vs;
      F_thisone->Vs1[iptr_f] = coef * Vs1;
      F_thisone->Vs2[iptr_f] = coef * Vs2;
    } else
    {
      F_thisone->Vs [iptr_f] += coef * Vs;
      F_thisone->Vs1[iptr_f] += coef * Vs1;
      F_thisone->Vs2[iptr_f] += coef * Vs2;
    }
    // Commit the RK-weighted slip increment at the last stage only, so the
    // friction law inside all stages sees the old-time-level Slip.
    if(istage == 3)
    {
      F_thisone->Slip[iptr_f]  += dt * F_thisone->Vs [iptr_f];
      F_thisone->Slip1[iptr_f] += dt * F_thisone->Vs1[iptr_f];
      F_thisone->Slip2[iptr_f] += dt * F_thisone->Vs2[iptr_f];
    }
  }
  return;
}

int
fault_dt1_stage_update(float dt, fault_gd_t gd_d,
                       fault_t F, fault_wav_t FW)
{
  int nj  = gd_d.nj;
  int nj1 = gd_d.nj1;
  int nk  = gd_d.nk;
  int nk1 = gd_d.nk1;
  int ny  = gd_d.ny;
  size_t siz_slice_yz = gd_d.siz_slice_yz;
  for(int id=0; id<F.number_fault; id++)
  {
    float* f_T1x = FW.T1x + id*7*siz_slice_yz;
    float* f_T1y = FW.T1y + id*7*siz_slice_yz;
    float* f_T1z = FW.T1z + id*7*siz_slice_yz;
    float* f_hT1x = FW.hT1x + id*siz_slice_yz;
    float* f_hT1y = FW.hT1y + id*siz_slice_yz;
    float* f_hT1z = FW.hT1z + id*siz_slice_yz;
    float* f_mT1x = FW.mT1x + id*siz_slice_yz;
    float* f_mT1y = FW.mT1y + id*siz_slice_yz;
    float* f_mT1z = FW.mT1z + id*siz_slice_yz;
    dim3 block(8,8);
    dim3 grid;
    grid.x = (nj + block.x - 1) / block.x;
    grid.y = (nk + block.y - 1) / block.y;
    fault_dt1_stage_update_gpu <<<grid, block >>>(
        nj, nj1, nk, nk1, ny, siz_slice_yz, dt,
        f_T1x, f_T1y, f_T1z, f_hT1x, f_hT1y, f_hT1z,
        f_mT1x, f_mT1y, f_mT1z, id, F);
  }
  return 0;
}

__global__ void
fault_dt1_stage_update_gpu(int nj, int nj1, int nk, int nk1, int ny,
                           size_t siz_slice_yz, float dt,
                           float* f_T1x, float* f_T1y, float* f_T1z,
                           float* f_hT1x, float* f_hT1y, float* f_hT1z,
                           float* f_mT1x, float* f_mT1y, float* f_mT1z,
                           int id, fault_t F)
{
  size_t iy = blockIdx.x * blockDim.x + threadIdx.x;
  size_t iz = blockIdx.y * blockDim.y + threadIdx.y;
  fault_one_t *F_thisone = F.fault_one + id;
  size_t iptr_f = (iy+nj1) + (iz+nk1) * ny;
  if(iy < nj && iz < nk && F_thisone->united[iptr_f] == 0)
  {
    float inv_dt = 1.0f / dt;
    f_hT1x[iptr_f] = (f_T1x[iptr_f + 3*siz_slice_yz] - f_mT1x[iptr_f]) * inv_dt;
    f_hT1y[iptr_f] = (f_T1y[iptr_f + 3*siz_slice_yz] - f_mT1y[iptr_f]) * inv_dt;
    f_hT1z[iptr_f] = (f_T1z[iptr_f + 3*siz_slice_yz] - f_mT1z[iptr_f]) * inv_dt;
  }
}

__global__ void
fault_wav_update(fault_gd_t gd_d, int num_of_vars, 
                 float coef, int id, fault_t F,
                 float *w_update, float *w_input1, float *w_input2)
{
  size_t ix = blockIdx.x * blockDim.x + threadIdx.x;
  size_t iy = blockIdx.y * blockDim.y + threadIdx.y;
  size_t iz = blockIdx.z * blockDim.z + threadIdx.z;

  fault_one_t *F_thisone = F.fault_one + id;
  int nj = gd_d.nj;
  int nk = gd_d.nk;
  int nj1 = gd_d.nj1;
  int nk1 = gd_d.nk1;
  int ny = gd_d.ny;
  size_t siz_slice_yz = gd_d.siz_slice_yz;

  size_t iptr_f = (iy+nj1) + (iz+nk1) * ny;
  if(ix < 2*num_of_vars && iy < nj && iz < nk && F_thisone->united[iptr_f]==0)
  {
    iptr_f = (iy+nj1) + (iz+nk1) * ny + ix * siz_slice_yz;
    w_update[iptr_f] = w_input1[iptr_f] + coef * w_input2[iptr_f];
  }
}

__global__ void
fault_wav_update_end(fault_gd_t gd_d, int num_of_vars, 
                     float coef, int id, fault_t F,
                     float *w_update, float *w_input2)
{
  size_t ix = blockIdx.x * blockDim.x + threadIdx.x;
  size_t iy = blockIdx.y * blockDim.y + threadIdx.y;
  size_t iz = blockIdx.z * blockDim.z + threadIdx.z;
  fault_one_t *F_thisone = F.fault_one + id;
      
  int nj = gd_d.nj;
  int nk = gd_d.nk;
  int nj1 = gd_d.nj1;
  int nk1 = gd_d.nk1;
  int ny = gd_d.ny;
  size_t siz_slice_yz = gd_d.siz_slice_yz;

  size_t iptr_f = (iy+nj1) + (iz+nk1) * ny;
  if(ix < 2*num_of_vars && iy < nj && iz < nk && F_thisone->united[iptr_f]==0)
  {
    iptr_f = (iy+nj1) + (iz+nk1) * ny + ix * siz_slice_yz;
    w_update[iptr_f] += coef * w_input2[iptr_f];
  }
}

