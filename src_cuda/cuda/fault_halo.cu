#include "fault_halo.cuh"

#include <stdexcept>
#include <string>

#include "cuda_common.h"

namespace {

void cuda_check(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    throw std::runtime_error(
        std::string("fault halo CUDA error in ") + what + ": " +
        cudaGetErrorString(err));
  }
}

void mpi_check(int err, const char* what) {
  if (err != MPI_SUCCESS) {
    char text[MPI_MAX_ERROR_STRING];
    int len = 0;
    MPI_Error_string(err, text, &len);
    throw std::runtime_error(
        std::string("fault halo MPI error in ") + what + ": " +
        std::string(text, static_cast<size_t>(len)));
  }
}

// Pack the low physical y rows (first ghost cells) for sending to the low
// y neighbor, where they become that neighbor's high ghost.
__global__ void __launch_bounds__(256) fault_pack_y1_kernel(
    const float* __restrict__ fw, float* __restrict__ sbuf,
    size_t siz_slice_yz, int ncmp, int ny,
    int nj1, int nk1, int ny1_g, int nk) {
  const int iy = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int iz = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (iy >= ny1_g || iz >= nk) return;
  const size_t iptr = static_cast<size_t>(iz + nk1) * ny
                    + static_cast<size_t>(iy + nj1);
  const size_t iptr_b = static_cast<size_t>(iz) * ny1_g + iy;
  for (int i = 0; i < 2 * ncmp; ++i) {
    sbuf[iptr_b + static_cast<size_t>(i) * ny1_g * nk] =
        fw[iptr + static_cast<size_t>(i) * siz_slice_yz];
  }
}

// Pack the high physical y rows (last ghost cells) for sending to the high
// y neighbor, where they become that neighbor's low ghost.
__global__ void __launch_bounds__(256) fault_pack_y2_kernel(
    const float* __restrict__ fw, float* __restrict__ sbuf,
    size_t siz_slice_yz, int ncmp, int ny,
    int nj1, int nj2, int nk1, int ny2_g, int nk) {
  const int iy = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int iz = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (iy >= ny2_g || iz >= nk) return;
  const size_t iptr = static_cast<size_t>(iz + nk1) * ny
                    + static_cast<size_t>(iy + nj2 - ny2_g + 1);
  const size_t iptr_b = static_cast<size_t>(iz) * ny2_g + iy;
  for (int i = 0; i < 2 * ncmp; ++i) {
    sbuf[iptr_b + static_cast<size_t>(i) * ny2_g * nk] =
        fw[iptr + static_cast<size_t>(i) * siz_slice_yz];
  }
}

__global__ void __launch_bounds__(256) fault_pack_z1_kernel(
    const float* __restrict__ fw, float* __restrict__ sbuf,
    size_t siz_slice_yz, int ncmp, int ny,
    int nk1, int full_ny, int nz1_g) {
  const int iy = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int iz = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (iy >= full_ny || iz >= nz1_g) return;
  const size_t iptr = static_cast<size_t>(iz + nk1) * ny
                    + static_cast<size_t>(iy);
  const size_t iptr_b = static_cast<size_t>(iz) * full_ny + iy;
  for (int i = 0; i < 2 * ncmp; ++i) {
    sbuf[iptr_b + static_cast<size_t>(i) * nz1_g * full_ny] =
        fw[iptr + static_cast<size_t>(i) * siz_slice_yz];
  }
}

__global__ void __launch_bounds__(256) fault_pack_z2_kernel(
    const float* __restrict__ fw, float* __restrict__ sbuf,
    size_t siz_slice_yz, int ncmp, int ny,
    int nk1, int nk2, int full_ny, int nz2_g) {
  const int iy = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int iz = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (iy >= full_ny || iz >= nz2_g) return;
  const size_t iptr = static_cast<size_t>(iz + nk2 - nz2_g + 1) * ny
                    + static_cast<size_t>(iy);
  const size_t iptr_b = static_cast<size_t>(iz) * full_ny + iy;
  for (int i = 0; i < 2 * ncmp; ++i) {
    sbuf[iptr_b + static_cast<size_t>(i) * nz2_g * full_ny] =
        fw[iptr + static_cast<size_t>(i) * siz_slice_yz];
  }
}

__global__ void __launch_bounds__(256) fault_unpack_y1_kernel(
    float* fw, const float* __restrict__ rbuf,
    size_t siz_slice_yz, int num_of_vars, int ny,
    int nj1, int nk1, int ny2_g, int nk, int has_neighbor) {
  const int iy = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int iz = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (!has_neighbor || iy >= ny2_g || iz >= nk) return;
  const size_t iptr = static_cast<size_t>(iz + nk1) * ny
                    + static_cast<size_t>(iy + nj1 - ny2_g);
  const size_t iptr_b = static_cast<size_t>(iz) * ny2_g + iy;
  for (int i = 0; i < 2 * num_of_vars; ++i) {
    fw[iptr + static_cast<size_t>(i) * siz_slice_yz] =
        rbuf[iptr_b + static_cast<size_t>(i) * ny2_g * nk];
  }
}

__global__ void __launch_bounds__(256) fault_unpack_y2_kernel(
    float* fw, const float* __restrict__ rbuf,
    size_t siz_slice_yz, int num_of_vars, int ny,
    int nj2, int nk1, int ny1_g, int nk, int has_neighbor) {
  const int iy = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int iz = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (!has_neighbor || iy >= ny1_g || iz >= nk) return;
  const size_t iptr = static_cast<size_t>(iz + nk1) * ny
                    + static_cast<size_t>(iy + nj2 + 1);
  const size_t iptr_b = static_cast<size_t>(iz) * ny1_g + iy;
  for (int i = 0; i < 2 * num_of_vars; ++i) {
    fw[iptr + static_cast<size_t>(i) * siz_slice_yz] =
        rbuf[iptr_b + static_cast<size_t>(i) * ny1_g * nk];
  }
}

__global__ void __launch_bounds__(256) fault_unpack_z1_kernel(
    float* fw, const float* __restrict__ rbuf,
    size_t siz_slice_yz, int num_of_vars, int ny,
    int nk1, int full_ny, int nz2_g, int has_neighbor) {
  const int iy = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int iz = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (!has_neighbor || iy >= full_ny || iz >= nz2_g) return;
  const size_t iptr = static_cast<size_t>(iz + nk1 - nz2_g) * ny
                    + static_cast<size_t>(iy);
  const size_t iptr_b = static_cast<size_t>(iz) * full_ny + iy;
  for (int i = 0; i < 2 * num_of_vars; ++i) {
    fw[iptr + static_cast<size_t>(i) * siz_slice_yz] =
        rbuf[iptr_b + static_cast<size_t>(i) * nz2_g * full_ny];
  }
}

__global__ void __launch_bounds__(256) fault_unpack_z2_kernel(
    float* fw, const float* __restrict__ rbuf,
    size_t siz_slice_yz, int num_of_vars, int ny,
    int nk2, int full_ny, int nz1_g, int has_neighbor) {
  const int iy = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int iz = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (!has_neighbor || iy >= full_ny || iz >= nz1_g) return;
  const size_t iptr = static_cast<size_t>(iz + nk2 + 1) * ny
                    + static_cast<size_t>(iy);
  const size_t iptr_b = static_cast<size_t>(iz) * full_ny + iy;
  for (int i = 0; i < 2 * num_of_vars; ++i) {
    fw[iptr + static_cast<size_t>(i) * siz_slice_yz] =
        rbuf[iptr_b + static_cast<size_t>(i) * nz1_g * full_ny];
  }
}

__global__ void __launch_bounds__(256) fault_out_pack_y_kernel(
    float* out, float* sbuf, size_t plane, int ny, int nj1, int nk1,
    int nk, int row_j, int ghost_n) {
  const int iy = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int iz = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (iy >= ghost_n || iz >= nk) return;
  const size_t src = static_cast<size_t>(iz + nk1) * ny
                   + static_cast<size_t>(row_j);
  const size_t dst = static_cast<size_t>(iy) * nk + iz;
  for (int c = 0; c < 9; ++c) {
    sbuf[dst + static_cast<size_t>(c) * ghost_n * nk] =
        out[src + static_cast<size_t>(c) * plane];
  }
}

__global__ void __launch_bounds__(256) fault_out_pack_z_kernel(
    float* out, float* sbuf, size_t plane, int ny, int nk1,
    int full_ny, int row_k, int ghost_n) {
  const int iy = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (iy >= full_ny || ghost_n <= 0) return;
  const int iz = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (iz >= ghost_n) return;
  const size_t src = static_cast<size_t>(row_k) * ny
                   + static_cast<size_t>(iy);
  const size_t dst = static_cast<size_t>(iy) * ghost_n + iz;
  for (int c = 0; c < 9; ++c) {
    sbuf[dst + static_cast<size_t>(c) * ghost_n * full_ny] =
        out[src + static_cast<size_t>(c) * plane];
  }
}

__global__ void __launch_bounds__(256) fault_out_unpack_y_kernel(
    float* out, const float* rbuf, size_t plane, int ny, int nj1,
    int nk1, int nk, int ghost_j, int ghost_n, int has_neighbor) {
  const int iy = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int iz = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (!has_neighbor || iy >= ghost_n || iz >= nk) return;
  const size_t dst = static_cast<size_t>(iz + nk1) * ny
                   + static_cast<size_t>(ghost_j);
  const size_t src = static_cast<size_t>(iy) * nk + iz;
  for (int c = 0; c < 9; ++c) {
    out[dst + static_cast<size_t>(c) * plane] =
        rbuf[src + static_cast<size_t>(c) * ghost_n * nk];
  }
}

__global__ void __launch_bounds__(256) fault_out_unpack_z_kernel(
    float* out, const float* rbuf, size_t plane, int ny, int nk1,
    int full_ny, int ghost_k, int ghost_n, int has_neighbor) {
  const int iy = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int iz = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (!has_neighbor || iy >= full_ny || iz >= ghost_n) return;
  const size_t dst = static_cast<size_t>(ghost_k) * ny
                   + static_cast<size_t>(iy);
  const size_t src = static_cast<size_t>(iy) * ghost_n + iz;
  for (int c = 0; c < 9; ++c) {
    out[dst + static_cast<size_t>(c) * plane] =
        rbuf[src + static_cast<size_t>(c) * ghost_n * full_ny];
  }
}

} // namespace

void fault_halo_create(
    FaultHaloState* st, int nfault,
    int ny, int nz, int nj, int nk,
    int nj1, int nj2, int nk1, int nk2,
    int neigh_y_low, int neigh_y_high,
    int neigh_z_low, int neigh_z_high) {
  *st = FaultHaloState{};
  st->nfault = nfault;
  st->ny = ny;
  st->nz = nz;
  st->nj = nj;
  st->nk = nk;
  st->nj1 = nj1;
  st->nj2 = nj2;
  st->nk1 = nk1;
  st->nk2 = nk2;
  st->ghost = 3;
  st->neigh_y_low = (neigh_y_low < 0) ? MPI_PROC_NULL : neigh_y_low;
  st->neigh_y_high = (neigh_y_high < 0) ? MPI_PROC_NULL : neigh_y_high;
  st->neigh_z_low = (neigh_z_low < 0) ? MPI_PROC_NULL : neigh_z_low;
  st->neigh_z_high = (neigh_z_high < 0) ? MPI_PROC_NULL : neigh_z_high;
  st->siz_slice_yz = static_cast<size_t>(ny) * static_cast<size_t>(nz);
  st->siz_ilevel = st->siz_slice_yz * 18;
  st->per_fault_y = static_cast<size_t>(st->ghost) * 18
                  * static_cast<size_t>(nk);
  st->per_fault_z = static_cast<size_t>(st->ghost) * 18
                  * static_cast<size_t>(st->ny);
  st->count_y = st->per_fault_y * static_cast<size_t>(nfault);
  st->count_z = st->per_fault_z * static_cast<size_t>(nfault);
  if (st->neigh_y_low == MPI_PROC_NULL && st->neigh_y_high == MPI_PROC_NULL &&
      st->neigh_z_low == MPI_PROC_NULL && st->neigh_z_high == MPI_PROC_NULL) {
    st->active = 0;
    return;
  }
  int mpi_initialized = 0;
  mpi_check(MPI_Initialized(&mpi_initialized), "MPI_Initialized");
  if (!mpi_initialized) {
    int provided = 0;
    mpi_check(MPI_Init_thread(nullptr, nullptr, MPI_THREAD_FUNNELED,
                              &provided),
              "MPI_Init_thread");
  }
  cuda_check(cudaMalloc(reinterpret_cast<void**>(&st->send_y1),
                        st->count_y * sizeof(float)), "malloc send_y1");
  cuda_check(cudaMalloc(reinterpret_cast<void**>(&st->send_y2),
                        st->count_y * sizeof(float)), "malloc send_y2");
  cuda_check(cudaMalloc(reinterpret_cast<void**>(&st->send_z1),
                        st->count_z * sizeof(float)), "malloc send_z1");
  cuda_check(cudaMalloc(reinterpret_cast<void**>(&st->send_z2),
                        st->count_z * sizeof(float)), "malloc send_z2");
  cuda_check(cudaMalloc(reinterpret_cast<void**>(&st->recv_y1),
                        st->count_y * sizeof(float)), "malloc recv_y1");
  cuda_check(cudaMalloc(reinterpret_cast<void**>(&st->recv_y2),
                        st->count_y * sizeof(float)), "malloc recv_y2");
  cuda_check(cudaMalloc(reinterpret_cast<void**>(&st->recv_z1),
                        st->count_z * sizeof(float)), "malloc recv_z1");
  cuda_check(cudaMalloc(reinterpret_cast<void**>(&st->recv_z2),
                        st->count_z * sizeof(float)), "malloc recv_z2");
  st->out_per_fault_y = 9 * static_cast<size_t>(st->nk);
  st->out_per_fault_z = 9 * static_cast<size_t>(st->ny);
  st->out_count_y = st->out_per_fault_y * static_cast<size_t>(nfault);
  st->out_count_z = st->out_per_fault_z * static_cast<size_t>(nfault);
  cuda_check(cudaMalloc(reinterpret_cast<void**>(&st->out_send_y1),
                        st->out_count_y * sizeof(float)), "malloc out_send_y1");
  cuda_check(cudaMalloc(reinterpret_cast<void**>(&st->out_send_y2),
                        st->out_count_y * sizeof(float)), "malloc out_send_y2");
  cuda_check(cudaMalloc(reinterpret_cast<void**>(&st->out_send_z1),
                        st->out_count_z * sizeof(float)), "malloc out_send_z1");
  cuda_check(cudaMalloc(reinterpret_cast<void**>(&st->out_send_z2),
                        st->out_count_z * sizeof(float)), "malloc out_send_z2");
  cuda_check(cudaMalloc(reinterpret_cast<void**>(&st->out_recv_y1),
                        st->out_count_y * sizeof(float)), "malloc out_recv_y1");
  cuda_check(cudaMalloc(reinterpret_cast<void**>(&st->out_recv_y2),
                        st->out_count_y * sizeof(float)), "malloc out_recv_y2");
  cuda_check(cudaMalloc(reinterpret_cast<void**>(&st->out_recv_z1),
                        st->out_count_z * sizeof(float)), "malloc out_recv_z1");
  cuda_check(cudaMalloc(reinterpret_cast<void**>(&st->out_recv_z2),
                        st->out_count_z * sizeof(float)), "malloc out_recv_z2");
  st->active = 1;
}

void fault_halo_destroy(FaultHaloState* st) {
  if (st->send_y1 != nullptr) cudaFree(st->send_y1);
  if (st->send_y2 != nullptr) cudaFree(st->send_y2);
  if (st->send_z1 != nullptr) cudaFree(st->send_z1);
  if (st->send_z2 != nullptr) cudaFree(st->send_z2);
  if (st->recv_y1 != nullptr) cudaFree(st->recv_y1);
  if (st->recv_y2 != nullptr) cudaFree(st->recv_y2);
  if (st->recv_z1 != nullptr) cudaFree(st->recv_z1);
  if (st->recv_z2 != nullptr) cudaFree(st->recv_z2);
  if (st->out_send_y1 != nullptr) cudaFree(st->out_send_y1);
  if (st->out_send_y2 != nullptr) cudaFree(st->out_send_y2);
  if (st->out_send_z1 != nullptr) cudaFree(st->out_send_z1);
  if (st->out_send_z2 != nullptr) cudaFree(st->out_send_z2);
  if (st->out_recv_y1 != nullptr) cudaFree(st->out_recv_y1);
  if (st->out_recv_y2 != nullptr) cudaFree(st->out_recv_y2);
  if (st->out_recv_z1 != nullptr) cudaFree(st->out_recv_z1);
  if (st->out_recv_z2 != nullptr) cudaFree(st->out_recv_z2);
  *st = FaultHaloState{};
}

void fault_halo_exchange(FaultHaloState* st, float* f_level) {
  if (!st->active || f_level == nullptr) return;
  const int ny1_g = st->ghost;
  const int ny2_g = st->ghost;
  const int nz1_g = st->ghost;
  const int nz2_g = st->ghost;
  const int ncmp = 9;
  const int full_ny = st->ny;
  const size_t slice = st->siz_slice_yz;

  // Step 1: y faces over physical k rows.
  {
    dim3 block(ny1_g, 8);
    dim3 grid((ny1_g + block.x - 1) / block.x,
              (st->nk + block.y - 1) / block.y);
    for (int id = 0; id < st->nfault; ++id) {
      fault_pack_y1_kernel<<<grid, block>>>(
          f_level + static_cast<size_t>(id) * st->siz_ilevel,
          st->send_y1 + static_cast<size_t>(id) * st->per_fault_y,
          slice, ncmp, st->ny, st->nj1, st->nk1, ny1_g, st->nk);
    }
  }
  {
    dim3 block(ny2_g, 8);
    dim3 grid((ny2_g + block.x - 1) / block.x,
              (st->nk + block.y - 1) / block.y);
    for (int id = 0; id < st->nfault; ++id) {
      fault_pack_y2_kernel<<<grid, block>>>(
          f_level + static_cast<size_t>(id) * st->siz_ilevel,
          st->send_y2 + static_cast<size_t>(id) * st->per_fault_y,
          slice, ncmp, st->ny, st->nj1, st->nj2, st->nk1, ny2_g, st->nk);
    }
  }
  cuda_check(cudaDeviceSynchronize(), "y pack sync");
  {
    MPI_Request reqs[4];
    int nreq = 0;
    const int count_y = static_cast<int>(st->count_y);
    if (st->neigh_y_low != MPI_PROC_NULL) {
      mpi_check(MPI_Irecv(st->recv_y1, count_y, MPI_FLOAT,
                          st->neigh_y_low, 420, MPI_COMM_WORLD,
                          &reqs[nreq++]), "irecv y1");
    }
    if (st->neigh_y_high != MPI_PROC_NULL) {
      mpi_check(MPI_Irecv(st->recv_y2, count_y, MPI_FLOAT,
                          st->neigh_y_high, 410, MPI_COMM_WORLD,
                          &reqs[nreq++]), "irecv y2");
    }
    if (st->neigh_y_low != MPI_PROC_NULL) {
      mpi_check(MPI_Isend(st->send_y1, count_y, MPI_FLOAT,
                          st->neigh_y_low, 410, MPI_COMM_WORLD,
                          &reqs[nreq++]), "isend y1");
    }
    if (st->neigh_y_high != MPI_PROC_NULL) {
      mpi_check(MPI_Isend(st->send_y2, count_y, MPI_FLOAT,
                          st->neigh_y_high, 420, MPI_COMM_WORLD,
                          &reqs[nreq++]), "isend y2");
    }
    if (nreq > 0) {
      mpi_check(MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE),
                "waitall y");
    }
  }
  {
    dim3 block(ny2_g, 8);
    dim3 grid((ny2_g + block.x - 1) / block.x,
              (st->nk + block.y - 1) / block.y);
    for (int id = 0; id < st->nfault; ++id) {
      fault_unpack_y1_kernel<<<grid, block>>>(
          f_level + static_cast<size_t>(id) * st->siz_ilevel,
          st->recv_y1 + static_cast<size_t>(id) * st->per_fault_y,
          slice, ncmp, st->ny, st->nj1, st->nk1, ny2_g, st->nk,
          st->neigh_y_low != MPI_PROC_NULL ? 1 : 0);
    }
  }
  {
    dim3 block(ny1_g, 8);
    dim3 grid((ny1_g + block.x - 1) / block.x,
              (st->nk + block.y - 1) / block.y);
    for (int id = 0; id < st->nfault; ++id) {
      fault_unpack_y2_kernel<<<grid, block>>>(
          f_level + static_cast<size_t>(id) * st->siz_ilevel,
          st->recv_y2 + static_cast<size_t>(id) * st->per_fault_y,
          slice, ncmp, st->ny, st->nj2, st->nk1, ny1_g, st->nk,
          st->neigh_y_high != MPI_PROC_NULL ? 1 : 0);
    }
  }
  cuda_check(cudaDeviceSynchronize(), "y unpack sync");

  // Step 2: z faces over the full padded y width (including fresh y ghosts)
  // so diagonal y/z ghost corners are populated as in the wavefield halo.
  {
    dim3 block(32, nz1_g);
    dim3 grid((full_ny + block.x - 1) / block.x,
              (nz1_g + block.y - 1) / block.y);
    for (int id = 0; id < st->nfault; ++id) {
      fault_pack_z1_kernel<<<grid, block>>>(
          f_level + static_cast<size_t>(id) * st->siz_ilevel,
          st->send_z1 + static_cast<size_t>(id) * st->per_fault_z,
          slice, ncmp, st->ny, st->nk1, full_ny, nz1_g);
    }
  }
  {
    dim3 block(32, nz2_g);
    dim3 grid((full_ny + block.x - 1) / block.x,
              (nz2_g + block.y - 1) / block.y);
    for (int id = 0; id < st->nfault; ++id) {
      fault_pack_z2_kernel<<<grid, block>>>(
          f_level + static_cast<size_t>(id) * st->siz_ilevel,
          st->send_z2 + static_cast<size_t>(id) * st->per_fault_z,
          slice, ncmp, st->ny, st->nk1, st->nk2, full_ny, nz2_g);
    }
  }
  cuda_check(cudaDeviceSynchronize(), "z pack sync");
  {
    MPI_Request reqs[4];
    int nreq = 0;
    const int count_z = static_cast<int>(st->count_z);
    if (st->neigh_z_low != MPI_PROC_NULL) {
      mpi_check(MPI_Irecv(st->recv_z1, count_z, MPI_FLOAT,
                          st->neigh_z_low, 440, MPI_COMM_WORLD,
                          &reqs[nreq++]), "irecv z1");
    }
    if (st->neigh_z_high != MPI_PROC_NULL) {
      mpi_check(MPI_Irecv(st->recv_z2, count_z, MPI_FLOAT,
                          st->neigh_z_high, 430, MPI_COMM_WORLD,
                          &reqs[nreq++]), "irecv z2");
    }
    if (st->neigh_z_low != MPI_PROC_NULL) {
      mpi_check(MPI_Isend(st->send_z1, count_z, MPI_FLOAT,
                          st->neigh_z_low, 430, MPI_COMM_WORLD,
                          &reqs[nreq++]), "isend z1");
    }
    if (st->neigh_z_high != MPI_PROC_NULL) {
      mpi_check(MPI_Isend(st->send_z2, count_z, MPI_FLOAT,
                          st->neigh_z_high, 440, MPI_COMM_WORLD,
                          &reqs[nreq++]), "isend z2");
    }
    if (nreq > 0) {
      mpi_check(MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE),
                "waitall z");
    }
  }
  {
    dim3 block(32, nz2_g);
    dim3 grid((full_ny + block.x - 1) / block.x,
              (nz2_g + block.y - 1) / block.y);
    for (int id = 0; id < st->nfault; ++id) {
      fault_unpack_z1_kernel<<<grid, block>>>(
          f_level + static_cast<size_t>(id) * st->siz_ilevel,
          st->recv_z1 + static_cast<size_t>(id) * st->per_fault_z,
          slice, ncmp, st->ny, st->nk1, full_ny, nz2_g,
          st->neigh_z_low != MPI_PROC_NULL ? 1 : 0);
    }
  }
  {
    dim3 block(32, nz1_g);
    dim3 grid((full_ny + block.x - 1) / block.x,
              (nz1_g + block.y - 1) / block.y);
    for (int id = 0; id < st->nfault; ++id) {
      fault_unpack_z2_kernel<<<grid, block>>>(
          f_level + static_cast<size_t>(id) * st->siz_ilevel,
          st->recv_z2 + static_cast<size_t>(id) * st->per_fault_z,
          slice, ncmp, st->ny, st->nk2, full_ny, nz1_g,
          st->neigh_z_high != MPI_PROC_NULL ? 1 : 0);
    }
  }
  cuda_check(cudaGetLastError(), "z unpack launch");
  cuda_check(cudaDeviceSynchronize(), "z unpack sync");

}

void fault_output_exchange(FaultHaloState* st, fault_t F) {
  if (!st->active || F.number_fault <= 0) return;
  const int ghost_n = 1;
  const size_t plane = st->siz_slice_yz;
  const int full_ny = st->ny;

  // Step 1: y direction exchange (pack physical boundary rows, fill y ghosts).
  {
    dim3 block(1, 256);
    dim3 grid(1, (st->nk + block.y - 1) / block.y);
    for (int id = 0; id < st->nfault; ++id) {
      float* out = F.fault_one[id].output;
      fault_out_pack_y_kernel<<<grid, block>>>(
          out, st->out_send_y1 + static_cast<size_t>(id) * st->out_per_fault_y,
          plane, st->ny, st->nj1, st->nk1, st->nk, st->nj1, ghost_n);
      fault_out_pack_y_kernel<<<grid, block>>>(
          out, st->out_send_y2 + static_cast<size_t>(id) * st->out_per_fault_y,
          plane, st->ny, st->nj1, st->nk1, st->nk, st->nj2, ghost_n);
    }
  }
  cuda_check(cudaDeviceSynchronize(), "output y pack sync");
  {
    const int cy = static_cast<int>(st->out_count_y);
    MPI_Request reqs[4];
    int nreq = 0;
    if (st->neigh_y_low != MPI_PROC_NULL) {
      mpi_check(MPI_Irecv(st->out_recv_y1, cy, MPI_FLOAT, st->neigh_y_low,
                          460, MPI_COMM_WORLD, &reqs[nreq++]), "irecv out y1");
    }
    if (st->neigh_y_high != MPI_PROC_NULL) {
      mpi_check(MPI_Irecv(st->out_recv_y2, cy, MPI_FLOAT, st->neigh_y_high,
                          450, MPI_COMM_WORLD, &reqs[nreq++]), "irecv out y2");
    }
    if (st->neigh_y_low != MPI_PROC_NULL) {
      mpi_check(MPI_Isend(st->out_send_y1, cy, MPI_FLOAT, st->neigh_y_low,
                          450, MPI_COMM_WORLD, &reqs[nreq++]), "isend out y1");
    }
    if (st->neigh_y_high != MPI_PROC_NULL) {
      mpi_check(MPI_Isend(st->out_send_y2, cy, MPI_FLOAT, st->neigh_y_high,
                          460, MPI_COMM_WORLD, &reqs[nreq++]), "isend out y2");
    }
    if (nreq > 0) {
      mpi_check(MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE), "waitall out y");
    }
  }
  {
    dim3 block(1, 256);
    dim3 grid(1, (st->nk + block.y - 1) / block.y);
    for (int id = 0; id < st->nfault; ++id) {
      float* out = F.fault_one[id].output;
      fault_out_unpack_y_kernel<<<grid, block>>>(
          out, st->out_recv_y1 + static_cast<size_t>(id) * st->out_per_fault_y,
          plane, st->ny, st->nj1, st->nk1, st->nk, st->nj1 - ghost_n,
          ghost_n, st->neigh_y_low != MPI_PROC_NULL ? 1 : 0);
      fault_out_unpack_y_kernel<<<grid, block>>>(
          out, st->out_recv_y2 + static_cast<size_t>(id) * st->out_per_fault_y,
          plane, st->ny, st->nj1, st->nk1, st->nk, st->nj2 + 1,
          ghost_n, st->neigh_y_high != MPI_PROC_NULL ? 1 : 0);
    }
  }
  cuda_check(cudaDeviceSynchronize(), "output y unpack sync");

  // Step 2: z direction exchange over the full y width (including the y
  // ghosts filled above) so diagonal ghost corners are populated as well.
  {
    dim3 block(256, 1);
    dim3 grid((full_ny + block.x - 1) / block.x, 1);
    for (int id = 0; id < st->nfault; ++id) {
      float* out = F.fault_one[id].output;
      fault_out_pack_z_kernel<<<grid, block>>>(
          out, st->out_send_z1 + static_cast<size_t>(id) * st->out_per_fault_z,
          plane, st->ny, st->nk1, full_ny, st->nk1, ghost_n);
      fault_out_pack_z_kernel<<<grid, block>>>(
          out, st->out_send_z2 + static_cast<size_t>(id) * st->out_per_fault_z,
          plane, st->ny, st->nk1, full_ny, st->nk2, ghost_n);
    }
  }
  cuda_check(cudaDeviceSynchronize(), "output z pack sync");
  {
    const int cz = static_cast<int>(st->out_count_z);
    MPI_Request reqs[4];
    int nreq = 0;
    if (st->neigh_z_low != MPI_PROC_NULL) {
      mpi_check(MPI_Irecv(st->out_recv_z1, cz, MPI_FLOAT, st->neigh_z_low,
                          480, MPI_COMM_WORLD, &reqs[nreq++]), "irecv out z1");
    }
    if (st->neigh_z_high != MPI_PROC_NULL) {
      mpi_check(MPI_Irecv(st->out_recv_z2, cz, MPI_FLOAT, st->neigh_z_high,
                          470, MPI_COMM_WORLD, &reqs[nreq++]), "irecv out z2");
    }
    if (st->neigh_z_low != MPI_PROC_NULL) {
      mpi_check(MPI_Isend(st->out_send_z1, cz, MPI_FLOAT, st->neigh_z_low,
                          470, MPI_COMM_WORLD, &reqs[nreq++]), "isend out z1");
    }
    if (st->neigh_z_high != MPI_PROC_NULL) {
      mpi_check(MPI_Isend(st->out_send_z2, cz, MPI_FLOAT, st->neigh_z_high,
                          480, MPI_COMM_WORLD, &reqs[nreq++]), "isend out z2");
    }
    if (nreq > 0) {
      mpi_check(MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE), "waitall out z");
    }
  }
  {
    dim3 block(256, 1);
    dim3 grid((full_ny + block.x - 1) / block.x, 1);
    for (int id = 0; id < st->nfault; ++id) {
      float* out = F.fault_one[id].output;
      fault_out_unpack_z_kernel<<<grid, block>>>(
          out, st->out_recv_z1 + static_cast<size_t>(id) * st->out_per_fault_z,
          plane, st->ny, st->nk1, full_ny, st->nk1 - ghost_n,
          ghost_n, st->neigh_z_low != MPI_PROC_NULL ? 1 : 0);
      fault_out_unpack_z_kernel<<<grid, block>>>(
          out, st->out_recv_z2 + static_cast<size_t>(id) * st->out_per_fault_z,
          plane, st->ny, st->nk1, full_ny, st->nk2 + 1,
          ghost_n, st->neigh_z_high != MPI_PROC_NULL ? 1 : 0);
    }
  }
  cuda_check(cudaGetLastError(), "output z unpack launch");
  cuda_check(cudaDeviceSynchronize(), "output z unpack sync");
}
