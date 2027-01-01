#pragma once

#include <stddef.h>
#include <mpi.h>
#include <cuda_runtime.h>

#include "fault_compat.hpp"

struct FaultHaloState {
  int active = 0;
  int nfault = 0;
  int ny = 0, nz = 0;
  int nj = 0, nk = 0;
  int nj1 = 0, nj2 = 0, nk1 = 0, nk2 = 0;
  int ghost = 3;
  int neigh_y_low = MPI_PROC_NULL;
  int neigh_y_high = MPI_PROC_NULL;
  int neigh_z_low = MPI_PROC_NULL;
  int neigh_z_high = MPI_PROC_NULL;
  size_t siz_slice_yz = 0;
  size_t siz_ilevel = 0;
  size_t per_fault_y = 0;
  size_t per_fault_z = 0;
  size_t count_y = 0;
  size_t count_z = 0;
  float* send_y1 = nullptr;
  float* send_y2 = nullptr;
  float* send_z1 = nullptr;
  float* send_z2 = nullptr;
  float* recv_y1 = nullptr;
  float* recv_y2 = nullptr;
  float* recv_z1 = nullptr;
  float* recv_z2 = nullptr;
  // One-cell ghost exchange for 9 fault output variables (station sampling).
  size_t out_per_fault_y = 0;
  size_t out_per_fault_z = 0;
  size_t out_count_y = 0;
  size_t out_count_z = 0;
  float* out_send_y1 = nullptr;
  float* out_send_y2 = nullptr;
  float* out_send_z1 = nullptr;
  float* out_send_z2 = nullptr;
  float* out_recv_y1 = nullptr;
  float* out_recv_y2 = nullptr;
  float* out_recv_z1 = nullptr;
  float* out_recv_z2 = nullptr;
  MPI_Request rreq[4] = {
      MPI_REQUEST_NULL, MPI_REQUEST_NULL,
      MPI_REQUEST_NULL, MPI_REQUEST_NULL};
  MPI_Request sreq[4] = {
      MPI_REQUEST_NULL, MPI_REQUEST_NULL,
      MPI_REQUEST_NULL, MPI_REQUEST_NULL};
  cudaStream_t stream = nullptr;
  cudaEvent_t compute_done = nullptr;
  cudaEvent_t pack_done = nullptr;
  cudaEvent_t unpack_done = nullptr;
  int unpack_pending = 0;
};

void fault_halo_create(
    FaultHaloState* st, int nfault,
    int ny, int nz, int nj, int nk,
    int nj1, int nj2, int nk1, int nk2,
    int neigh_y_low, int neigh_y_high,
    int neigh_z_low, int neigh_z_high);

void fault_halo_destroy(FaultHaloState* st);

// Non-blocking three-stage exchange of the 18 fault-wavefield planes (9
// components x 2 sides) for all faults on a level buffer sized
// [nfault][siz_ilevel].  begin() waits for the previous unpack and posts
// receives, send() packs and starts y MPI sends, finish() unpacks y, packs
// and exchanges z, unpacks z, and orders the default stream via events.
void fault_halo_begin(FaultHaloState* st);
void fault_halo_send(FaultHaloState* st, float* f_level);
void fault_halo_finish(FaultHaloState* st, float* f_level);

// Synchronous convenience wrapper (begin/send/finish).
void fault_halo_exchange(FaultHaloState* st, float* f_level);

// Exchange one ghost layer of the 9 fault output fields (Tn..Slip2) in the
// y/z directions for fault-station interpolation across MPI partitions,
// using the dedicated stream and events instead of device-wide syncs.
void fault_output_exchange(FaultHaloState* st, fault_t F);
