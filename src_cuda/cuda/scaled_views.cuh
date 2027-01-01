#pragma once

#include <stddef.h>

#include "constants.hpp"
#include "medium_view.hpp"

namespace cgfd3d {

// FP32-only wavefield component views.  The solver stores all wavefield,
// metric, and medium arrays as single-precision floats.
struct WaveConst {
  const float* Vx;
  const float* Vy;
  const float* Vz;
  const float* Txx;
  const float* Tyy;
  const float* Tzz;
  const float* Txy;
  const float* Txz;
  const float* Tyz;

  __device__ __forceinline__ WaveConst(
      const float* w, size_t siz_icmp, const float* = nullptr)
      : Vx(w + static_cast<size_t>(kCmpVx) * siz_icmp),
        Vy(w + static_cast<size_t>(kCmpVy) * siz_icmp),
        Vz(w + static_cast<size_t>(kCmpVz) * siz_icmp),
        Txx(w + static_cast<size_t>(kCmpTxx) * siz_icmp),
        Tyy(w + static_cast<size_t>(kCmpTyy) * siz_icmp),
        Tzz(w + static_cast<size_t>(kCmpTzz) * siz_icmp),
        Txy(w + static_cast<size_t>(kCmpTxy) * siz_icmp),
        Txz(w + static_cast<size_t>(kCmpTxz) * siz_icmp),
        Tyz(w + static_cast<size_t>(kCmpTyz) * siz_icmp) {}
};

struct WaveMut {
  float* Vx;
  float* Vy;
  float* Vz;
  float* Txx;
  float* Tyy;
  float* Tzz;
  float* Txy;
  float* Txz;
  float* Tyz;

  __device__ __forceinline__ WaveMut(
      float* w, size_t siz_icmp, const float* = nullptr)
      : Vx(w + static_cast<size_t>(kCmpVx) * siz_icmp),
        Vy(w + static_cast<size_t>(kCmpVy) * siz_icmp),
        Vz(w + static_cast<size_t>(kCmpVz) * siz_icmp),
        Txx(w + static_cast<size_t>(kCmpTxx) * siz_icmp),
        Tyy(w + static_cast<size_t>(kCmpTyy) * siz_icmp),
        Tzz(w + static_cast<size_t>(kCmpTzz) * siz_icmp),
        Txy(w + static_cast<size_t>(kCmpTxy) * siz_icmp),
        Txz(w + static_cast<size_t>(kCmpTxz) * siz_icmp),
        Tyz(w + static_cast<size_t>(kCmpTyz) * siz_icmp) {}
};

struct ScaledMetric {
  const float* jac;
  const float* xi_x;
  const float* xi_y;
  const float* xi_z;
  const float* eta_x;
  const float* eta_y;
  const float* eta_z;
  const float* zeta_x;
  const float* zeta_y;
  const float* zeta_z;

  __device__ __forceinline__ ScaledMetric(
      const float* jac_raw,
      const float* xi_x_raw, const float* xi_y_raw, const float* xi_z_raw,
      const float* eta_x_raw, const float* eta_y_raw,
      const float* eta_z_raw,
      const float* zeta_x_raw, const float* zeta_y_raw,
      const float* zeta_z_raw,
      const float* = nullptr)
      : jac(jac_raw), xi_x(xi_x_raw), xi_y(xi_y_raw), xi_z(xi_z_raw),
        eta_x(eta_x_raw), eta_y(eta_y_raw), eta_z(eta_z_raw),
        zeta_x(zeta_x_raw), zeta_y(zeta_y_raw), zeta_z(zeta_z_raw) {}
};

struct ScaledMediumView {
  int kind = 0;
  int visco_kind = 0;
  int ncmp = 0;
  int nbase = 0;
  int nmaxwell = 0;

  const float* slw = nullptr;
  const float* kappa = nullptr;
  const float* lambda = nullptr;
  const float* mu = nullptr;
  const float* c11 = nullptr;
  const float* c12 = nullptr;
  const float* c13 = nullptr;
  const float* c14 = nullptr;
  const float* c15 = nullptr;
  const float* c16 = nullptr;
  const float* c22 = nullptr;
  const float* c23 = nullptr;
  const float* c24 = nullptr;
  const float* c25 = nullptr;
  const float* c26 = nullptr;
  const float* c33 = nullptr;
  const float* c34 = nullptr;
  const float* c35 = nullptr;
  const float* c36 = nullptr;
  const float* c44 = nullptr;
  const float* c45 = nullptr;
  const float* c46 = nullptr;
  const float* c55 = nullptr;
  const float* c56 = nullptr;
  const float* c66 = nullptr;
  const float* Qp = nullptr;
  const float* Qs = nullptr;
  const float* wl = nullptr;
  const float* Ylam[kMaxMaxwell] = {};
  const float* Ymu[kMaxMaxwell] = {};
  float qs_freq = 0.0f;
  float dt = 0.0f;
  const float* matVx2Vz = nullptr;
  const float* matVy2Vz = nullptr;
  const float* matD = nullptr;

  __device__ __forceinline__ ScaledMediumView(
      const MediumView& mv, const float* = nullptr)
      : kind(mv.kind),
        visco_kind(mv.visco_kind),
        ncmp(mv.ncmp),
        nbase(mv.nbase),
        nmaxwell(mv.nmaxwell),
        slw(mv.slw),
        kappa(mv.kappa),
        lambda(mv.lambda),
        mu(mv.mu),
        c11(mv.c11),
        c12(mv.c12),
        c13(mv.c13),
        c14(mv.c14),
        c15(mv.c15),
        c16(mv.c16),
        c22(mv.c22),
        c23(mv.c23),
        c24(mv.c24),
        c25(mv.c25),
        c26(mv.c26),
        c33(mv.c33),
        c34(mv.c34),
        c35(mv.c35),
        c36(mv.c36),
        c44(mv.c44),
        c45(mv.c45),
        c46(mv.c46),
        c55(mv.c55),
        c56(mv.c56),
        c66(mv.c66),
        Qp(mv.Qp),
        Qs(mv.Qs),
        wl(mv.wl),
        qs_freq(mv.qs_freq),
        dt(mv.dt),
        matVx2Vz(mv.matVx2Vz),
        matVy2Vz(mv.matVy2Vz),
        matD(mv.matD) {
    for (int m = 0; m < kMaxMaxwell; ++m) {
      Ylam[m] = mv.Ylam[m];
      Ymu[m] = mv.Ymu[m];
    }
  }
};

} // namespace cgfd3d

__device__ __forceinline__ const float* make_cview(
    const float* raw, float = 1.0f) {
  return raw;
}

__device__ __forceinline__ const float* wave_cview(
    const float* layer_base, int comp, size_t siz_icmp,
    const float* = nullptr) {
  return layer_base + static_cast<size_t>(comp) * siz_icmp;
}

__device__ __forceinline__ float* wave_view(
    float* layer_base, int comp, size_t siz_icmp,
    const float* = nullptr) {
  return layer_base + static_cast<size_t>(comp) * siz_icmp;
}

__device__ __forceinline__ void scaled_atomic_add(
    float* base, size_t i, float v) {
  atomicAdd(base + i, v);
}

