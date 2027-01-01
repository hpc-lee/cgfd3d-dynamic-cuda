#pragma once

#include "fault_compat.hpp"

int wave2fault_onestage(float* w_cur_d, float* w_rhs_d,
                        fault_wavfield_t wav_d,
                        float* f_cur_d, float* f_rhs_d,
                        fault_wav_t FW, fault_t F,
                        fault_metric_t metric_d, fault_gd_t gd_d);

int fault2wave_onestage(float* w_cur_d, fault_wavfield_t wav_d,
                        float* f_cur_d, fault_wav_t FW,
                        fault_t F, fault_metric_t metric_d,
                        fault_gd_t gd_d);

int trial_slipweakening_onestage(
    float* w_cur_d, float* f_cur_d, float* f_pre_d,
    int isfree, float dt, fault_gd_t gd_d, fault_metric_t metric_d,
    fault_wavfield_t wav_d, fault_wav_t FW, fault_t F,
    fault_coef_t FC, fault_fd_op_t* fdy_op, fault_fd_op_t* fdz_op,
    const int myid);

int sv_curv_col_el_iso_fault_onestage(
    float* w_cur_d, float* w_rhs_d, float* f_cur_d, float* f_rhs_d,
    int isfree, int imethod, fault_wavfield_t wav_d, fault_wav_t FW,
    fault_t F, fault_coef_t FC, fault_gd_t gd_d,
    fault_metric_t metric_d, fault_md_t md_d,
    fault_bdryfree_t bdryfree_d, fault_fd_op_t* fdx_op,
    fault_fd_op_t* fdy_op, fault_fd_op_t* fdz_op, const int myid);

int fault_var_update(float* f_end_d, int it, float dt,
                     fault_gd_t gd_d, fault_t F,
                     fault_coef_t FC, fault_wav_t FW);

int fault_var_stage_update(float coef, int istage, float dt,
                           float* f_cur_d, fault_gd_t gd_d,
                           fault_t F, fault_coef_t FC, fault_wav_t FW);

int fault_dt1_stage_update(float dt, fault_gd_t gd_d,
                           fault_t F, fault_wav_t FW);
