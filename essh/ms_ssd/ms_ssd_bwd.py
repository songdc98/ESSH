from __future__ import annotations
import os
import torch
from ms_ssd_fwd import HAS_TRITON, PBLK, _next_pow2, ms_ssd_build_tables_fused, ms_ssd_forward
if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _ms_ssd_bwd_kernel(v_ptr, w_ptr, g_ptr, dt_ptr, dy_ptr, h_ptr, dv_ptr, dw_ptr, dg_ptr, ddt_ptr, ftab_ptr, ao_ptr, bo_ptr, ic_ptr, is_ptr, rc_ptr, rs_ptr, px_ptr, pao_ptr, pbo_ptr, pic_ptr, pis_ptr, prc_ptr, prs_ptr, K, L, sv_b, sv_l, sv_k, sv_p, sg_b, sg_l, sg_k, P, NCHUNK, C: tl.constexpr, PP: tl.constexpr, RP: tl.constexpr, DOT_PREC: tl.constexpr):
        pid = tl.program_id(0)
        b = pid // K
        k = pid % K
        offs_c = tl.arange(0, C)
        offs_p = tl.arange(0, PP)
        offs_r = tl.arange(0, RP)
        pmask = offs_p < P
        tab_off = k * C * RP + offs_c[:, None] * RP + offs_r[None, :]
        ao = tl.load(ao_ptr + tab_off)
        bo = tl.load(bo_ptr + tab_off)
        ic = tl.load(ic_ptr + tab_off)
        is_ = tl.load(is_ptr + tab_off)
        rc = tl.load(rc_ptr + k * RP + offs_r)
        rs = tl.load(rs_ptr + k * RP + offs_r)
        dmat = offs_c[:, None] - offs_c[None, :]
        causal = dmat >= 0
        frow = ftab_ptr + k * C
        Du = tl.zeros((RP, PP), dtype=tl.float32)
        Dw = tl.zeros((RP, PP), dtype=tl.float32)
        x_acc = tl.zeros((C, C), dtype=tl.float32)
        dao_acc = tl.zeros((C, RP), dtype=tl.float32)
        dbo_acc = tl.zeros((C, RP), dtype=tl.float32)
        dic_acc = tl.zeros((C, RP), dtype=tl.float32)
        dis_acc = tl.zeros((C, RP), dtype=tl.float32)
        drc_acc = tl.zeros((RP,), dtype=tl.float32)
        drs_acc = tl.zeros((RP,), dtype=tl.float32)
        for it in range(0, NCHUNK):
            n = NCHUNK - 1 - it
            offs_t = n * C + offs_c
            tmask = offs_t < L
            base_g = b * sg_b + offs_t * sg_l + k * sg_k
            dt_c = tl.load(dt_ptr + base_g, mask=tmask, other=0.0).to(tl.float32)
            w_c = tl.load(w_ptr + base_g, mask=tmask, other=0.0).to(tl.float32)
            g_c = tl.load(g_ptr + base_g, mask=tmask, other=0.0).to(tl.float32)
            vmask = tmask[:, None] & pmask[None, :]
            v_off = b * sv_b + offs_t[:, None] * sv_l + k * sv_k + offs_p[None, :] * sv_p
            v_c = tl.load(v_ptr + v_off, mask=vmask, other=0.0).to(tl.float32)
            dy_c = tl.load(dy_ptr + v_off, mask=vmask, other=0.0).to(tl.float32)
            h_off = pid * NCHUNK * 2 * RP * PP + n * 2 * RP * PP + offs_r[:, None] * PP + offs_p[None, :]
            hu = tl.load(h_ptr + h_off)
            hw = tl.load(h_ptr + h_off + RP * PP)
            dq = tl.cumsum(dt_c, axis=0)
            d_last = tl.sum(dt_c, axis=0)
            edq = tl.exp(-dq)
            ein_f = tl.exp(dq - d_last)
            wv = w_c[:, None] * v_c
            wv2 = wv * ein_f[:, None]
            f_vals = tl.load(frow + dmat, mask=causal, other=0.0)
            e_mat = tl.exp(tl.where(causal, dq[None, :] - dq[:, None], -1e+30))
            s_mat = f_vals * e_mat
            y2 = (tl.dot(ao, hu, input_precision=DOT_PREC) + tl.dot(bo, hw, input_precision=DOT_PREC)) * edq[:, None]
            y1 = tl.dot(s_mat, wv, input_precision=DOT_PREC)
            dyh = dy_c * g_c[:, None]
            eddy = dyh * edq[:, None]
            dg_c = tl.sum(dy_c * (y1 + y2), axis=1)
            tl.store(dg_ptr + base_g, dg_c, mask=tmask)
            dwv2 = tl.dot(ic, Du, input_precision=DOT_PREC) + tl.dot(is_, Dw, input_precision=DOT_PREC)
            ein = tl.sum(wv2 * dwv2, axis=1)
            ds_mat = tl.dot(dyh, tl.trans(wv), input_precision=DOT_PREC)
            x_acc += e_mat * ds_mat
            w_mat = s_mat * ds_mat
            ddq = tl.sum(w_mat, axis=0) - tl.sum(w_mat, axis=1) - tl.sum(y2 * dyh, axis=1) + ein
            dwv = tl.dot(tl.trans(s_mat), dyh, input_precision=DOT_PREC) + ein_f[:, None] * dwv2
            dv_c = w_c[:, None] * dwv
            dw_c = tl.sum(v_c * dwv, axis=1)
            tl.store(dv_ptr + v_off, dv_c, mask=vmask)
            tl.store(dw_ptr + base_g, dw_c, mask=tmask)
            edl = tl.exp(-d_last)
            su_u = tl.sum(hu * Du, axis=1)
            sw_w = tl.sum(hw * Dw, axis=1)
            su_w = tl.sum(hu * Dw, axis=1)
            sw_u = tl.sum(hw * Du, axis=1)
            ddl = -edl * tl.sum(rc * (su_u + sw_w) + rs * (su_w - sw_u), axis=0) - tl.sum(ein, axis=0)
            ddq += tl.where(offs_c == C - 1, ddl, 0.0)
            tot = tl.sum(ddq, axis=0)
            ddt_c = tot - tl.cumsum(ddq, axis=0) + ddq
            tl.store(ddt_ptr + base_g, ddt_c, mask=tmask)
            dao_acc += tl.dot(eddy, tl.trans(hu), input_precision=DOT_PREC)
            dbo_acc += tl.dot(eddy, tl.trans(hw), input_precision=DOT_PREC)
            dic_acc += tl.dot(wv2, tl.trans(Du), input_precision=DOT_PREC)
            dis_acc += tl.dot(wv2, tl.trans(Dw), input_precision=DOT_PREC)
            drc_acc += edl * (su_u + sw_w)
            drs_acc += edl * (su_w - sw_u)
            du_new = edl * (rc[:, None] * Du + rs[:, None] * Dw) + tl.dot(tl.trans(ao), eddy, input_precision=DOT_PREC)
            dw_new = edl * (-rs[:, None] * Du + rc[:, None] * Dw) + tl.dot(tl.trans(bo), eddy, input_precision=DOT_PREC)
            Du = du_new
            Dw = dw_new
        tl.store(px_ptr + pid * C * C + offs_c[:, None] * C + offs_c[None, :], x_acc)
        p_off = pid * C * RP + offs_c[:, None] * RP + offs_r[None, :]
        tl.store(pao_ptr + p_off, dao_acc)
        tl.store(pbo_ptr + p_off, dbo_acc)
        tl.store(pic_ptr + p_off, dic_acc)
        tl.store(pis_ptr + p_off, dis_acc)
        tl.store(prc_ptr + pid * RP + offs_r, drc_acc)
        tl.store(prs_ptr + pid * RP + offs_r, drs_acc)
if HAS_TRITON:

    @triton.jit
    def _ms_ssd_bwd_pm_kernel(v_ptr, w_ptr, g_ptr, dt_ptr, dy_ptr, h_ptr, dv_ptr, dw_ptr, dg_ptr, ddt_ptr, ao_ptr, bo_ptr, ic_ptr, is_ptr, rc_ptr, rs_ptr, tc_ptr, ts_ptr, cc_ptr, cs_ptr, pao_ptr, pbo_ptr, pic_ptr, pis_ptr, prc_ptr, prs_ptr, pa1_ptr, pa2_ptr, pa3_ptr, pa4_ptr, K, L, sv_b, sv_l, sv_k, sv_p, sg_b, sg_l, sg_k, sw_b, sw_l, sw_k, sw_r, P, R, NCHUNK, C: tl.constexpr, PP: tl.constexpr, RP: tl.constexpr, DOT_PREC: tl.constexpr, PM_DT: tl.constexpr=False):
        pid = tl.program_id(0)
        b = pid // K
        k = pid % K
        offs_c = tl.arange(0, C)
        offs_p = tl.arange(0, PP)
        offs_r = tl.arange(0, RP)
        pmask = offs_p < P
        rmask = offs_r < R
        tab_off = k * C * RP + offs_c[:, None] * RP + offs_r[None, :]
        ao = tl.load(ao_ptr + tab_off)
        bo = tl.load(bo_ptr + tab_off)
        ic = tl.load(ic_ptr + tab_off)
        is_ = tl.load(is_ptr + tab_off)
        rc = tl.load(rc_ptr + k * RP + offs_r)
        rs = tl.load(rs_ptr + k * RP + offs_r)
        dmat = offs_c[:, None] - offs_c[None, :]
        causal = dmat >= 0
        dmf = dmat.to(tl.float32)
        Du = tl.zeros((RP, PP), dtype=tl.float32)
        Dw = tl.zeros((RP, PP), dtype=tl.float32)
        dao_acc = tl.zeros((C, RP), dtype=tl.float32)
        dbo_acc = tl.zeros((C, RP), dtype=tl.float32)
        dic_acc = tl.zeros((C, RP), dtype=tl.float32)
        dis_acc = tl.zeros((C, RP), dtype=tl.float32)
        drc_acc = tl.zeros((RP,), dtype=tl.float32)
        drs_acc = tl.zeros((RP,), dtype=tl.float32)
        a1_acc = tl.zeros((RP,), dtype=tl.float32)
        a2_acc = tl.zeros((RP,), dtype=tl.float32)
        a3_acc = tl.zeros((RP,), dtype=tl.float32)
        a4_acc = tl.zeros((RP,), dtype=tl.float32)
        for it in range(0, NCHUNK):
            n = NCHUNK - 1 - it
            offs_t = n * C + offs_c
            tmask = offs_t < L
            base_g = b * sg_b + offs_t * sg_l + k * sg_k
            base_w = b * sw_b + offs_t * sw_l + k * sw_k
            dt_c = tl.load(dt_ptr + base_g, mask=tmask, other=0.0).to(tl.float32)
            vmask = tmask[:, None] & pmask[None, :]
            gmask = tmask[:, None] & rmask[None, :]
            gm_off = base_w[:, None] + offs_r[None, :] * sw_r
            wm = tl.load(w_ptr + gm_off, mask=gmask, other=0.0).to(tl.float32)
            gm = tl.load(g_ptr + gm_off, mask=gmask, other=0.0).to(tl.float32)
            v_off = b * sv_b + offs_t[:, None] * sv_l + k * sv_k + offs_p[None, :] * sv_p
            v_c = tl.load(v_ptr + v_off, mask=vmask, other=0.0).to(tl.float32)
            dy_c = tl.load(dy_ptr + v_off, mask=vmask, other=0.0).to(tl.float32)
            h_off = pid * NCHUNK * 2 * RP * PP + n * 2 * RP * PP + offs_r[:, None] * PP + offs_p[None, :]
            hu = tl.load(h_ptr + h_off)
            hw = tl.load(h_ptr + h_off + RP * PP)
            if PM_DT:
                dt_m = tl.load(dt_ptr + gm_off, mask=gmask, other=0.0).to(tl.float32)
                dq_m = tl.cumsum(dt_m, axis=0)
                dl_m = tl.sum(dt_m, axis=0)
                edq_m = tl.exp(-dq_m)
                ein_m = tl.exp(dq_m - dl_m[None, :])
                edl_m = tl.exp(-dl_m)
                aoG = ao * gm
                boG = bo * gm
                dyh = dy_c
                dS = tl.dot(dyh, tl.trans(v_c), input_precision=DOT_PREC)
                s_mat = tl.zeros((C, C), dtype=tl.float32)
                dg_intra = tl.zeros((C, RP), dtype=tl.float32)
                dw_intra = tl.zeros((C, RP), dtype=tl.float32)
                ddq_m = tl.zeros((C, RP), dtype=tl.float32)
                for i in range(0, R):
                    t1 = tl.load(tc_ptr + k * C * RP + dmat * RP + i, mask=causal, other=0.0)
                    t2 = tl.load(ts_ptr + k * C * RP + dmat * RP + i, mask=causal, other=0.0)
                    cc_i = tl.load(cc_ptr + k * R + i)
                    cs_i = tl.load(cs_ptr + k * R + i)
                    aog = cc_i * t1 - cs_i * t2
                    sel = offs_r[None, :] == i
                    g_i = tl.sum(tl.where(sel, gm, 0.0), axis=1)
                    w_i = tl.sum(tl.where(sel, wm, 0.0), axis=1)
                    dq_i = tl.sum(tl.where(sel, dq_m, 0.0), axis=1)
                    em_i = tl.exp(tl.where(causal, dq_i[None, :] - dq_i[:, None], -1e+30))
                    gw = g_i[:, None] * w_i[None, :]
                    smat_i = aog * gw * em_i
                    s_mat += smat_i
                    Zi = dS * em_i * gw
                    a1 = tl.sum(tl.sum(Zi * t1, axis=1), axis=0)
                    a2 = tl.sum(tl.sum(Zi * t2, axis=1), axis=0)
                    a3 = tl.sum(tl.sum(Zi * dmf * t1, axis=1), axis=0)
                    a4 = tl.sum(tl.sum(Zi * dmf * t2, axis=1), axis=0)
                    a1_acc += tl.where(offs_r == i, a1, 0.0)
                    a2_acc += tl.where(offs_r == i, a2, 0.0)
                    a3_acc += tl.where(offs_r == i, a3, 0.0)
                    a4_acc += tl.where(offs_r == i, a4, 0.0)
                    Za = dS * em_i * aog
                    dg_i = tl.sum(Za * w_i[None, :], axis=1)
                    dw_i = tl.sum(Za * g_i[:, None], axis=0)
                    dg_intra += tl.where(offs_r[None, :] == i, dg_i[:, None], 0.0)
                    dw_intra += tl.where(offs_r[None, :] == i, dw_i[:, None], 0.0)
                    W_i = smat_i * dS
                    col_i = tl.sum(W_i, axis=0)
                    row_i = tl.sum(W_i, axis=1)
                    ddq_m += tl.where(offs_r[None, :] == i, (col_i - row_i)[:, None], 0.0)
                icWE = ic * wm * ein_m
                isWE = is_ * wm * ein_m
                dV2 = tl.dot(icWE, Du, input_precision=DOT_PREC) + tl.dot(isWE, Dw, input_precision=DOT_PREC)
                VU = tl.dot(v_c, tl.trans(Du), input_precision=DOT_PREC)
                VW = tl.dot(v_c, tl.trans(Dw), input_precision=DOT_PREC)
                EU = tl.dot(dyh, tl.trans(hu), input_precision=DOT_PREC)
                EW = tl.dot(dyh, tl.trans(hw), input_precision=DOT_PREC)
                dg_c = ao * edq_m * EU + bo * edq_m * EW + dg_intra
                dw_c = ic * ein_m * VU + is_ * ein_m * VW + dw_intra
                tl.store(dg_ptr + gm_off, dg_c, mask=gmask)
                tl.store(dw_ptr + gm_off, dw_c, mask=gmask)
                dao_acc += gm * edq_m * EU
                dbo_acc += gm * edq_m * EW
                dic_acc += wm * ein_m * VU
                dis_acc += wm * ein_m * VW
                dv_c = tl.dot(tl.trans(s_mat), dyh, input_precision=DOT_PREC) + dV2
                tl.store(dv_ptr + v_off, dv_c, mask=vmask)
                read_t = aoG * edq_m * EU + boG * edq_m * EW
                write_s = icWE * VU + isWE * VW
                ddq_m += write_s - read_t
                su_u = tl.sum(hu * Du, axis=1)
                sw_w = tl.sum(hw * Dw, axis=1)
                su_w = tl.sum(hu * Dw, axis=1)
                sw_u = tl.sum(hw * Du, axis=1)
                ddl_m = -edl_m * (rc * (su_u + sw_w) + rs * (su_w - sw_u)) - tl.sum(write_s, axis=0)
                ddq_m += tl.where(offs_c[:, None] == C - 1, ddl_m[None, :], 0.0)
                tot_m = tl.sum(ddq_m, axis=0)
                ddt_m = tot_m[None, :] - tl.cumsum(ddq_m, axis=0) + ddq_m
                tl.store(ddt_ptr + gm_off, ddt_m, mask=gmask)
                drc_acc += edl_m * (su_u + sw_w)
                drs_acc += edl_m * (su_w - sw_u)
                du_new = edl_m[:, None] * (rc[:, None] * Du + rs[:, None] * Dw) + tl.dot(tl.trans(aoG * edq_m), dyh, input_precision=DOT_PREC)
                dw_new = edl_m[:, None] * (-rs[:, None] * Du + rc[:, None] * Dw) + tl.dot(tl.trans(boG * edq_m), dyh, input_precision=DOT_PREC)
                Du = du_new
                Dw = dw_new
            else:
                dq = tl.cumsum(dt_c, axis=0)
                d_last = tl.sum(dt_c, axis=0)
                edq = tl.exp(-dq)
                ein_f = tl.exp(dq - d_last)
                e_mat = tl.exp(tl.where(causal, dq[None, :] - dq[:, None], -1e+30))
                aoG = ao * gm
                boG = bo * gm
                y2 = (tl.dot(aoG, hu, input_precision=DOT_PREC) + tl.dot(boG, hw, input_precision=DOT_PREC)) * edq[:, None]
                dyh = dy_c
                eddy = dyh * edq[:, None]
                dS = tl.dot(dyh, tl.trans(v_c), input_precision=DOT_PREC)
                Z = dS * e_mat
                M = tl.zeros((C, C), dtype=tl.float32)
                dg_intra = tl.zeros((C, RP), dtype=tl.float32)
                dw_intra = tl.zeros((C, RP), dtype=tl.float32)
                for i in range(0, R):
                    t1 = tl.load(tc_ptr + k * C * RP + dmat * RP + i, mask=causal, other=0.0)
                    t2 = tl.load(ts_ptr + k * C * RP + dmat * RP + i, mask=causal, other=0.0)
                    cc_i = tl.load(cc_ptr + k * R + i)
                    cs_i = tl.load(cs_ptr + k * R + i)
                    aog = cc_i * t1 - cs_i * t2
                    g_i = tl.load(g_ptr + base_w + i * sw_r, mask=tmask, other=0.0).to(tl.float32)
                    w_i = tl.load(w_ptr + base_w + i * sw_r, mask=tmask, other=0.0).to(tl.float32)
                    gw = g_i[:, None] * w_i[None, :]
                    M += aog * gw
                    Zi = Z * gw
                    a1 = tl.sum(tl.sum(Zi * t1, axis=1), axis=0)
                    a2 = tl.sum(tl.sum(Zi * t2, axis=1), axis=0)
                    a3 = tl.sum(tl.sum(Zi * dmf * t1, axis=1), axis=0)
                    a4 = tl.sum(tl.sum(Zi * dmf * t2, axis=1), axis=0)
                    a1_acc += tl.where(offs_r == i, a1, 0.0)
                    a2_acc += tl.where(offs_r == i, a2, 0.0)
                    a3_acc += tl.where(offs_r == i, a3, 0.0)
                    a4_acc += tl.where(offs_r == i, a4, 0.0)
                    Za = Z * aog
                    dg_i = tl.sum(Za * w_i[None, :], axis=1)
                    dw_i = tl.sum(Za * g_i[:, None], axis=0)
                    dg_intra += tl.where(offs_r[None, :] == i, dg_i[:, None], 0.0)
                    dw_intra += tl.where(offs_r[None, :] == i, dw_i[:, None], 0.0)
                s_mat = M * e_mat
                V2 = v_c * ein_f[:, None]
                icW = ic * wm
                isW = is_ * wm
                dV2 = tl.dot(icW, Du, input_precision=DOT_PREC) + tl.dot(isW, Dw, input_precision=DOT_PREC)
                VU = tl.dot(V2, tl.trans(Du), input_precision=DOT_PREC)
                VW = tl.dot(V2, tl.trans(Dw), input_precision=DOT_PREC)
                EU = tl.dot(eddy, tl.trans(hu), input_precision=DOT_PREC)
                EW = tl.dot(eddy, tl.trans(hw), input_precision=DOT_PREC)
                dg_c = ao * EU + bo * EW + dg_intra
                dw_c = ic * VU + is_ * VW + dw_intra
                tl.store(dg_ptr + gm_off, dg_c, mask=gmask)
                tl.store(dw_ptr + gm_off, dw_c, mask=gmask)
                dao_acc += gm * EU
                dbo_acc += gm * EW
                dic_acc += wm * VU
                dis_acc += wm * VW
                dv_c = tl.dot(tl.trans(s_mat), dyh, input_precision=DOT_PREC) + ein_f[:, None] * dV2
                tl.store(dv_ptr + v_off, dv_c, mask=vmask)
                w_mat = s_mat * dS
                ein = tl.sum(V2 * dV2, axis=1)
                ddq = tl.sum(w_mat, axis=0) - tl.sum(w_mat, axis=1) - tl.sum(y2 * dyh, axis=1) + ein
                edl = tl.exp(-d_last)
                su_u = tl.sum(hu * Du, axis=1)
                sw_w = tl.sum(hw * Dw, axis=1)
                su_w = tl.sum(hu * Dw, axis=1)
                sw_u = tl.sum(hw * Du, axis=1)
                ddl = -edl * tl.sum(rc * (su_u + sw_w) + rs * (su_w - sw_u), axis=0) - tl.sum(ein, axis=0)
                ddq += tl.where(offs_c == C - 1, ddl, 0.0)
                tot = tl.sum(ddq, axis=0)
                ddt_c = tot - tl.cumsum(ddq, axis=0) + ddq
                tl.store(ddt_ptr + base_g, ddt_c, mask=tmask)
                drc_acc += edl * (su_u + sw_w)
                drs_acc += edl * (su_w - sw_u)
                du_new = edl * (rc[:, None] * Du + rs[:, None] * Dw) + tl.dot(tl.trans(aoG), eddy, input_precision=DOT_PREC)
                dw_new = edl * (-rs[:, None] * Du + rc[:, None] * Dw) + tl.dot(tl.trans(boG), eddy, input_precision=DOT_PREC)
                Du = du_new
                Dw = dw_new
        p_off = pid * C * RP + offs_c[:, None] * RP + offs_r[None, :]
        tl.store(pao_ptr + p_off, dao_acc)
        tl.store(pbo_ptr + p_off, dbo_acc)
        tl.store(pic_ptr + p_off, dic_acc)
        tl.store(pis_ptr + p_off, dis_acc)
        tl.store(prc_ptr + pid * RP + offs_r, drc_acc)
        tl.store(prs_ptr + pid * RP + offs_r, drs_acc)
        tl.store(pa1_ptr + pid * RP + offs_r, a1_acc)
        tl.store(pa2_ptr + pid * RP + offs_r, a2_acc)
        tl.store(pa3_ptr + pid * RP + offs_r, a3_acc)
        tl.store(pa4_ptr + pid * RP + offs_r, a4_acc)

def _build_tables_diff(rho, theta, c_cos, c_sin, C):
    dev = rho.device
    tau = torch.arange(C, device=dev, dtype=torch.float64)
    ang = theta.unsqueeze(-1) * tau
    mag = rho.unsqueeze(-1) ** tau
    ca, sa = (torch.cos(ang), torch.sin(ang))
    cc, cs = (c_cos.unsqueeze(-1), c_sin.unsqueeze(-1))
    Ao = (mag * (cc * ca - cs * sa)).permute(0, 2, 1)
    Bo = (-mag * (cc * sa + cs * ca)).permute(0, 2, 1)
    ftab = ((cc * ca - cs * sa) * mag).sum(1)
    lag = C - tau
    ang_i = theta.unsqueeze(-1) * lag
    mag_i = rho.unsqueeze(-1) ** lag
    Ic = (mag_i * torch.cos(ang_i)).permute(0, 2, 1)
    Is = (mag_i * torch.sin(ang_i)).permute(0, 2, 1)
    rhoC = rho ** C
    rc = rhoC * torch.cos(theta * C)
    rs = rhoC * torch.sin(theta * C)
    return (ftab, Ao, Bo, Ic, Is, rc, rs)

def _diag_reduce(x_sum, C):
    K = x_sum.shape[0]
    dev = x_sum.device
    j = torch.arange(C, device=dev)
    tau = torch.arange(C, device=dev)
    t_idx = tau.view(C, 1) + j.view(1, C)
    valid = t_idx < C
    flat = (t_idx.clamp(max=C - 1) * C + j.view(1, C)).reshape(-1)
    vals = x_sum.reshape(K, C * C)[:, flat].view(K, C, C)
    return (vals * valid.view(1, C, C)).sum(-1)

class MsSsdFn(torch.autograd.Function):

    @staticmethod
    def forward(ctx, v, w, g_r, dt, rho, theta, c_cos, c_sin, chunk_size, dot_precision):
        tables = ms_ssd_build_tables_fused(rho, theta, c_cos, c_sin, chunk_size, v.device)
        y, h_blocks = ms_ssd_forward(v, w, g_r, dt, rho, theta, c_cos, c_sin, chunk=chunk_size, dot_precision=dot_precision, tables=tables, store_states=True)
        ctx.n_hblocks = len(h_blocks)
        ctx.save_for_backward(v, w, g_r, dt, rho, theta, c_cos, c_sin, *h_blocks, *tables)
        ctx.chunk = chunk_size
        ctx.prec = dot_precision
        ctx.per_mode = w.dim() == 4
        return y

    @staticmethod
    def backward(ctx, dy):
        if ctx.per_mode and os.environ.get('MS_SSD_BWD_BAND', '0') == '1':
            from ms_ssd_bwd_band import msssd_backward_band
            return msssd_backward_band(ctx, dy)
        nhb = ctx.n_hblocks
        saved = ctx.saved_tensors
        v, w, g_r, dt, rho, theta, c_cos, c_sin = saved[:8]
        h_blocks = saved[8:8 + nhb]
        ftab, Ao, Bo, Ic, Is, rc, rs, Tc, Ts = saved[8 + nhb:]
        C = ctx.chunk
        B, L, K, P = v.shape
        r = rho.shape[1]
        per_mode = ctx.per_mode
        per_mode_dt = dt.dim() == 4
        RP = max(16, _next_pow2(r))
        dev = v.device
        nchunk = (L + C - 1) // C
        v_c = v.contiguous()
        w_c = w.contiguous()
        g_c = g_r.contiguous()
        dt_c = dt.contiguous()
        dy_c = dy.contiguous()
        cc_f = c_cos.detach().float().contiguous()
        cs_f = c_sin.detach().float().contiguous()
        f32 = dict(device=dev, dtype=torch.float32)
        gshape = (B, L, K, r) if per_mode else (B, L, K)
        dv = torch.empty(B, L, K, P, **f32)
        dw = torch.zeros(*gshape, **f32)
        dg = torch.zeros(*gshape, **f32)
        dtshape = (B, L, K, r) if per_mode_dt else (B, L, K)
        ddt = torch.zeros(*dtshape, **f32)
        dAo = torch.zeros(K, C, RP, **f32)
        dBo = torch.zeros(K, C, RP, **f32)
        dIc = torch.zeros(K, C, RP, **f32)
        dIs = torch.zeros(K, C, RP, **f32)
        drc = torch.zeros(K, RP, **f32)
        drs = torch.zeros(K, RP, **f32)
        dftab = torch.zeros(K, C, **f32)
        A_acc = [torch.zeros(K, RP, **f32) for _ in range(4)]
        for bi, p0 in enumerate(range(0, P, PBLK)):
            pb = min(PBLK, P - p0)
            PPb = max(16, _next_pow2(pb))
            sl = slice(p0, p0 + pb)
            vb = v_c[..., sl]
            dyb = dy_c[..., sl]
            dvb = dv[..., sl]
            pao = torch.empty(B * K, C, RP, **f32)
            pbo = torch.empty(B * K, C, RP, **f32)
            pic = torch.empty(B * K, C, RP, **f32)
            pis = torch.empty(B * K, C, RP, **f32)
            prc = torch.empty(B * K, RP, **f32)
            prs = torch.empty(B * K, RP, **f32)
            dwb = torch.empty(*gshape, **f32)
            dgb = torch.empty(*gshape, **f32)
            ddtb = torch.empty(*dtshape, **f32)
            if per_mode:
                pa = [torch.empty(B * K, RP, **f32) for _ in range(4)]
                _ms_ssd_bwd_pm_kernel[B * K,](vb, w_c, g_c, dt_c, dyb, h_blocks[bi], dvb, dwb, dgb, ddtb, Ao, Bo, Ic, Is, rc, rs, Tc, Ts, cc_f, cs_f, pao, pbo, pic, pis, prc, prs, *pa, K, L, vb.stride(0), vb.stride(1), vb.stride(2), vb.stride(3), 0 if per_mode_dt else dt_c.stride(0), 0 if per_mode_dt else dt_c.stride(1), 0 if per_mode_dt else dt_c.stride(2), w_c.stride(0), w_c.stride(1), w_c.stride(2), w_c.stride(3), pb, r, nchunk, C=C, PP=PPb, RP=RP, DOT_PREC=ctx.prec, PM_DT=per_mode_dt, num_warps=int(os.environ.get('MS_SSD_BW_WARPS', 8)), num_stages=int(os.environ.get('MS_SSD_BW_STAGES', 1 if torch.cuda.get_device_capability()[0] >= 9 else 2)))
                for acc, part in zip(A_acc, pa):
                    acc += part.view(B, K, RP).sum(0)
            else:
                px = torch.empty(B * K, C, C, **f32)
                _ms_ssd_bwd_kernel[B * K,](vb, w_c, g_c, dt_c, dyb, h_blocks[bi], dvb, dwb, dgb, ddtb, ftab, Ao, Bo, Ic, Is, rc, rs, px, pao, pbo, pic, pis, prc, prs, K, L, vb.stride(0), vb.stride(1), vb.stride(2), vb.stride(3), w_c.stride(0), w_c.stride(1), w_c.stride(2), pb, nchunk, C=C, PP=PPb, RP=RP, DOT_PREC=ctx.prec, num_warps=8, num_stages=1)
                dftab += _diag_reduce(px.view(B, K, C, C).sum(0), C)
            dw += dwb
            dg += dgb
            ddt += ddtb
            dAo += pao.view(B, K, C, RP).sum(0)
            dBo += pbo.view(B, K, C, RP).sum(0)
            dIc += pic.view(B, K, C, RP).sum(0)
            dIs += pis.view(B, K, C, RP).sum(0)
            drc += prc.view(B, K, RP).sum(0)
            drs += prs.view(B, K, RP).sum(0)
        dAo = dAo[:, :, :r]
        dBo = dBo[:, :, :r]
        dIc = dIc[:, :, :r]
        dIs = dIs[:, :, :r]
        drc = drc[:, :r]
        drs = drs[:, :r]
        with torch.enable_grad():
            p64 = [p.detach().double().requires_grad_(True) for p in (rho, theta, c_cos, c_sin)]
            tabs64 = _build_tables_diff(*p64, C)
            grads = torch.autograd.grad(tabs64, p64, grad_outputs=[t.double() for t in (dftab, dAo, dBo, dIc, dIs, drc, drs)])
        drho, dtheta, dcc, dcs = (g.to(p.dtype) for g, p in zip(grads, (rho, theta, c_cos, c_sin)))
        if per_mode:
            A1, A2, A3, A4 = (t[:, :r] for t in A_acc)
            ccp = c_cos.detach().float()
            csp = c_sin.detach().float()
            dcc = dcc + A1.to(dcc.dtype)
            dcs = dcs - A2.to(dcs.dtype)
            dtheta = dtheta + (-ccp * A4 - csp * A3).to(dtheta.dtype)
            drho = drho + ((ccp * A3 - csp * A4) / rho.detach().float()).to(drho.dtype)
        return (dv.to(v.dtype), dw.to(w.dtype), dg.to(g_r.dtype), ddt.to(dt.dtype), drho, dtheta, dcc, dcs, None, None)

def ms_ssd(v, w, g_r, dt, rho, theta, c_cos, c_sin, chunk_size=64, dot_precision='ieee'):
    return MsSsdFn.apply(v, w, g_r, dt, rho, theta, c_cos, c_sin, chunk_size, dot_precision)
