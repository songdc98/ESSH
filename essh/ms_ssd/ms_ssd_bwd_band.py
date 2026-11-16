from __future__ import annotations
import math
import os
import torch
from ms_ssd_fwd import HAS_TRITON, PBLK, _next_pow2
_F32_MAX = 3.4028235e+38
_F32_TINY = 1.1754944e-38

def band_e_safe(eps: float) -> float:
    return min(math.log(_F32_MAX) - math.log(1.0 / eps), -math.log(_F32_TINY) + math.log(eps))

def band_eps() -> float:
    return float(os.environ.get('MS_SSD_BAND_EPS', '2e-3'))

def build_band_factors(rho, theta, C, RP, dmax, eps):
    dev = rho.device
    K, r = rho.shape
    rho64 = rho.detach().to(torch.float64).clamp(1e-300, 1.0)
    th64 = theta.detach().to(torch.float64)
    lnr = torch.log(rho64)
    rng = (C - 1) * -lnr + dmax.to(torch.float64)
    safe = rng <= 2.0 * band_e_safe(eps)
    sf = safe.to(torch.float64).unsqueeze(-1)
    t = torch.arange(C, device=dev, dtype=torch.float64)
    mm = 0.5 * (C - 1)
    ang = th64.unsqueeze(-1) * t
    ca, sa = (torch.cos(ang), torch.sin(ang))
    ex_t = (t - mm) * lnr.unsqueeze(-1) * sf
    ex_s = (mm - t) * lnr.unsqueeze(-1) * sf
    pw_t = torch.exp(ex_t)
    pw_s = torch.exp(ex_s)
    Uc = (pw_t * ca * sf).permute(0, 2, 1)
    Us = (pw_t * sa * sf).permute(0, 2, 1)
    Vc = (pw_s * ca * sf).permute(0, 2, 1)
    Vs = (pw_s * sa * sf).permute(0, 2, 1)

    def pad(x):
        if x.shape[-1] != RP:
            z = torch.zeros(*x.shape[:-1], RP - x.shape[-1], device=dev, dtype=x.dtype)
            x = torch.cat([x, z], dim=-1)
        return x.float().contiguous()
    safe_i = torch.ones(K, RP, device=dev, dtype=torch.int32)
    safe_i[:, :r] = safe.to(torch.int32)
    nuf = (RP - safe_i.sum(1)).to(torch.int32).contiguous()
    return (pad(Uc), pad(Us), pad(Vc), pad(Vs), safe_i.contiguous(), nuf)
if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _band_factor_builder_kernel(rho_ptr, th_ptr, dmax_ptr, uc_ptr, us_ptr, vc_ptr, vs_ptr, safe_ptr, nuf_ptr, r, ESAFE2, C: tl.constexpr, RP: tl.constexpr):
        k = tl.program_id(0)
        offs_c = tl.arange(0, C)
        offs_r = tl.arange(0, RP)
        rmask = offs_r < r
        rho = tl.load(rho_ptr + k * r + offs_r, mask=rmask, other=1.0).to(tl.float64)
        th = tl.load(th_ptr + k * r + offs_r, mask=rmask, other=0.0).to(tl.float64)
        dmax = tl.load(dmax_ptr + k * r + offs_r, mask=rmask, other=0.0).to(tl.float64)
        rho = tl.minimum(tl.maximum(rho, 1e-300), 1.0)
        lnr = tl.log(rho)
        rng = (C - 1) * -lnr + dmax
        safe = (rng <= ESAFE2) & rmask
        sf = tl.where(safe, 1.0, 0.0).to(tl.float64)
        t = offs_c.to(tl.float64)
        mm = 0.5 * (C - 1)
        ang = t[:, None] * th[None, :]
        ca = tl.cos(ang)
        sa = tl.sin(ang)
        ex_t = (t[:, None] - mm) * lnr[None, :] * sf[None, :]
        ex_s = (mm - t[:, None]) * lnr[None, :] * sf[None, :]
        pw_t = tl.exp(ex_t)
        pw_s = tl.exp(ex_s)
        tab_off = k * C * RP + offs_c[:, None] * RP + offs_r[None, :]
        tl.store(uc_ptr + tab_off, (pw_t * ca * sf[None, :]).to(tl.float32))
        tl.store(us_ptr + tab_off, (pw_t * sa * sf[None, :]).to(tl.float32))
        tl.store(vc_ptr + tab_off, (pw_s * ca * sf[None, :]).to(tl.float32))
        tl.store(vs_ptr + tab_off, (pw_s * sa * sf[None, :]).to(tl.float32))
        safe_i = tl.where(safe | (offs_r >= r), 1, 0)
        tl.store(safe_ptr + k * RP + offs_r, safe_i.to(tl.int32))
        nuf = tl.sum(tl.where(safe_i == 0, 1, 0), axis=0)
        tl.store(nuf_ptr + k, nuf.to(tl.int32))

    @triton.jit
    def _band_param_chain_kernel(rho_ptr, th_ptr, cc_ptr, cs_ptr, gao_ptr, gbo_ptr, gic_ptr, gis_ptr, grc_ptr, grs_ptr, drho_ptr, dth_ptr, dcc_ptr, dcs_ptr, r, C: tl.constexpr, RP: tl.constexpr):
        k = tl.program_id(0)
        offs_c = tl.arange(0, C)
        offs_r = tl.arange(0, RP)
        rmask = offs_r < r
        rho = tl.load(rho_ptr + k * r + offs_r, mask=rmask, other=1.0).to(tl.float64)
        th = tl.load(th_ptr + k * r + offs_r, mask=rmask, other=0.0).to(tl.float64)
        cc = tl.load(cc_ptr + k * r + offs_r, mask=rmask, other=0.0).to(tl.float64)
        cs = tl.load(cs_ptr + k * r + offs_r, mask=rmask, other=0.0).to(tl.float64)
        rho = tl.minimum(tl.maximum(rho, 1e-300), 1.0)
        lnr = tl.log(rho)
        tab_off = k * C * RP + offs_c[:, None] * RP + offs_r[None, :]
        gao = tl.load(gao_ptr + tab_off).to(tl.float64)
        gbo = tl.load(gbo_ptr + tab_off).to(tl.float64)
        gic = tl.load(gic_ptr + tab_off).to(tl.float64)
        gis = tl.load(gis_ptr + tab_off).to(tl.float64)
        grc = tl.load(grc_ptr + k * RP + offs_r).to(tl.float64)
        grs = tl.load(grs_ptr + k * RP + offs_r).to(tl.float64)
        tau = offs_c.to(tl.float64)
        ang = tau[:, None] * th[None, :]
        ca = tl.cos(ang)
        sa = tl.sin(ang)
        mag = tl.exp(tau[:, None] * lnr[None, :])
        magm1 = tl.where(tau[:, None] > 0, tl.exp((tau[:, None] - 1.0) * lnr[None, :]), 0.0)
        lag = (C - offs_c).to(tl.float64)
        angl = lag[:, None] * th[None, :]
        cal = tl.cos(angl)
        sal = tl.sin(angl)
        magl = tl.exp(lag[:, None] * lnr[None, :])
        maglm1 = tl.exp((lag[:, None] - 1.0) * lnr[None, :])
        Cf = C * 1.0
        angC = Cf * th
        cC = tl.cos(angC)
        sC = tl.sin(angC)
        rhoC = tl.exp(Cf * lnr)
        rhoCm1 = tl.exp((Cf - 1.0) * lnr)
        dcc = tl.sum(mag * (gao * ca - gbo * sa), axis=0)
        dcs = tl.sum(mag * (-gao * sa - gbo * ca), axis=0)
        dth = tl.sum(mag * tau[:, None] * (gao * (-cc[None, :] * sa - cs[None, :] * ca) - gbo * (cc[None, :] * ca - cs[None, :] * sa)), axis=0) + tl.sum(magl * lag[:, None] * (-gic * sal + gis * cal), axis=0) + Cf * rhoC * (-grc * sC + grs * cC)
        drho = tl.sum(tau[:, None] * magm1 * (gao * (cc[None, :] * ca - cs[None, :] * sa) - gbo * (cc[None, :] * sa + cs[None, :] * ca)), axis=0) + tl.sum(lag[:, None] * maglm1 * (gic * cal + gis * sal), axis=0) + Cf * rhoCm1 * (grc * cC + grs * sC)
        tl.store(drho_ptr + k * r + offs_r, drho.to(tl.float32), mask=rmask)
        tl.store(dth_ptr + k * r + offs_r, dth.to(tl.float32), mask=rmask)
        tl.store(dcc_ptr + k * r + offs_r, dcc.to(tl.float32), mask=rmask)
        tl.store(dcs_ptr + k * r + offs_r, dcs.to(tl.float32), mask=rmask)

    @triton.jit
    def _ms_ssd_bwd_adj_scan_kernel(g_ptr, dt_ptr, dy_ptr, dadj_ptr, ao_ptr, bo_ptr, rc_ptr, rs_ptr, K, L, sv_b, sv_l, sv_k, sv_p, sg_b, sg_l, sg_k, sw_b, sw_l, sw_k, sw_r, P, R, NCHUNK, C: tl.constexpr, PP: tl.constexpr, RP: tl.constexpr, DOT_PREC: tl.constexpr, PM_DT: tl.constexpr=False):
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
        rc = tl.load(rc_ptr + k * RP + offs_r)
        rs = tl.load(rs_ptr + k * RP + offs_r)
        Du = tl.zeros((RP, PP), dtype=tl.float32)
        Dw = tl.zeros((RP, PP), dtype=tl.float32)
        for it in range(0, NCHUNK):
            n = NCHUNK - 1 - it
            offs_t = n * C + offs_c
            tmask = offs_t < L
            base_g = b * sg_b + offs_t * sg_l + k * sg_k
            base_w = b * sw_b + offs_t * sw_l + k * sw_k
            vmask = tmask[:, None] & pmask[None, :]
            gmask = tmask[:, None] & rmask[None, :]
            gm_off = base_w[:, None] + offs_r[None, :] * sw_r
            gm = tl.load(g_ptr + gm_off, mask=gmask, other=0.0).to(tl.float32)
            v_off = b * sv_b + offs_t[:, None] * sv_l + k * sv_k + offs_p[None, :] * sv_p
            dy_c = tl.load(dy_ptr + v_off, mask=vmask, other=0.0).to(tl.float32)
            d_off = pid * NCHUNK * 2 * RP * PP + n * 2 * RP * PP + offs_r[:, None] * PP + offs_p[None, :]
            tl.store(dadj_ptr + d_off, Du)
            tl.store(dadj_ptr + d_off + RP * PP, Dw)
            if PM_DT:
                dt_m = tl.load(dt_ptr + gm_off, mask=gmask, other=0.0).to(tl.float32)
                dq_m = tl.cumsum(dt_m, axis=0)
                edq_m = tl.exp(-dq_m)
                edl_m = tl.exp(-tl.sum(dt_m, axis=0))
                aoGe = ao * gm * edq_m
                boGe = bo * gm * edq_m
                du_new = edl_m[:, None] * (rc[:, None] * Du + rs[:, None] * Dw) + tl.dot(tl.trans(aoGe), dy_c, input_precision=DOT_PREC)
                dw_new = edl_m[:, None] * (-rs[:, None] * Du + rc[:, None] * Dw) + tl.dot(tl.trans(boGe), dy_c, input_precision=DOT_PREC)
            else:
                dt_c = tl.load(dt_ptr + base_g, mask=tmask, other=0.0).to(tl.float32)
                dq = tl.cumsum(dt_c, axis=0)
                edl = tl.exp(-tl.sum(dt_c, axis=0))
                eddy = dy_c * tl.exp(-dq)[:, None]
                du_new = edl * (rc[:, None] * Du + rs[:, None] * Dw) + tl.dot(tl.trans(ao * gm), eddy, input_precision=DOT_PREC)
                dw_new = edl * (-rs[:, None] * Du + rc[:, None] * Dw) + tl.dot(tl.trans(bo * gm), eddy, input_precision=DOT_PREC)
            Du = du_new
            Dw = dw_new

    @triton.jit
    def _ms_ssd_bwd_pm_band2_kernel(v_ptr, w_ptr, g_ptr, dt_ptr, dy_ptr, h_ptr, dadj_ptr, dv_ptr, dw_ptr, dg_ptr, ddt_ptr, ao_ptr, bo_ptr, ic_ptr, is_ptr, rc_ptr, rs_ptr, tc_ptr, ts_ptr, cc_ptr, cs_ptr, uc_ptr, us_ptr, vcb_ptr, vsb_ptr, safe_ptr, nuf_ptr, pao_ptr, pbo_ptr, pic_ptr, pis_ptr, prc_ptr, prs_ptr, pa1_ptr, pa2_ptr, pa3_ptr, pa4_ptr, K, L, sv_b, sv_l, sv_k, sv_p, sg_b, sg_l, sg_k, sw_b, sw_l, sw_k, sw_r, P, R, NCHUNK, E_CLAMP, C: tl.constexpr, PP: tl.constexpr, RP: tl.constexpr, DOT_PREC: tl.constexpr, PM_DT: tl.constexpr=False, HAS_LOOP: tl.constexpr=True):
        pid = tl.program_id(0)
        bk = pid // NCHUNK
        n = pid % NCHUNK
        b = bk // K
        k = bk % K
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
        uc = tl.load(uc_ptr + tab_off)
        us = tl.load(us_ptr + tab_off)
        vcb = tl.load(vcb_ptr + tab_off)
        vsb = tl.load(vsb_ptr + tab_off)
        ccv = tl.load(cc_ptr + k * R + offs_r, mask=rmask, other=0.0)
        csv = tl.load(cs_ptr + k * R + offs_r, mask=rmask, other=0.0)
        causal = offs_c[:, None] >= offs_c[None, :]
        sfv = offs_c.to(tl.float32)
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
        h_off = bk * NCHUNK * 2 * RP * PP + n * 2 * RP * PP + offs_r[:, None] * PP + offs_p[None, :]
        hu = tl.load(h_ptr + h_off)
        hw = tl.load(h_ptr + h_off + RP * PP)
        Du = tl.load(dadj_ptr + h_off)
        Dw = tl.load(dadj_ptr + h_off + RP * PP)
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
            zc = tl.dot(dyh, tl.trans(v_c), input_precision=DOT_PREC)
            zc = tl.where(causal, zc, 0.0)
            half = 0.5 * dl_m[None, :]
            et = tl.exp(tl.minimum(half - dq_m, E_CLAMP))
            es = tl.exp(tl.minimum(dq_m - half, E_CLAMP))
            fac = gm * et
            fa_c = fac * uc
            fa_s = fac * us
            fbw = wm * es
            fb_c = fbw * vcb
            fb_s = fbw * vsb
            fbb1 = ccv[None, :] * fb_c + csv[None, :] * fb_s
            fbb2 = ccv[None, :] * fb_s - csv[None, :] * fb_c
            s_mat = tl.dot(fa_c, tl.trans(fbb1), input_precision=DOT_PREC) + tl.dot(fa_s, tl.trans(fbb2), input_precision=DOT_PREC)
            s_mat = tl.where(causal, s_mat, 0.0)
            zs_c = tl.dot(zc, fb_c, input_precision=DOT_PREC)
            zs_s = tl.dot(zc, fb_s, input_precision=DOT_PREC)
            zt = tl.trans(zc)
            zt_c = tl.dot(zt, fa_c, input_precision=DOT_PREC)
            zt_s = tl.dot(zt, fa_s, input_precision=DOT_PREC)
            pcb = fa_c * zs_c + fa_s * zs_s
            psb = fa_s * zs_c - fa_c * zs_s
            a1_acc = tl.sum(pcb, axis=0)
            a2_acc = tl.sum(psb, axis=0)
            a3_acc = tl.sum(sfv[:, None] * pcb, axis=0) - tl.sum(sfv[:, None] * (fb_c * zt_c + fb_s * zt_s), axis=0)
            a4_acc = tl.sum(sfv[:, None] * psb, axis=0) - tl.sum(sfv[:, None] * (fb_c * zt_s - fb_s * zt_c), axis=0)
            zsb1 = ccv[None, :] * zs_c + csv[None, :] * zs_s
            zsb2 = ccv[None, :] * zs_s - csv[None, :] * zs_c
            dg_intra = et * (uc * zsb1 + us * zsb2)
            vb1 = ccv[None, :] * vcb + csv[None, :] * vsb
            vb2 = ccv[None, :] * vsb - csv[None, :] * vcb
            dw_intra = es * (vb1 * zt_c + vb2 * zt_s)
            ddq_m = wm * dw_intra - gm * dg_intra
            if HAS_LOOP:
                nuf = tl.load(nuf_ptr + k)
                if nuf > 0:
                    dmat = offs_c[:, None] - offs_c[None, :]
                    for i in range(0, R):
                        sfl = tl.load(safe_ptr + k * RP + i)
                        if sfl == 0:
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
                            Zi = zc * em_i * gw
                            dmf = dmat.to(tl.float32)
                            a1 = tl.sum(tl.sum(Zi * t1, axis=1), axis=0)
                            a2 = tl.sum(tl.sum(Zi * t2, axis=1), axis=0)
                            a3 = tl.sum(tl.sum(Zi * dmf * t1, axis=1), axis=0)
                            a4 = tl.sum(tl.sum(Zi * dmf * t2, axis=1), axis=0)
                            a1_acc += tl.where(offs_r == i, a1, 0.0)
                            a2_acc += tl.where(offs_r == i, a2, 0.0)
                            a3_acc += tl.where(offs_r == i, a3, 0.0)
                            a4_acc += tl.where(offs_r == i, a4, 0.0)
                            Za = zc * em_i * aog
                            dg_i = tl.sum(Za * w_i[None, :], axis=1)
                            dw_i = tl.sum(Za * g_i[:, None], axis=0)
                            dg_intra += tl.where(offs_r[None, :] == i, dg_i[:, None], 0.0)
                            dw_intra += tl.where(offs_r[None, :] == i, dw_i[:, None], 0.0)
                            W_i = smat_i * zc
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
            dao_acc = gm * edq_m * EU
            dbo_acc = gm * edq_m * EW
            dic_acc = wm * ein_m * VU
            dis_acc = wm * ein_m * VW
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
            drc_acc = edl_m * (su_u + sw_w)
            drs_acc = edl_m * (su_w - sw_u)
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
            fa_c = gm * uc
            fa_s = gm * us
            fb_c = wm * vcb
            fb_s = wm * vsb
            fbb1 = ccv[None, :] * fb_c + csv[None, :] * fb_s
            fbb2 = ccv[None, :] * fb_s - csv[None, :] * fb_c
            M = tl.dot(fa_c, tl.trans(fbb1), input_precision=DOT_PREC) + tl.dot(fa_s, tl.trans(fbb2), input_precision=DOT_PREC)
            M = tl.where(causal, M, 0.0)
            zs_c = tl.dot(Z, fb_c, input_precision=DOT_PREC)
            zs_s = tl.dot(Z, fb_s, input_precision=DOT_PREC)
            zt = tl.trans(Z)
            zt_c = tl.dot(zt, fa_c, input_precision=DOT_PREC)
            zt_s = tl.dot(zt, fa_s, input_precision=DOT_PREC)
            pcb = fa_c * zs_c + fa_s * zs_s
            psb = fa_s * zs_c - fa_c * zs_s
            a1_acc = tl.sum(pcb, axis=0)
            a2_acc = tl.sum(psb, axis=0)
            a3_acc = tl.sum(sfv[:, None] * pcb, axis=0) - tl.sum(sfv[:, None] * (fb_c * zt_c + fb_s * zt_s), axis=0)
            a4_acc = tl.sum(sfv[:, None] * psb, axis=0) - tl.sum(sfv[:, None] * (fb_c * zt_s - fb_s * zt_c), axis=0)
            zsb1 = ccv[None, :] * zs_c + csv[None, :] * zs_s
            zsb2 = ccv[None, :] * zs_s - csv[None, :] * zs_c
            dg_intra = uc * zsb1 + us * zsb2
            vb1 = ccv[None, :] * vcb + csv[None, :] * vsb
            vb2 = ccv[None, :] * vsb - csv[None, :] * vcb
            dw_intra = vb1 * zt_c + vb2 * zt_s
            if HAS_LOOP:
                nuf = tl.load(nuf_ptr + k)
                if nuf > 0:
                    dmat = offs_c[:, None] - offs_c[None, :]
                    for i in range(0, R):
                        sfl = tl.load(safe_ptr + k * RP + i)
                        if sfl == 0:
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
                            dmf = dmat.to(tl.float32)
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
            dao_acc = gm * EU
            dbo_acc = gm * EW
            dic_acc = wm * VU
            dis_acc = wm * VW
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
            drc_acc = edl * (su_u + sw_w)
            drs_acc = edl * (su_w - sw_u)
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

    @triton.jit
    def _ms_ssd_bwd_fixup_kernel(v_ptr, w_ptr, g_ptr, dt_ptr, dy_ptr, dv_ptr, dw_ptr, dg_ptr, ddt_ptr, tc_ptr, ts_ptr, cc_ptr, cs_ptr, safe_ptr, klist_ptr, pa1_ptr, pa2_ptr, pa3_ptr, pa4_ptr, K, L, sv_b, sv_l, sv_k, sv_p, sg_b, sg_l, sg_k, sw_b, sw_l, sw_k, sw_r, P, R, NCHUNK, KU, C: tl.constexpr, PP: tl.constexpr, RP: tl.constexpr, DOT_PREC: tl.constexpr, PM_DT: tl.constexpr=False):
        pid = tl.program_id(0)
        j = pid % KU
        nk = pid // KU
        n = nk % NCHUNK
        b = nk // NCHUNK
        k = tl.load(klist_ptr + j)
        offs_c = tl.arange(0, C)
        offs_p = tl.arange(0, PP)
        offs_r = tl.arange(0, RP)
        pmask = offs_p < P
        rmask = offs_r < R
        dmat = offs_c[:, None] - offs_c[None, :]
        causal = dmat >= 0
        offs_t = n * C + offs_c
        tmask = offs_t < L
        base_g = b * sg_b + offs_t * sg_l + k * sg_k
        base_w = b * sw_b + offs_t * sw_l + k * sw_k
        vmask = tmask[:, None] & pmask[None, :]
        gmask = tmask[:, None] & rmask[None, :]
        gm_off = base_w[:, None] + offs_r[None, :] * sw_r
        v_off = b * sv_b + offs_t[:, None] * sv_l + k * sv_k + offs_p[None, :] * sv_p
        v_c = tl.load(v_ptr + v_off, mask=vmask, other=0.0).to(tl.float32)
        dy_c = tl.load(dy_ptr + v_off, mask=vmask, other=0.0).to(tl.float32)
        s_del = tl.zeros((C, C), dtype=tl.float32)
        dg_del = tl.zeros((C, RP), dtype=tl.float32)
        dw_del = tl.zeros((C, RP), dtype=tl.float32)
        a1_acc = tl.zeros((RP,), dtype=tl.float32)
        a2_acc = tl.zeros((RP,), dtype=tl.float32)
        a3_acc = tl.zeros((RP,), dtype=tl.float32)
        a4_acc = tl.zeros((RP,), dtype=tl.float32)
        dmf = dmat.to(tl.float32)
        if PM_DT:
            wm = tl.load(w_ptr + gm_off, mask=gmask, other=0.0).to(tl.float32)
            gm = tl.load(g_ptr + gm_off, mask=gmask, other=0.0).to(tl.float32)
            dt_m = tl.load(dt_ptr + gm_off, mask=gmask, other=0.0).to(tl.float32)
            dq_m = tl.cumsum(dt_m, axis=0)
            zc = tl.dot(dy_c, tl.trans(v_c), input_precision=DOT_PREC)
            zc = tl.where(causal, zc, 0.0)
            ddq_del = tl.zeros((C, RP), dtype=tl.float32)
            for i in range(0, R):
                sfl = tl.load(safe_ptr + k * RP + i)
                if sfl == 0:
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
                    s_del += smat_i
                    Zi = zc * em_i * gw
                    a1 = tl.sum(tl.sum(Zi * t1, axis=1), axis=0)
                    a2 = tl.sum(tl.sum(Zi * t2, axis=1), axis=0)
                    a3 = tl.sum(tl.sum(Zi * dmf * t1, axis=1), axis=0)
                    a4 = tl.sum(tl.sum(Zi * dmf * t2, axis=1), axis=0)
                    a1_acc += tl.where(offs_r == i, a1, 0.0)
                    a2_acc += tl.where(offs_r == i, a2, 0.0)
                    a3_acc += tl.where(offs_r == i, a3, 0.0)
                    a4_acc += tl.where(offs_r == i, a4, 0.0)
                    Za = zc * em_i * aog
                    dg_i = tl.sum(Za * w_i[None, :], axis=1)
                    dw_i = tl.sum(Za * g_i[:, None], axis=0)
                    dg_del += tl.where(offs_r[None, :] == i, dg_i[:, None], 0.0)
                    dw_del += tl.where(offs_r[None, :] == i, dw_i[:, None], 0.0)
                    W_i = smat_i * zc
                    col_i = tl.sum(W_i, axis=0)
                    row_i = tl.sum(W_i, axis=1)
                    ddq_del += tl.where(offs_r[None, :] == i, (col_i - row_i)[:, None], 0.0)
            tot_d = tl.sum(ddq_del, axis=0)
            ddt_del = tot_d[None, :] - tl.cumsum(ddq_del, axis=0) + ddq_del
            ddt_old = tl.load(ddt_ptr + gm_off, mask=gmask, other=0.0)
            tl.store(ddt_ptr + gm_off, ddt_old + ddt_del, mask=gmask)
        else:
            dt_c = tl.load(dt_ptr + base_g, mask=tmask, other=0.0).to(tl.float32)
            dq = tl.cumsum(dt_c, axis=0)
            e_mat = tl.exp(tl.where(causal, dq[None, :] - dq[:, None], -1e+30))
            dS = tl.dot(dy_c, tl.trans(v_c), input_precision=DOT_PREC)
            Z = dS * e_mat
            M_del = tl.zeros((C, C), dtype=tl.float32)
            for i in range(0, R):
                sfl = tl.load(safe_ptr + k * RP + i)
                if sfl == 0:
                    t1 = tl.load(tc_ptr + k * C * RP + dmat * RP + i, mask=causal, other=0.0)
                    t2 = tl.load(ts_ptr + k * C * RP + dmat * RP + i, mask=causal, other=0.0)
                    cc_i = tl.load(cc_ptr + k * R + i)
                    cs_i = tl.load(cs_ptr + k * R + i)
                    aog = cc_i * t1 - cs_i * t2
                    g_i = tl.load(g_ptr + base_w + i * sw_r, mask=tmask, other=0.0).to(tl.float32)
                    w_i = tl.load(w_ptr + base_w + i * sw_r, mask=tmask, other=0.0).to(tl.float32)
                    gw = g_i[:, None] * w_i[None, :]
                    M_del += aog * gw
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
                    dg_del += tl.where(offs_r[None, :] == i, dg_i[:, None], 0.0)
                    dw_del += tl.where(offs_r[None, :] == i, dw_i[:, None], 0.0)
            s_del = M_del * e_mat
            w_del = s_del * dS
            ddq_d = tl.sum(w_del, axis=0) - tl.sum(w_del, axis=1)
            tot_d = tl.sum(ddq_d, axis=0)
            ddt_del = tot_d - tl.cumsum(ddq_d, axis=0) + ddq_d
            ddt_old = tl.load(ddt_ptr + base_g, mask=tmask, other=0.0)
            tl.store(ddt_ptr + base_g, ddt_old + ddt_del, mask=tmask)
        dv_del = tl.dot(tl.trans(s_del), dy_c, input_precision=DOT_PREC)
        dv_old = tl.load(dv_ptr + v_off, mask=vmask, other=0.0)
        tl.store(dv_ptr + v_off, dv_old + dv_del, mask=vmask)
        dg_old = tl.load(dg_ptr + gm_off, mask=gmask, other=0.0)
        tl.store(dg_ptr + gm_off, dg_old + dg_del, mask=gmask)
        dw_old = tl.load(dw_ptr + gm_off, mask=gmask, other=0.0)
        tl.store(dw_ptr + gm_off, dw_old + dw_del, mask=gmask)
        tl.store(pa1_ptr + pid * RP + offs_r, a1_acc)
        tl.store(pa2_ptr + pid * RP + offs_r, a2_acc)
        tl.store(pa3_ptr + pid * RP + offs_r, a3_acc)
        tl.store(pa4_ptr + pid * RP + offs_r, a4_acc)

    @triton.jit
    def _ms_ssd_bwd_inj_kernel(g_ptr, dt_ptr, dy_ptr, j_ptr, e_ptr, ao_ptr, bo_ptr, K, L, sv_b, sv_l, sv_k, sv_p, sg_b, sg_l, sg_k, sw_b, sw_l, sw_k, sw_r, P, R, NCHUNK, C: tl.constexpr, PP: tl.constexpr, RP: tl.constexpr, DOT_PREC: tl.constexpr, PM_DT: tl.constexpr=False):
        pid = tl.program_id(0)
        bk = pid // NCHUNK
        n = pid % NCHUNK
        b = bk // K
        k = bk % K
        offs_c = tl.arange(0, C)
        offs_p = tl.arange(0, PP)
        offs_r = tl.arange(0, RP)
        pmask = offs_p < P
        rmask = offs_r < R
        tab_off = k * C * RP + offs_c[:, None] * RP + offs_r[None, :]
        ao = tl.load(ao_ptr + tab_off)
        bo = tl.load(bo_ptr + tab_off)
        offs_t = n * C + offs_c
        tmask = offs_t < L
        base_g = b * sg_b + offs_t * sg_l + k * sg_k
        base_w = b * sw_b + offs_t * sw_l + k * sw_k
        vmask = tmask[:, None] & pmask[None, :]
        gmask = tmask[:, None] & rmask[None, :]
        gm_off = base_w[:, None] + offs_r[None, :] * sw_r
        gm = tl.load(g_ptr + gm_off, mask=gmask, other=0.0).to(tl.float32)
        v_off = b * sv_b + offs_t[:, None] * sv_l + k * sv_k + offs_p[None, :] * sv_p
        dy_c = tl.load(dy_ptr + v_off, mask=vmask, other=0.0).to(tl.float32)
        if PM_DT:
            dt_m = tl.load(dt_ptr + gm_off, mask=gmask, other=0.0).to(tl.float32)
            dq_m = tl.cumsum(dt_m, axis=0)
            edq_m = tl.exp(-dq_m)
            edl = tl.exp(-tl.sum(dt_m, axis=0))
            aoGe = ao * gm * edq_m
            boGe = bo * gm * edq_m
            ju = tl.dot(tl.trans(aoGe), dy_c, input_precision=DOT_PREC)
            jw = tl.dot(tl.trans(boGe), dy_c, input_precision=DOT_PREC)
        else:
            dt_c = tl.load(dt_ptr + base_g, mask=tmask, other=0.0).to(tl.float32)
            dq = tl.cumsum(dt_c, axis=0)
            edl_s = tl.exp(-tl.sum(dt_c, axis=0))
            edl = tl.zeros((RP,), dtype=tl.float32) + edl_s
            eddy = dy_c * tl.exp(-dq)[:, None]
            ju = tl.dot(tl.trans(ao * gm), eddy, input_precision=DOT_PREC)
            jw = tl.dot(tl.trans(bo * gm), eddy, input_precision=DOT_PREC)
        j_off = bk * NCHUNK * 2 * RP * PP + n * 2 * RP * PP + offs_r[:, None] * PP + offs_p[None, :]
        tl.store(j_ptr + j_off, ju)
        tl.store(j_ptr + j_off + RP * PP, jw)
        tl.store(e_ptr + (bk * NCHUNK + n) * RP + offs_r, edl)

    @triton.jit
    def _ms_ssd_bwd_adj_scan2_kernel(j_ptr, e_ptr, dadj_ptr, rc_ptr, rs_ptr, K, NCHUNK, PP: tl.constexpr, RP: tl.constexpr):
        pid = tl.program_id(0)
        k = pid % K
        offs_p = tl.arange(0, PP)
        offs_r = tl.arange(0, RP)
        rc = tl.load(rc_ptr + k * RP + offs_r)
        rs = tl.load(rs_ptr + k * RP + offs_r)
        Du = tl.zeros((RP, PP), dtype=tl.float32)
        Dw = tl.zeros((RP, PP), dtype=tl.float32)
        for it in range(0, NCHUNK):
            n = NCHUNK - 1 - it
            d_off = pid * NCHUNK * 2 * RP * PP + n * 2 * RP * PP + offs_r[:, None] * PP + offs_p[None, :]
            tl.store(dadj_ptr + d_off, Du)
            tl.store(dadj_ptr + d_off + RP * PP, Dw)
            ju = tl.load(j_ptr + d_off)
            jw = tl.load(j_ptr + d_off + RP * PP)
            edl = tl.load(e_ptr + (pid * NCHUNK + n) * RP + offs_r)
            du_new = edl[:, None] * (rc[:, None] * Du + rs[:, None] * Dw) + ju
            dw_new = edl[:, None] * (-rs[:, None] * Du + rc[:, None] * Dw) + jw
            Du = du_new
            Dw = dw_new

def build_band_factors_fused(rho, theta, C, RP, dmax, eps):
    if not HAS_TRITON or os.environ.get('MS_SSD_BAND_FUSEBUILD', '1') != '1':
        return build_band_factors(rho, theta, C, RP, dmax, eps)
    dev = rho.device
    K, r = rho.shape
    f32 = dict(device=dev, dtype=torch.float32)
    Uc = torch.empty(K, C, RP, **f32)
    Us = torch.empty(K, C, RP, **f32)
    Vc = torch.empty(K, C, RP, **f32)
    Vs = torch.empty(K, C, RP, **f32)
    safe_i = torch.empty(K, RP, device=dev, dtype=torch.int32)
    nuf = torch.empty(K, device=dev, dtype=torch.int32)
    _band_factor_builder_kernel[K,](rho.detach().float().contiguous(), theta.detach().float().contiguous(), dmax.detach().float().contiguous(), Uc, Us, Vc, Vs, safe_i, nuf, r, 2.0 * band_e_safe(eps), C=C, RP=RP, num_warps=1)
    return (Uc, Us, Vc, Vs, safe_i, nuf)
import torch._dynamo as _dyn

@_dyn.disable
def msssd_backward_band(ctx, dy):
    from ms_ssd_bwd import _build_tables_diff
    nhb = ctx.n_hblocks
    saved = ctx.saved_tensors
    v, w, g_r, dt, rho, theta, c_cos, c_sin = saved[:8]
    h_blocks = saved[8:8 + nhb]
    ftab, Ao, Bo, Ic, Is, rc, rs, Tc, Ts = saved[8 + nhb:]
    C = ctx.chunk
    B, L, K, P = v.shape
    r = rho.shape[1]
    per_mode = ctx.per_mode
    assert per_mode, 'band backward is defined for per-mode gates only'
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
    if per_mode_dt:
        dtf = dt_c.detach().float()
        Lp = nchunk * C
        if Lp != L:
            dtf = torch.cat([dtf, torch.zeros(B, Lp - L, K, r, device=dev)], 1)
        dmax = dtf.view(B, nchunk, C, K, r).sum(2).amax(dim=(0, 1))
    else:
        dmax = torch.zeros(K, r, device=dev, dtype=torch.float32)
    Ucb, Usb, Vcb, Vsb, safe_i, nuf = build_band_factors_fused(rho, theta, C, RP, dmax, band_eps())
    e_clamp = math.log(_F32_MAX) - 2.0
    fixup_env = os.environ.get('MS_SSD_BAND_FIXUP', '0')
    loop_env = os.environ.get('MS_SSD_BAND_LOOP', 'auto')
    if fixup_env == '1' and loop_env == 'auto':
        ku_idx = torch.nonzero(nuf > 0, as_tuple=False).flatten().to(torch.int32)
        KU = int(ku_idx.numel())
        has_loop = False
        use_fixup = KU > 0
    else:
        has_loop = loop_env != '0'
        use_fixup = False
        if not has_loop and int((nuf > 0).sum()) > 0:
            raise RuntimeError(f'MS_SSD_BAND_LOOP=0 with unsafe (slow-decay) modes present would silently drop their contribution; refusing ({int((nuf > 0).sum())} channels affected).')
    apar = os.environ.get('MS_SSD_BWA_PAR', '1') == '1'
    f32 = dict(device=dev, dtype=torch.float32)
    gshape = (B, L, K, r)
    single_pb = P <= PBLK
    galloc = torch.empty if single_pb else torch.zeros
    dv = torch.empty(B, L, K, P, **f32)
    dw = galloc(*gshape, **f32)
    dg = galloc(*gshape, **f32)
    dtshape = (B, L, K, r) if per_mode_dt else (B, L, K)
    ddt = galloc(*dtshape, **f32)
    dAo = torch.zeros(K, C, RP, **f32)
    dBo = torch.zeros(K, C, RP, **f32)
    dIc = torch.zeros(K, C, RP, **f32)
    dIs = torch.zeros(K, C, RP, **f32)
    drc = torch.zeros(K, RP, **f32)
    drs = torch.zeros(K, RP, **f32)
    A_acc = [torch.zeros(K, RP, **f32) for _ in range(4)]
    NBK = B * K * nchunk
    aw = int(os.environ.get('MS_SSD_BWA_WARPS', 4))
    as_ = int(os.environ.get('MS_SSD_BWA_STAGES', 1))
    bw = int(os.environ.get('MS_SSD_BWB_WARPS', os.environ.get('MS_SSD_BW_WARPS', 8)))
    bs = int(os.environ.get('MS_SSD_BWB_STAGES', os.environ.get('MS_SSD_BW_STAGES', 1 if torch.cuda.get_device_capability()[0] >= 9 else 2)))
    for bi, p0 in enumerate(range(0, P, PBLK)):
        pb = min(PBLK, P - p0)
        PPb = max(16, _next_pow2(pb))
        sl = slice(p0, p0 + pb)
        vb = v_c[..., sl]
        dyb = dy_c[..., sl]
        dvb = dv[..., sl]
        dt_strides = (0, 0, 0) if per_mode_dt else (dt_c.stride(0), dt_c.stride(1), dt_c.stride(2))
        dadj = torch.empty(B * K, nchunk, 2, RP, PPb, **f32)
        if apar:
            jbuf = torch.empty(B * K, nchunk, 2, RP, PPb, **f32)
            ebuf = torch.empty(B * K, nchunk, RP, **f32)
            iw = int(os.environ.get('MS_SSD_BWI_WARPS', 4))
            _ms_ssd_bwd_inj_kernel[B * K * nchunk,](g_c, dt_c, dyb, jbuf, ebuf, Ao, Bo, K, L, vb.stride(0), vb.stride(1), vb.stride(2), vb.stride(3), dt_strides[0], dt_strides[1], dt_strides[2], w_c.stride(0), w_c.stride(1), w_c.stride(2), w_c.stride(3), pb, r, nchunk, C=C, PP=PPb, RP=RP, DOT_PREC=ctx.prec, PM_DT=per_mode_dt, num_warps=iw, num_stages=as_)
            _ms_ssd_bwd_adj_scan2_kernel[B * K,](jbuf, ebuf, dadj, rc, rs, K, nchunk, PP=PPb, RP=RP, num_warps=aw, num_stages=as_)
        else:
            _ms_ssd_bwd_adj_scan_kernel[B * K,](g_c, dt_c, dyb, dadj, Ao, Bo, rc, rs, K, L, vb.stride(0), vb.stride(1), vb.stride(2), vb.stride(3), dt_strides[0], dt_strides[1], dt_strides[2], w_c.stride(0), w_c.stride(1), w_c.stride(2), w_c.stride(3), pb, r, nchunk, C=C, PP=PPb, RP=RP, DOT_PREC=ctx.prec, PM_DT=per_mode_dt, num_warps=aw, num_stages=as_)
        pt = torch.empty(4, NBK, C, RP, **f32)
        ps = torch.empty(6, NBK, RP, **f32)
        pao, pbo, pic, pis = (pt[0], pt[1], pt[2], pt[3])
        prc, prs = (ps[0], ps[1])
        pa = [ps[2], ps[3], ps[4], ps[5]]
        if single_pb:
            dwb, dgb, ddtb = (dw, dg, ddt)
        else:
            dwb = torch.empty(*gshape, **f32)
            dgb = torch.empty(*gshape, **f32)
            ddtb = torch.empty(*dtshape, **f32)
        _ms_ssd_bwd_pm_band2_kernel[NBK,](vb, w_c, g_c, dt_c, dyb, h_blocks[bi], dadj, dvb, dwb, dgb, ddtb, Ao, Bo, Ic, Is, rc, rs, Tc, Ts, cc_f, cs_f, Ucb, Usb, Vcb, Vsb, safe_i, nuf, pao, pbo, pic, pis, prc, prs, *pa, K, L, vb.stride(0), vb.stride(1), vb.stride(2), vb.stride(3), dt_strides[0], dt_strides[1], dt_strides[2], w_c.stride(0), w_c.stride(1), w_c.stride(2), w_c.stride(3), pb, r, nchunk, e_clamp, C=C, PP=PPb, RP=RP, DOT_PREC=ctx.prec, PM_DT=per_mode_dt, HAS_LOOP=has_loop, num_warps=bw, num_stages=bs)
        if use_fixup:
            NF = B * nchunk * KU
            paf = [torch.empty(NF, RP, **f32) for _ in range(4)]
            fw = int(os.environ.get('MS_SSD_BWF_WARPS', 8))
            _ms_ssd_bwd_fixup_kernel[NF,](vb, w_c, g_c, dt_c, dyb, dvb, dwb, dgb, ddtb, Tc, Ts, cc_f, cs_f, safe_i, ku_idx, *paf, K, L, vb.stride(0), vb.stride(1), vb.stride(2), vb.stride(3), dt_strides[0], dt_strides[1], dt_strides[2], w_c.stride(0), w_c.stride(1), w_c.stride(2), w_c.stride(3), pb, r, nchunk, KU, C=C, PP=PPb, RP=RP, DOT_PREC=ctx.prec, PM_DT=per_mode_dt, num_warps=fw, num_stages=1)
            for acc, part in zip(A_acc, paf):
                acc.index_add_(0, ku_idx.long(), part.view(B, nchunk, KU, RP).sum(dim=(0, 1)))
        if not single_pb:
            dw += dwb
            dg += dgb
            ddt += ddtb
        s4 = pt.view(4, B, K, nchunk, C, RP).sum(dim=(1, 3))
        dAo += s4[0]
        dBo += s4[1]
        dIc += s4[2]
        dIs += s4[3]
        s6 = ps.view(6, B, K, nchunk, RP).sum(dim=(1, 3))
        drc += s6[0]
        drs += s6[1]
        for acc, part in zip(A_acc, s6[2:]):
            acc += part
    if os.environ.get('MS_SSD_BAND_FUSECHAIN', '1') == '1':
        drho = torch.empty(K, r, **f32)
        dtheta = torch.empty(K, r, **f32)
        dcc = torch.empty(K, r, **f32)
        dcs = torch.empty(K, r, **f32)
        _band_param_chain_kernel[K,](rho.detach().float().contiguous(), theta.detach().float().contiguous(), cc_f, cs_f, dAo, dBo, dIc, dIs, drc, drs, drho, dtheta, dcc, dcs, r, C=C, RP=RP, num_warps=1)
        drho = drho.to(rho.dtype)
        dtheta = dtheta.to(theta.dtype)
        dcc = dcc.to(c_cos.dtype)
        dcs = dcs.to(c_sin.dtype)
    else:
        dAo = dAo[:, :, :r]
        dBo = dBo[:, :, :r]
        dIc = dIc[:, :, :r]
        dIs = dIs[:, :, :r]
        drc = drc[:, :r]
        drs = drs[:, :r]
        dftab = torch.zeros(K, C, **f32)
        with torch.enable_grad():
            p64 = [p.detach().double().requires_grad_(True) for p in (rho, theta, c_cos, c_sin)]
            tabs64 = _build_tables_diff(*p64, C)
            grads = torch.autograd.grad(tabs64, p64, grad_outputs=[t.double() for t in (dftab, dAo, dBo, dIc, dIs, drc, drs)])
        drho, dtheta, dcc, dcs = (g.to(p.dtype) for g, p in zip(grads, (rho, theta, c_cos, c_sin)))
    A1, A2, A3, A4 = (t[:, :r] for t in A_acc)
    ccp = c_cos.detach().float()
    csp = c_sin.detach().float()
    dcc = dcc + A1.to(dcc.dtype)
    dcs = dcs - A2.to(dcs.dtype)
    dtheta = dtheta + (-ccp * A4 - csp * A3).to(dtheta.dtype)
    drho = drho + ((ccp * A3 - csp * A4) / rho.detach().float()).to(drho.dtype)
    return (dv.to(v.dtype), dw.to(w.dtype), dg.to(g_r.dtype), ddt.to(dt.dtype), drho, dtheta, dcc, dcs, None, None)
