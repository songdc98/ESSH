from __future__ import annotations
import math
import os
import torch
from ms_ssd_fwd import HAS_TRITON, PBLK, _next_pow2, ms_ssd_build_tables_fused
from ms_ssd_bwd_band import _F32_MAX, band_eps, build_band_factors_fused
if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _ms_ssd_fwd_pm_band_kernel(v_ptr, w_ptr, g_ptr, dt_ptr, y_ptr, h_ptr, ao_ptr, bo_ptr, ic_ptr, is_ptr, rc_ptr, rs_ptr, uc_ptr, us_ptr, vcb_ptr, vsb_ptr, safe_ptr, nuf_ptr, cc_ptr, cs_ptr, K, L, sv_b, sv_l, sv_k, sv_p, sg_b, sg_l, sg_k, sw_b, sw_l, sw_k, sw_r, P, R, NCHUNK, E_CLAMP, C: tl.constexpr, PP: tl.constexpr, RP: tl.constexpr, DOT_PREC: tl.constexpr, STORE_H: tl.constexpr, PM_DT: tl.constexpr=False, HAS_LOOP: tl.constexpr=True):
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
        uc = tl.load(uc_ptr + tab_off)
        us = tl.load(us_ptr + tab_off)
        vcb = tl.load(vcb_ptr + tab_off)
        vsb = tl.load(vsb_ptr + tab_off)
        ccv = tl.load(cc_ptr + k * R + offs_r, mask=rmask, other=0.0)
        csv = tl.load(cs_ptr + k * R + offs_r, mask=rmask, other=0.0)
        causal = offs_c[:, None] >= offs_c[None, :]
        hu = tl.zeros((RP, PP), dtype=tl.float32)
        hw = tl.zeros((RP, PP), dtype=tl.float32)
        for n in range(0, NCHUNK):
            if STORE_H:
                h_off = pid * NCHUNK * 2 * RP * PP + n * 2 * RP * PP + offs_r[:, None] * PP + offs_p[None, :]
                tl.store(h_ptr + h_off, hu)
                tl.store(h_ptr + h_off + RP * PP, hw)
            offs_t = n * C + offs_c
            tmask = offs_t < L
            base_g = b * sg_b + offs_t * sg_l + k * sg_k
            base_w = b * sw_b + offs_t * sw_l + k * sw_k
            vmask = tmask[:, None] & pmask[None, :]
            gmask = tmask[:, None] & rmask[None, :]
            gm_off = base_w[:, None] + offs_r[None, :] * sw_r
            wm = tl.load(w_ptr + gm_off, mask=gmask, other=0.0).to(tl.float32)
            gm = tl.load(g_ptr + gm_off, mask=gmask, other=0.0).to(tl.float32)
            v_off = b * sv_b + offs_t[:, None] * sv_l + k * sv_k + offs_p[None, :] * sv_p
            v_c = tl.load(v_ptr + v_off, mask=vmask, other=0.0).to(tl.float32)
            if PM_DT:
                dt_m = tl.load(dt_ptr + gm_off, mask=gmask, other=0.0).to(tl.float32)
                dq_m = tl.cumsum(dt_m, axis=0)
                eneg = tl.exp(-dq_m)
                y_c = tl.dot(ao * gm * eneg, hu, input_precision=DOT_PREC) + tl.dot(bo * gm * eneg, hw, input_precision=DOT_PREC)
                dl_m = tl.sum(dt_m, axis=0)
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
                if HAS_LOOP:
                    nuf = tl.load(nuf_ptr + k)
                    if nuf > 0:
                        dmat = offs_c[:, None] - offs_c[None, :]
                        for i in range(0, R):
                            sfl = tl.load(safe_ptr + k * RP + i)
                            if sfl == 0:
                                aog = tl.load(ao_ptr + k * C * RP + dmat * RP + i, mask=causal, other=0.0)
                                sel = offs_r[None, :] == i
                                g_i = tl.sum(tl.where(sel, gm, 0.0), axis=1)
                                w_i = tl.sum(tl.where(sel, wm, 0.0), axis=1)
                                dq_i = tl.sum(tl.where(sel, dq_m, 0.0), axis=1)
                                expo_i = tl.where(causal, dq_i[None, :] - dq_i[:, None], -1e+30)
                                s_mat += aog * g_i[:, None] * w_i[None, :] * tl.exp(expo_i)
                y_c += tl.dot(s_mat, v_c, input_precision=DOT_PREC)
                tl.store(y_ptr + v_off, y_c.to(y_ptr.dtype.element_ty), mask=vmask)
                edl_m = tl.exp(-dl_m)
                ein_m = tl.exp(dq_m - dl_m[None, :])
                hu_n = edl_m[:, None] * (rc[:, None] * hu - rs[:, None] * hw) + tl.dot(tl.trans(ic * wm * ein_m), v_c, input_precision=DOT_PREC)
                hw_n = edl_m[:, None] * (rs[:, None] * hu + rc[:, None] * hw) + tl.dot(tl.trans(is_ * wm * ein_m), v_c, input_precision=DOT_PREC)
                hu = hu_n
                hw = hw_n
            else:
                dt_c = tl.load(dt_ptr + base_g, mask=tmask, other=0.0).to(tl.float32)
                dq = tl.cumsum(dt_c, axis=0)
                y_c = tl.dot(ao * gm, hu, input_precision=DOT_PREC) + tl.dot(bo * gm, hw, input_precision=DOT_PREC)
                y_c = y_c * tl.exp(-dq)[:, None]
                fa_c = gm * uc
                fa_s = gm * us
                fb_c = wm * vcb
                fb_s = wm * vsb
                fbb1 = ccv[None, :] * fb_c + csv[None, :] * fb_s
                fbb2 = ccv[None, :] * fb_s - csv[None, :] * fb_c
                M = tl.dot(fa_c, tl.trans(fbb1), input_precision=DOT_PREC) + tl.dot(fa_s, tl.trans(fbb2), input_precision=DOT_PREC)
                M = tl.where(causal, M, 0.0)
                if HAS_LOOP:
                    nuf = tl.load(nuf_ptr + k)
                    if nuf > 0:
                        dmat = offs_c[:, None] - offs_c[None, :]
                        for i in range(0, R):
                            sfl = tl.load(safe_ptr + k * RP + i)
                            if sfl == 0:
                                aog = tl.load(ao_ptr + k * C * RP + dmat * RP + i, mask=causal, other=0.0)
                                g_i = tl.load(g_ptr + base_w + i * sw_r, mask=tmask, other=0.0).to(tl.float32)
                                w_i = tl.load(w_ptr + base_w + i * sw_r, mask=tmask, other=0.0).to(tl.float32)
                                M += aog * g_i[:, None] * w_i[None, :]
                expo = tl.where(causal, dq[None, :] - dq[:, None], -1e+30)
                s_mat = M * tl.exp(expo)
                y_c += tl.dot(s_mat, v_c, input_precision=DOT_PREC)
                tl.store(y_ptr + v_off, y_c.to(y_ptr.dtype.element_ty), mask=vmask)
                d_last = tl.sum(dt_c, axis=0)
                edl = tl.exp(-d_last)
                v2 = v_c * tl.exp(dq - d_last)[:, None]
                hu_n = edl * (rc[:, None] * hu - rs[:, None] * hw) + tl.dot(tl.trans(ic * wm), v2, input_precision=DOT_PREC)
                hw_n = edl * (rs[:, None] * hu + rc[:, None] * hw) + tl.dot(tl.trans(is_ * wm), v2, input_precision=DOT_PREC)
                hu = hu_n
                hw = hw_n

def fwd_band_factors(rho, theta, dt, C, RP):
    if dt.dim() == 4:
        B, L, K, r = dt.shape
        nchunk = (L + C - 1) // C
        dtf = dt.detach().float()
        Lp = nchunk * C
        if Lp != L:
            dtf = torch.cat([dtf, torch.zeros(B, Lp - L, K, r, device=dt.device)], 1)
        dmax = dtf.view(B, nchunk, C, K, r).sum(2).amax(dim=(0, 1))
    else:
        dmax = torch.zeros(rho.shape, device=rho.device, dtype=torch.float32)
    return build_band_factors_fused(rho, theta, C, RP, dmax, band_eps())
import torch._dynamo as _dyn

@_dyn.disable
def ms_ssd_forward_band(v, w, g_r, dt, rho, theta, c_cos, c_sin, chunk=64, dot_precision='ieee', tables=None, num_warps=4, store_states=False):
    assert v.is_cuda and v.dim() == 4
    B, L, K, P = v.shape
    C = chunk
    r = rho.shape[1]
    per_mode = w.dim() == 4
    per_mode_dt = dt.dim() == 4
    assert per_mode, 'band forward is defined for per-mode gates only'
    v = v.contiguous()
    w = w.contiguous()
    g_r = g_r.contiguous()
    dt = dt.contiguous()
    RP = max(16, _next_pow2(r))
    if tables is None:
        tables = ms_ssd_build_tables_fused(rho, theta, c_cos, c_sin, C, v.device)
    ftab, Ao, Bo, Ic, Is, rc, rs = tables[:7]
    assert Ao.shape == (K, C, RP)
    cc_f = c_cos.detach().float().contiguous()
    cs_f = c_sin.detach().float().contiguous()
    Ucb, Usb, Vcb, Vsb, safe_i, nuf = fwd_band_factors(rho, theta, dt, C, RP)
    e_clamp = math.log(_F32_MAX) - 2.0
    has_loop = os.environ.get('MS_SSD_BAND_LOOP', 'auto') != '0'
    if not has_loop and int((nuf > 0).sum()) > 0:
        raise RuntimeError(f'MS_SSD_BAND_LOOP=0 with unsafe (slow-decay) modes present would silently drop their contribution; refusing ({int((nuf > 0).sum())} channels affected).')
    y = torch.empty_like(v)
    nchunk = (L + C - 1) // C
    grid = (B * K,)
    h_blocks = []
    for p0 in range(0, P, PBLK):
        pb = min(PBLK, P - p0)
        PPb = max(16, _next_pow2(pb))
        vb = v[..., p0:p0 + pb]
        yb = y[..., p0:p0 + pb]
        if store_states:
            hb = torch.empty(B * K, nchunk, 2, RP, PPb, device=v.device, dtype=torch.float32)
        else:
            hb = y
        _fw = int(os.environ.get('MS_SSD_FWB_WARPS', os.environ.get('MS_SSD_FW_WARPS', 8)))
        _fs = int(os.environ.get('MS_SSD_FWB_STAGES', 1))
        dt_s = (dt.stride(0), dt.stride(1), dt.stride(2)) if not per_mode_dt else (0, 0, 0)
        _ms_ssd_fwd_pm_band_kernel[grid](vb, w, g_r, dt, yb, hb, Ao, Bo, Ic, Is, rc, rs, Ucb, Usb, Vcb, Vsb, safe_i, nuf, cc_f, cs_f, K, L, vb.stride(0), vb.stride(1), vb.stride(2), vb.stride(3), dt_s[0], dt_s[1], dt_s[2], w.stride(0), w.stride(1), w.stride(2), w.stride(3), pb, r, nchunk, e_clamp, C=C, PP=PPb, RP=RP, DOT_PREC=dot_precision, STORE_H=store_states, PM_DT=per_mode_dt, HAS_LOOP=has_loop, num_warps=_fw, num_stages=_fs)
        h_blocks.append(hb)
    if store_states:
        return (y, h_blocks)
    return y
