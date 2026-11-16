from __future__ import annotations
import math
import os
import torch
try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

def _build_tables(rho, theta, c_cos, c_sin, C, r_pad, device):
    rho = rho.detach().to(device=device, dtype=torch.float64)
    theta = theta.detach().to(device=device, dtype=torch.float64)
    c_cos = c_cos.detach().to(device=device, dtype=torch.float64)
    c_sin = c_sin.detach().to(device=device, dtype=torch.float64)
    K, r = rho.shape
    tau = torch.arange(C, device=device, dtype=torch.float64)
    ang = theta.unsqueeze(-1) * tau
    mag = rho.unsqueeze(-1) ** tau
    ca, sa = (torch.cos(ang), torch.sin(ang))
    cc, cs = (c_cos.unsqueeze(-1), c_sin.unsqueeze(-1))
    ftab = ((cc * ca - cs * sa) * mag).sum(1)
    Ao = (mag * (cc * ca - cs * sa)).permute(0, 2, 1)
    Bo = (-mag * (cc * sa + cs * ca)).permute(0, 2, 1)
    Tc = (mag * ca).permute(0, 2, 1)
    Ts = (mag * sa).permute(0, 2, 1)
    lag_in = C - tau
    ang_in = theta.unsqueeze(-1) * lag_in
    mag_in = rho.unsqueeze(-1) ** lag_in
    Ic = (mag_in * torch.cos(ang_in)).permute(0, 2, 1)
    Is = (mag_in * torch.sin(ang_in)).permute(0, 2, 1)
    rhoC = rho ** C
    rc = rhoC * torch.cos(theta * C)
    rs = rhoC * torch.sin(theta * C)

    def pad(x):
        if x.shape[-1] == r_pad:
            return x.float().contiguous()
        pd = torch.zeros(*x.shape[:-1], r_pad - x.shape[-1], device=device, dtype=x.dtype)
        return torch.cat([x, pd], dim=-1).float().contiguous()
    return (ftab.float().contiguous(), pad(Ao), pad(Bo), pad(Ic), pad(Is), pad(rc), pad(rs), pad(Tc), pad(Ts))

def ms_ssd_reference(v, w, g_r, dt, rho, theta, c_cos, c_sin):
    dev = v.device
    v = v.double()
    w = w.double()
    g_r = g_r.double()
    dt = dt.double()
    rho = rho.double()
    theta = theta.double()
    c_cos = c_cos.double()
    c_sin = c_sin.double()
    B, L, K, P = v.shape
    per_mode = w.dim() == 4
    per_mode_dt = dt.dim() == 4
    assert not (per_mode_dt and (not per_mode)), 'per-mode clock requires per-mode gates'
    q = torch.cumsum(dt, dim=1)
    lags = torch.arange(L, device=dev, dtype=torch.float64)
    ang = theta.unsqueeze(-1) * lags.view(1, 1, L)
    mag = rho.unsqueeze(-1) ** lags.view(1, 1, L)
    osc_pm = (c_cos.unsqueeze(-1) * torch.cos(ang) - c_sin.unsqueeze(-1) * torch.sin(ang)) * mag
    y = torch.zeros(B, L, K, P, dtype=torch.float64, device=dev)
    if per_mode:
        for t in range(L):
            env = torch.exp(-(q[:, t:t + 1] - q[:, :t + 1]))
            f = osc_pm[:, :, t - torch.arange(t + 1, device=dev)]
            if per_mode_dt:
                src = torch.einsum('kit,btki,btki,btkp->bkip', f, env, w[:, :t + 1], v[:, :t + 1])
            else:
                src = torch.einsum('kit,btk,btki,btkp->bkip', f, env, w[:, :t + 1], v[:, :t + 1])
            y[:, t] = torch.einsum('bki,bkip->bkp', g_r[:, t], src)
        return y
    osc = osc_pm.sum(1)
    wv = w.unsqueeze(-1) * v
    for t in range(L):
        env = torch.exp(-(q[:, t:t + 1] - q[:, :t + 1]))
        f = osc[:, t - torch.arange(t + 1, device=dev)]
        y[:, t] = torch.einsum('kt,btk,btkp->bkp', f, env, wv[:, :t + 1])
    return y * g_r.unsqueeze(-1)

def ms_ssd_torch_chunked(v, w, g_r, dt, rho, theta, c_cos, c_sin, chunk=64):
    dev = v.device
    B, L, K, P = v.shape
    C = chunk
    r = rho.shape[1]
    per_mode = w.dim() == 4
    per_mode_dt = dt.dim() == 4
    assert not (per_mode_dt and (not per_mode)), 'per-mode clock requires per-mode gates'
    Lp = (L + C - 1) // C * C
    if Lp != L:
        pad_g = (B, Lp - L, K, r) if per_mode else (B, Lp - L, K)
        zdt = torch.zeros(B, Lp - L, K, r, device=dev, dtype=v.dtype) if per_mode_dt else torch.zeros(B, Lp - L, K, device=dev, dtype=v.dtype)
        zg = torch.zeros(*pad_g, device=dev, dtype=v.dtype)
        z4 = torch.zeros(B, Lp - L, K, P, device=dev, dtype=v.dtype)
        v = torch.cat([v, z4], 1)
        w = torch.cat([w, zg], 1)
        g_r = torch.cat([g_r, zg], 1)
        dt = torch.cat([dt, zdt], 1)
    N = Lp // C
    v = v.float()
    w = w.float()
    g_r = g_r.float()
    dt = dt.float()
    ftab, Ao, Bo, Ic, Is, rc, rs, Tc, Ts = _build_tables(rho, theta, c_cos, c_sin, C, r, dev)
    dt_ = dt.view(B, N, C, K, r) if per_mode_dt else dt.view(B, N, C, K)
    dq = torch.cumsum(dt_, dim=2)
    v_ = v.view(B, N, C, K, P)
    if per_mode:
        wm = w.view(B, N, C, K, r)
        gm = g_r.view(B, N, C, K, r)
    else:
        wv = w.view(B, N, C, K, 1) * v_
    tt = torch.arange(C, device=dev)
    dmat = tt.view(C, 1) - tt.view(1, C)
    causal = dmat >= 0
    if per_mode_dt:
        expo = dq.unsqueeze(2) - dq.unsqueeze(3)
        expo = expo.masked_fill(~causal.view(1, 1, C, C, 1, 1), float('-inf'))
        Em = torch.exp(expo)
        Aog = Ao[:, dmat.clamp(min=0), :] * causal.view(1, C, C, 1)
        S = torch.einsum('bntki,ktsi,bnski,bntski->bntsk', gm, Aog, wm, Em)
        y = torch.einsum('bntsk,bnskp->bntkp', S, v_)
    else:
        expo = dq.unsqueeze(2) - dq.unsqueeze(3)
        expo = expo.masked_fill(~causal.view(1, 1, C, C, 1), float('-inf'))
        E = torch.exp(expo)
    if per_mode_dt:
        pass
    elif per_mode:
        Aog = Ao[:, dmat.clamp(min=0), :] * causal.view(1, C, C, 1)
        M = torch.einsum('bntki,ktsi,bnski->bntsk', gm, Aog, wm)
        S = E * M
        y = torch.einsum('bntsk,bnskp->bntkp', S, v_)
    else:
        Sf = ftab[:, dmat.clamp(min=0)] * causal.to(ftab.dtype)
        S = E * Sf.permute(1, 2, 0).view(1, 1, C, C, K)
        y = torch.einsum('bntsk,bnskp->bntkp', S, wv)
    Hu = torch.zeros(B, K, r, P, device=dev, dtype=torch.float32)
    Hw = torch.zeros(B, K, r, P, device=dev, dtype=torch.float32)
    rc_ = rc.view(1, K, r, 1)
    rs_ = rs.view(1, K, r, 1)
    for n in range(N):
        dqn = dq[:, n]
        if per_mode_dt:
            eneg = torch.exp(-dqn).permute(0, 2, 1, 3)
            aoG = Ao.view(1, K, C, r) * gm[:, n].permute(0, 2, 1, 3) * eneg
            boG = Bo.view(1, K, C, r) * gm[:, n].permute(0, 2, 1, 3) * eneg
            y[:, n] += torch.einsum('bkcr,bkrp->bckp', aoG, Hu) + torch.einsum('bkcr,bkrp->bckp', boG, Hw)
            dl = dqn[:, -1]
            ein_m = torch.exp(dqn - dl.unsqueeze(1)).permute(0, 2, 1, 3)
            icW = Ic.view(1, K, C, r) * wm[:, n].permute(0, 2, 1, 3) * ein_m
            isW = Is.view(1, K, C, r) * wm[:, n].permute(0, 2, 1, 3) * ein_m
            inj_u = torch.einsum('bkcr,bckp->bkrp', icW, v_[:, n])
            inj_w = torch.einsum('bkcr,bckp->bkrp', isW, v_[:, n])
            edl = torch.exp(-dl).view(B, K, r, 1)
            Hu, Hw = (edl * (rc_ * Hu - rs_ * Hw) + inj_u, edl * (rs_ * Hu + rc_ * Hw) + inj_w)
            continue
        if per_mode:
            aoG = Ao.view(1, K, C, r) * gm[:, n].permute(0, 2, 1, 3)
            boG = Bo.view(1, K, C, r) * gm[:, n].permute(0, 2, 1, 3)
            y[:, n] += torch.exp(-dqn).unsqueeze(-1) * (torch.einsum('bkcr,bkrp->bckp', aoG, Hu) + torch.einsum('bkcr,bkrp->bckp', boG, Hw))
        else:
            y[:, n] += torch.exp(-dqn).unsqueeze(-1) * (torch.einsum('kcr,bkrp->bckp', Ao, Hu) + torch.einsum('kcr,bkrp->bckp', Bo, Hw))
        dl = dqn[:, -1]
        e_in = torch.exp(dqn - dl.unsqueeze(1)).unsqueeze(-1)
        if per_mode:
            V2 = v_[:, n] * e_in
            icW = Ic.view(1, K, C, r) * wm[:, n].permute(0, 2, 1, 3)
            isW = Is.view(1, K, C, r) * wm[:, n].permute(0, 2, 1, 3)
            inj_u = torch.einsum('bkcr,bckp->bkrp', icW, V2)
            inj_w = torch.einsum('bkcr,bckp->bkrp', isW, V2)
        else:
            wv2 = wv[:, n] * e_in
            inj_u = torch.einsum('kcr,bckp->bkrp', Ic, wv2)
            inj_w = torch.einsum('kcr,bckp->bkrp', Is, wv2)
        edl = torch.exp(-dl).view(B, K, 1, 1)
        Hu, Hw = (edl * (rc_ * Hu - rs_ * Hw) + inj_u, edl * (rs_ * Hu + rc_ * Hw) + inj_w)
    if not per_mode:
        y = y * g_r.view(B, N, C, K, 1)
    return y.reshape(B, Lp, K, P)[:, :L]
if HAS_TRITON:

    @triton.jit
    def _table_builder_kernel(rho_ptr, th_ptr, cc_ptr, cs_ptr, ftab_ptr, ao_ptr, bo_ptr, ic_ptr, is_ptr, rc_ptr, rs_ptr, tc_ptr, ts_ptr, r, C: tl.constexpr, RP: tl.constexpr):
        k = tl.program_id(0)
        offs_c = tl.arange(0, C)
        offs_r = tl.arange(0, RP)
        rmask = offs_r < r
        rho = tl.load(rho_ptr + k * r + offs_r, mask=rmask, other=1.0)
        th = tl.load(th_ptr + k * r + offs_r, mask=rmask, other=0.0)
        cc = tl.load(cc_ptr + k * r + offs_r, mask=rmask, other=0.0)
        cs = tl.load(cs_ptr + k * r + offs_r, mask=rmask, other=0.0)
        lrho = tl.log(rho)
        rmf = rmask.to(tl.float32)
        tau = offs_c.to(tl.float32)
        ang = tau[:, None] * th[None, :]
        mag = tl.exp(tau[:, None] * lrho[None, :])
        ca = tl.cos(ang)
        sa = tl.sin(ang)
        tc = mag * ca * rmf[None, :]
        ts = mag * sa * rmf[None, :]
        ao = cc[None, :] * tc - cs[None, :] * ts
        bo = -(cc[None, :] * ts + cs[None, :] * tc)
        ftab = tl.sum(ao, axis=1)
        lag = (C - offs_c).to(tl.float32)
        ang_i = lag[:, None] * th[None, :]
        mag_i = tl.exp(lag[:, None] * lrho[None, :])
        ic = mag_i * tl.cos(ang_i) * rmf[None, :]
        is_ = mag_i * tl.sin(ang_i) * rmf[None, :]
        rhoc = tl.exp(C * lrho)
        rc = rhoc * tl.cos(C * th) * rmf
        rs = rhoc * tl.sin(C * th) * rmf
        tab_off = k * C * RP + offs_c[:, None] * RP + offs_r[None, :]
        tl.store(ftab_ptr + k * C + offs_c, ftab)
        tl.store(ao_ptr + tab_off, ao)
        tl.store(bo_ptr + tab_off, bo)
        tl.store(ic_ptr + tab_off, ic)
        tl.store(is_ptr + tab_off, is_)
        tl.store(rc_ptr + k * RP + offs_r, rc)
        tl.store(rs_ptr + k * RP + offs_r, rs)
        tl.store(tc_ptr + tab_off, tc)
        tl.store(ts_ptr + tab_off, ts)

    @triton.jit
    def _ms_ssd_fwd_kernel(v_ptr, w_ptr, g_ptr, dt_ptr, y_ptr, h_ptr, ftab_ptr, ao_ptr, bo_ptr, ic_ptr, is_ptr, rc_ptr, rs_ptr, K, L, sv_b, sv_l, sv_k, sv_p, sg_b, sg_l, sg_k, P, NCHUNK, C: tl.constexpr, PP: tl.constexpr, RP: tl.constexpr, DOT_PREC: tl.constexpr, STORE_H: tl.constexpr):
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
        icT = tl.trans(tl.load(ic_ptr + tab_off))
        isT = tl.trans(tl.load(is_ptr + tab_off))
        rc = tl.load(rc_ptr + k * RP + offs_r)
        rs = tl.load(rs_ptr + k * RP + offs_r)
        dmat = offs_c[:, None] - offs_c[None, :]
        causal = dmat >= 0
        frow = ftab_ptr + k * C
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
            dt_c = tl.load(dt_ptr + base_g, mask=tmask, other=0.0).to(tl.float32)
            w_c = tl.load(w_ptr + base_g, mask=tmask, other=0.0).to(tl.float32)
            g_c = tl.load(g_ptr + base_g, mask=tmask, other=0.0).to(tl.float32)
            vmask = tmask[:, None] & pmask[None, :]
            v_off = b * sv_b + offs_t[:, None] * sv_l + k * sv_k + offs_p[None, :] * sv_p
            v_c = tl.load(v_ptr + v_off, mask=vmask, other=0.0).to(tl.float32)
            dq = tl.cumsum(dt_c, axis=0)
            wv = w_c[:, None] * v_c
            y_c = tl.dot(ao, hu, input_precision=DOT_PREC) + tl.dot(bo, hw, input_precision=DOT_PREC)
            y_c = y_c * tl.exp(-dq)[:, None]
            f_vals = tl.load(frow + dmat, mask=causal, other=0.0)
            expo = tl.where(causal, dq[None, :] - dq[:, None], -1e+30)
            s_mat = f_vals * tl.exp(expo)
            y_c += tl.dot(s_mat, wv, input_precision=DOT_PREC)
            y_c = y_c * g_c[:, None]
            tl.store(y_ptr + v_off, y_c.to(y_ptr.dtype.element_ty), mask=vmask)
            d_last = tl.sum(dt_c, axis=0)
            edl = tl.exp(-d_last)
            wv2 = wv * tl.exp(dq - d_last)[:, None]
            hu_n = edl * (rc[:, None] * hu - rs[:, None] * hw) + tl.dot(icT, wv2, input_precision=DOT_PREC)
            hw_n = edl * (rs[:, None] * hu + rc[:, None] * hw) + tl.dot(isT, wv2, input_precision=DOT_PREC)
            hu = hu_n
            hw = hw_n

    @triton.jit
    def _ms_ssd_fwd_pm_kernel(v_ptr, w_ptr, g_ptr, dt_ptr, y_ptr, h_ptr, ao_ptr, bo_ptr, ic_ptr, is_ptr, rc_ptr, rs_ptr, K, L, sv_b, sv_l, sv_k, sv_p, sg_b, sg_l, sg_k, sw_b, sw_l, sw_k, sw_r, P, R, NCHUNK, C: tl.constexpr, PP: tl.constexpr, RP: tl.constexpr, DOT_PREC: tl.constexpr, STORE_H: tl.constexpr, PM_DT: tl.constexpr=False):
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
                acc = tl.zeros((C, C), dtype=tl.float32)
                for i in range(0, R):
                    aog = tl.load(ao_ptr + k * C * RP + dmat * RP + i, mask=causal, other=0.0)
                    sel = offs_r[None, :] == i
                    g_i = tl.sum(tl.where(sel, gm, 0.0), axis=1)
                    w_i = tl.sum(tl.where(sel, wm, 0.0), axis=1)
                    dq_i = tl.sum(tl.where(sel, dq_m, 0.0), axis=1)
                    expo_i = tl.where(causal, dq_i[None, :] - dq_i[:, None], -1e+30)
                    acc += aog * g_i[:, None] * w_i[None, :] * tl.exp(expo_i)
                y_c += tl.dot(acc, v_c, input_precision=DOT_PREC)
                tl.store(y_ptr + v_off, y_c.to(y_ptr.dtype.element_ty), mask=vmask)
                dl_m = tl.sum(dt_m, axis=0)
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
                acc = tl.zeros((C, C), dtype=tl.float32)
                for i in range(0, R):
                    aog = tl.load(ao_ptr + k * C * RP + dmat * RP + i, mask=causal, other=0.0)
                    g_i = tl.load(g_ptr + base_w + i * sw_r, mask=tmask, other=0.0).to(tl.float32)
                    w_i = tl.load(w_ptr + base_w + i * sw_r, mask=tmask, other=0.0).to(tl.float32)
                    acc += aog * g_i[:, None] * w_i[None, :]
                expo = tl.where(causal, dq[None, :] - dq[:, None], -1e+30)
                s_mat = acc * tl.exp(expo)
                y_c += tl.dot(s_mat, v_c, input_precision=DOT_PREC)
                tl.store(y_ptr + v_off, y_c.to(y_ptr.dtype.element_ty), mask=vmask)
                d_last = tl.sum(dt_c, axis=0)
                edl = tl.exp(-d_last)
                v2 = v_c * tl.exp(dq - d_last)[:, None]
                hu_n = edl * (rc[:, None] * hu - rs[:, None] * hw) + tl.dot(tl.trans(ic * wm), v2, input_precision=DOT_PREC)
                hw_n = edl * (rs[:, None] * hu + rc[:, None] * hw) + tl.dot(tl.trans(is_ * wm), v2, input_precision=DOT_PREC)
                hu = hu_n
                hw = hw_n
PBLK = 64

def _next_pow2(n):
    return 1 << (n - 1).bit_length()

def ms_ssd_build_tables(rho, theta, c_cos, c_sin, chunk, device):
    RP = max(16, _next_pow2(rho.shape[1]))
    return _build_tables(rho, theta, c_cos, c_sin, chunk, RP, device)

def ms_ssd_build_tables_fused(rho, theta, c_cos, c_sin, chunk, device):
    K, r = rho.shape
    C = chunk
    RP = max(16, _next_pow2(r))
    f32 = dict(device=device, dtype=torch.float32)
    ftab = torch.empty(K, C, **f32)
    Ao = torch.empty(K, C, RP, **f32)
    Bo = torch.empty(K, C, RP, **f32)
    Ic = torch.empty(K, C, RP, **f32)
    Is = torch.empty(K, C, RP, **f32)
    rc = torch.empty(K, RP, **f32)
    rs = torch.empty(K, RP, **f32)
    Tc = torch.empty(K, C, RP, **f32)
    Ts = torch.empty(K, C, RP, **f32)
    _table_builder_kernel[K,](rho.detach().float().contiguous(), theta.detach().float().contiguous(), c_cos.detach().float().contiguous(), c_sin.detach().float().contiguous(), ftab, Ao, Bo, Ic, Is, rc, rs, Tc, Ts, r, C=C, RP=RP, num_warps=1)
    return (ftab, Ao, Bo, Ic, Is, rc, rs, Tc, Ts)

def ms_ssd_forward(v, w, g_r, dt, rho, theta, c_cos, c_sin, chunk=64, dot_precision='ieee', tables=None, num_warps=4, store_states=False):
    if not HAS_TRITON:
        raise RuntimeError('triton not available; use ms_ssd_torch_chunked')
    assert v.is_cuda and v.dim() == 4
    B, L, K, P = v.shape
    C = chunk
    r = rho.shape[1]
    per_mode = w.dim() == 4
    per_mode_dt = dt.dim() == 4
    gshape = (B, L, K, r) if per_mode else (B, L, K)
    dtshape = (B, L, K, r) if per_mode_dt else (B, L, K)
    assert w.shape == gshape and g_r.shape == gshape and (dt.shape == dtshape)
    assert not (per_mode_dt and (not per_mode)), 'per-mode clock requires per-mode gates'
    assert rho.shape == (K, r)
    if per_mode and os.environ.get('MS_SSD_FWD_BAND', '0') == '1':
        from ms_ssd_fwd_band import ms_ssd_forward_band
        return ms_ssd_forward_band(v, w, g_r, dt, rho, theta, c_cos, c_sin, chunk=chunk, dot_precision=dot_precision, tables=tables, num_warps=num_warps, store_states=store_states)
    v = v.contiguous()
    w = w.contiguous()
    g_r = g_r.contiguous()
    dt = dt.contiguous()
    RP = max(16, _next_pow2(r))
    PP = max(16, _next_pow2(P))
    if tables is None:
        tables = ms_ssd_build_tables_fused(rho, theta, c_cos, c_sin, C, v.device)
    ftab, Ao, Bo, Ic, Is, rc, rs = tables[:7]
    assert Ao.shape == (K, C, RP)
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
        import os as _os
        _sm90 = torch.cuda.get_device_capability()[0] >= 9
        _P = int(pb)
        _STAGES = {(True, 20): 3, (True, 48): 2, (False, 20): 2}
        _fw = int(_os.environ.get('MS_SSD_FW_WARPS', 8))
        _fs = int(_os.environ.get('MS_SSD_FW_STAGES', _STAGES.get((_sm90, _P), 2)))
        common = dict(C=C, PP=PPb, RP=RP, DOT_PREC=dot_precision, STORE_H=store_states, num_warps=_fw, num_stages=_fs)
        if per_mode:
            dt_s = (dt.stride(0), dt.stride(1), dt.stride(2)) if not per_mode_dt else (0, 0, 0)
            _ms_ssd_fwd_pm_kernel[grid](vb, w, g_r, dt, yb, hb, Ao, Bo, Ic, Is, rc, rs, K, L, vb.stride(0), vb.stride(1), vb.stride(2), vb.stride(3), dt_s[0], dt_s[1], dt_s[2], w.stride(0), w.stride(1), w.stride(2), w.stride(3), pb, r, nchunk, PM_DT=per_mode_dt, **common)
        else:
            _ms_ssd_fwd_kernel[grid](vb, w, g_r, dt, yb, hb, ftab, Ao, Bo, Ic, Is, rc, rs, K, L, vb.stride(0), vb.stride(1), vb.stride(2), vb.stride(3), w.stride(0), w.stride(1), w.stride(2), pb, nchunk, **common)
        h_blocks.append(hb)
    if store_states:
        return (y, h_blocks)
    return y
if __name__ == '__main__':
    torch.manual_seed(0)
    B, L, K, r, P = (2, 96, 3, 2, 4)
    v = torch.randn(B, L, K, P)
    w = torch.rand(B, L, K)
    g = torch.rand(B, L, K)
    dt = torch.rand(B, L, K) * 0.1 + 0.01
    rho = torch.rand(K, r) * 0.45 + 0.5
    th = torch.randn(K, r)
    cc = torch.randn(K, r) * 0.5
    cs = torch.randn(K, r) * 0.5
    ref = ms_ssd_reference(v, w, g, dt, rho, th, cc, cs)
    got = ms_ssd_torch_chunked(v, w, g, dt, rho, th, cc, cs, chunk=32)
    rel = (got.double() - ref).abs().max().item() / ref.abs().max().item()
    print(f'smoke torch_chunked vs ref rel={rel:.3e}')
