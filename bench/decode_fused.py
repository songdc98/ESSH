from __future__ import annotations
import math
import torch
import torch.nn.functional as F
try:
    import torch._dynamo as _dynamo
    for _attr, _val in (('recompile_limit', 128), ('cache_size_limit', 128), ('accumulated_recompile_limit', 4096), ('accumulated_cache_size_limit', 4096)):
        if hasattr(_dynamo.config, _attr) and getattr(_dynamo.config, _attr) < _val:
            setattr(_dynamo.config, _attr, _val)
except Exception:
    pass

def _pack_ssm_layer(blk, K: int) -> dict:
    m = blk.mixer
    P, r = (m.P, m.r)
    dev = m.in_proj.weight.device
    wdtype = m.in_proj.weight.dtype
    Kr = K * r
    c_rows = Kr if m.per_mode_clock else K
    g_rows = Kr if m.per_mode_gates else K
    w_cat = torch.cat([m.in_proj.weight[:K * P], m.dt_proj.weight[:c_rows], m.write_gate.weight[:g_rows], m.read_gate.weight[:g_rows]], dim=0).contiguous()
    b_cat = torch.cat([torch.zeros(K * P, device=dev, dtype=wdtype), m.dt_bias[:c_rows].to(wdtype), m.write_gate.bias[:g_rows].to(wdtype), m.read_gate.bias[:g_rows].to(wdtype)], dim=0).contiguous()
    with torch.no_grad():
        rho_dec = torch.sigmoid(-m.rho_raw[:K].float())
        theta64 = m.theta[:K].detach().double().reshape(Kr)
        rot = torch.stack([torch.cos(theta64), torch.sin(theta64)], dim=-1)
        cc = m.c_cos[:K].detach().float().reshape(Kr)
        cs = m.c_sin[:K].detach().float().reshape(Kr)
        lam_cc = None
        if getattr(m, 'trap', 'none') == 'mode':
            lam_cc = m.trap_lam[:K].detach().float() * m.c_cos[:K].detach().float()
        v_g = m.v_blend_g[:K].detach().view(1, K, 1) if getattr(m, 'bc_norm_blend', False) else None
    return dict(kind='ssm', K=K, P=P, r=r, Kr=Kr, per_mode_clock=bool(m.per_mode_clock), per_mode_gates=bool(m.per_mode_gates), w_cat=w_cat, b_cat=b_cat, rho_dec=rho_dec.reshape(Kr) if m.per_mode_clock else rho_dec, cc=cc, cs=cs, lam_cc=lam_cc, v_blend_g=v_g, theta64=theta64, rot=rot, w_out=m.out_proj.weight[:, :K * P].contiguous(), n1w=blk.norm1.weight, n1eps=blk.norm1.eps, n2w=blk.norm2.weight, n2eps=blk.norm2.eps, w_gu=torch.cat([blk.ffn.w_gate.weight, blk.ffn.w_up.weight], dim=0).contiguous(), w_dn=blk.ffn.w_down.weight, d_ff=blk.ffn.w_gate.weight.shape[0], sqrtK=math.sqrt(K))

def _pack_swa_layer(blk) -> dict:
    hd = blk.hd
    inv64 = blk.rope_inv.detach().double()
    rot = torch.stack([torch.cos(inv64), torch.sin(inv64)], dim=-1)
    return dict(kind='swa', H=blk.n_heads, hd=hd, W=blk.window, w_qkv=blk.qkv.weight, w_o=blk.o.weight, inv64=inv64, rot=rot, n1w=blk.norm1.weight, n1eps=blk.norm1.eps, n2w=blk.norm2.weight, n2eps=blk.norm2.eps, w_gu=torch.cat([blk.ffn.w_gate.weight, blk.ffn.w_up.weight], dim=0).contiguous(), w_dn=blk.ffn.w_down.weight)

def _rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    dtype = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return (xf * w.float()).to(dtype)

class FusedV2Decoder:

    def __init__(self, model, K: int, resync_every: int=1024, phasor_dtype: torch.dtype=torch.float64) -> None:
        self.model = model
        self.K = K
        self.resync_every = int(resync_every)
        self.packs = []
        self.ssm_idx, self.swa_idx = ([], [])
        from block_v2 import SWABlock
        for blk in model.blocks:
            if isinstance(blk, SWABlock):
                self.swa_idx.append(len(self.packs))
                self.packs.append(_pack_swa_layer(blk))
            else:
                self.ssm_idx.append(len(self.packs))
                self.packs.append(_pack_ssm_layer(blk, K))
        dev = next(model.parameters()).device
        n_ssm = len(self.ssm_idx)
        Kr = self.packs[self.ssm_idx[0]]['Kr']
        self.theta64 = torch.stack([self.packs[i]['theta64'] for i in self.ssm_idx]).to(dev)
        self.rot_theta = torch.stack([self.packs[i]['rot'] for i in self.ssm_idx]).to(dev)
        self.cc_all = torch.stack([self.packs[i]['cc'] for i in self.ssm_idx]).to(dev)
        self.cs_all = torch.stack([self.packs[i]['cs'] for i in self.ssm_idx]).to(dev)
        self.pdtype = phasor_dtype
        self.z = torch.zeros(n_ssm, Kr, 2, device=dev, dtype=phasor_dtype)
        if self.swa_idx:
            self.rope64 = torch.stack([self.packs[i]['inv64'] for i in self.swa_idx]).to(dev)
            self.rot_rope = torch.stack([self.packs[i]['rot'] for i in self.swa_idx]).to(dev)
            self.zr = torch.zeros(len(self.swa_idx), self.rope64.shape[1], 2, device=dev, dtype=phasor_dtype)
        else:
            self.rope64 = self.rot_rope = self.zr = None
        self.rot_theta = self.rot_theta.to(phasor_dtype)
        if self.rot_rope is not None:
            self.rot_rope = self.rot_rope.to(phasor_dtype)
        self.resync(0)
        self._compiled = None

    @torch.no_grad()
    def resync(self, t: int) -> None:
        ang = self.theta64 * float(t)
        self.z.copy_(torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1).to(self.pdtype))
        if self.zr is not None:
            angr = self.rope64 * float(t)
            self.zr.copy_(torch.stack([torch.cos(angr), torch.sin(angr)], dim=-1).to(self.pdtype))

    def step(self, tokens: torch.Tensor, layers: list, slot: torch.Tensor, mask: torch.Tensor | None=None):
        model = self.model
        z32 = self.z.to(torch.float32)
        zc, zs = (z32[..., 0], z32[..., 1])
        cpos = torch.stack([self.cc_all * zc - self.cs_all * zs, self.cc_all * zs + self.cs_all * zc], dim=-1)
        if self.zr is not None:
            zr32 = self.zr.to(torch.float32)
        x = model.emb(tokens)
        si = wi = 0
        for pk, st in zip(self.packs, layers):
            if pk['kind'] == 'ssm':
                x = x + self._ssm_step(pk, st, _rmsnorm(x, pk['n1w'], pk['n1eps']), z32[si], cpos[si])
                si += 1
            else:
                x = x + self._swa_step(pk, st, _rmsnorm(x, pk['n1w'], pk['n1eps']), zr32[wi], slot, mask)
                wi += 1
            h = _rmsnorm(x, pk['n2w'], pk['n2eps'])
            gu = F.linear(h, pk['w_gu'])
            g, u = gu.split(pk['w_gu'].shape[0] // 2, dim=-1)
            x = x + F.linear(F.silu(g) * u, pk['w_dn'])
        rc, rs = (self.rot_theta[..., 0], self.rot_theta[..., 1])
        c, s = (self.z[..., 0], self.z[..., 1])
        self.z.copy_(torch.stack([c * rc - s * rs, c * rs + s * rc], dim=-1))
        if self.zr is not None:
            rrc, rrs = (self.rot_rope[..., 0], self.rot_rope[..., 1])
            cr, sr = (self.zr[..., 0], self.zr[..., 1])
            self.zr.copy_(torch.stack([cr * rrc - sr * rrs, cr * rrs + sr * rrc], dim=-1))
        return model.head(_rmsnorm(x, model.norm_f.weight, model.norm_f.eps))

    def _ssm_step(self, pk, st, u, z_l, cpos_l):
        B = u.shape[0]
        K, P, r, Kr = (pk['K'], pk['P'], pk['r'], pk['Kr'])
        lin = F.linear(u, pk['w_cat'], pk['b_cat'])
        v = lin[:, :K * P].view(B, K, P)
        rest = lin[:, K * P:]
        c_rows = Kr if pk['per_mode_clock'] else K
        g_rows = Kr if pk['per_mode_gates'] else K
        dtl = rest[:, :c_rows]
        wgl = rest[:, c_rows:c_rows + g_rows]
        rgl = rest[:, c_rows + g_rows:]
        if pk['v_blend_g'] is not None:
            vn = v * torch.rsqrt(v.float().pow(2).mean(-1, keepdim=True) + 1e-06).to(v.dtype)
            v = v + pk['v_blend_g'] * (vn - v)
        if pk['per_mode_clock']:
            decay = torch.sigmoid(-dtl.float()) * pk['rho_dec']
        else:
            decay = (torch.sigmoid(-dtl.float()).unsqueeze(-1) * pk['rho_dec']).reshape(B, Kr)
        w_g = 2.0 * torch.sigmoid(wgl).float()
        r_g = 2.0 * torch.sigmoid(rgl).float()
        if not pk['per_mode_gates']:
            w_g = w_g.repeat_interleave(r, dim=-1)
            r_g = r_g.repeat_interleave(r, dim=-1)
        Bvec = z_l.unsqueeze(0) * w_g.unsqueeze(-1)
        Cvec = cpos_l.unsqueeze(0) * r_g.unsqueeze(-1)
        v_f = v.float()
        v_h = v_f.unsqueeze(2).expand(B, K, r, P).reshape(B, Kr, P)
        hK = st['h'][:, :Kr]
        hK.mul_(decay.unsqueeze(-1).unsqueeze(-1))
        hK.add_(Bvec.unsqueeze(-1) * v_h.unsqueeze(2))
        y = (Cvec.unsqueeze(-1) * hK).sum(2).view(B, K, r, P).sum(2)
        if pk['lam_cc'] is not None:
            coef = (pk['lam_cc'] * (r_g * w_g).view(B, K, r)).sum(-1)
            y = y - coef.unsqueeze(-1) * v_f
        y = y / pk['sqrtK']
        y = y.reshape(B, K * P).to(pk['w_out'].dtype)
        return F.linear(y, pk['w_out'])

    def _swa_step(self, pk, st, h, zr_l, slot, mask):
        B = h.shape[0]
        H, hd, W = (pk['H'], pk['hd'], pk['W'])
        q, k, v = F.linear(h, pk['w_qkv']).view(B, 1, 3, H, hd).permute(2, 0, 3, 1, 4).unbind(0)
        cos = zr_l[:, 0].reshape(1, 1, 1, -1)
        sin = zr_l[:, 1].reshape(1, 1, 1, -1)

        def rope(u):
            u1, u2 = u.float().view(B, H, 1, hd // 2, 2).unbind(-1)
            return torch.stack([u1 * cos - u2 * sin, u1 * sin + u2 * cos], dim=-1).view(B, H, 1, hd).to(u.dtype)
        q, k = (rope(q), rope(k))
        st['k'].index_copy_(2, slot, k)
        st['v'].index_copy_(2, slot, v)
        y = F.scaled_dot_product_attention(q, st['k'], st['v'], attn_mask=mask)
        return F.linear(y.transpose(1, 2).reshape(B, H * hd), pk['w_o'])

    def make_step_fn(self, tokens, layers, slot, mask=None, compiled=True):
        if compiled and self._compiled is None:
            self._compiled = torch.compile(self.step)
        fn = self._compiled if compiled else self.step
        return lambda: fn(tokens, layers, slot, mask)

    @torch.no_grad()
    def generate_logits(self, toks, layers, t0: int=0, compiled=False):
        dev = toks.device
        outs = []
        W = None
        for i in self.swa_idx:
            W = self.packs[i]['W']
        fn = self.step
        if compiled:
            if self._compiled is None:
                self._compiled = torch.compile(self.step)
            fn = self._compiled
        self.resync(t0)
        slot = torch.zeros(1, device=dev, dtype=torch.long)
        for i in range(toks.shape[1]):
            t = t0 + i
            if t > t0 and t % self.resync_every == 0:
                self.resync(t)
            mask = None
            if W is not None:
                slot.fill_(t % W)
                live = t + 1
                if live < W:
                    mask = (torch.arange(W, device=dev) < live).view(1, 1, 1, W)
            outs.append(fn(toks[:, i], layers, slot, mask))
        return torch.stack(outs, dim=1)

@torch.no_grad()
def drift_check(decoder: FusedV2Decoder, steps: int=1024) -> dict:
    decoder.resync(0)
    z = decoder.z.clone()
    z32 = decoder.z.to(torch.float32).clone()
    rot = decoder.rot_theta
    rot32 = rot.to(torch.float32)
    for _ in range(steps):
        c, s = (z[..., 0], z[..., 1])
        rc, rs = (rot[..., 0], rot[..., 1])
        z = torch.stack([c * rc - s * rs, c * rs + s * rc], dim=-1)
        c, s = (z32[..., 0], z32[..., 1])
        rc, rs = (rot32[..., 0], rot32[..., 1])
        z32 = torch.stack([c * rc - s * rs, c * rs + s * rc], dim=-1)
    ang = decoder.theta64 * float(steps)
    exact = torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1)
    err = (z.double() - exact).abs().max().item()
    err32 = (z32.double() - exact).abs().max().item()
    decoder.resync(0)
    return {'steps': steps, 'drift_fp64': err, 'drift_fp32': err32, 'tol': 1e-05, 'pass': bool(err <= 1e-05)}
