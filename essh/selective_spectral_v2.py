from __future__ import annotations
import json
import math
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
_MS_SSD_PATHS = [str(Path(__file__).resolve().parent.parent / 'ms_ssd'), str(Path(__file__).resolve().parent / 'ms_ssd')]

def _import_ms_ssd():
    import sys
    for p in _MS_SSD_PATHS:
        if p not in sys.path and Path(p).is_dir():
            sys.path.insert(0, p)
    from ms_ssd_bwd import ms_ssd
    return ms_ssd

class SelectiveSpectralV2(nn.Module):

    def __init__(self, d_model: int, k_max: int=32, r_modes: int=8, head_dim: int | None=None, use_zgate: bool=True, use_conv: bool=True, conv_width: int=4, chunk_size: int=64, backend: str='replicated', per_mode_gates: bool=False, phase_selective: bool=False, phase_offset: bool=False, gated_norm: bool=False, bc_norm: bool=False, bc_norm_skip: int=0, bc_norm_blend: bool=False, trap: str='none', per_mode_clock: bool=False, zoh_phase: bool=False, dim_write_gate: bool=False, mimo_readout: bool=False, gate_conv: bool=False, mixer_slice_grad_scale: float=1.0) -> None:
        super().__init__()
        self.mixer_slice_grad_scale = float(mixer_slice_grad_scale)
        if per_mode_gates and phase_selective:
            raise ValueError('phase_selective supersedes per_mode_gates')
        if backend not in ('replicated', 'ms_ssd'):
            raise ValueError(f'unknown backend {backend!r}')
        self.backend = backend
        self.per_mode_clock = per_mode_clock
        self.zoh_phase = zoh_phase
        self.dim_write_gate = dim_write_gate
        self.mimo_readout = mimo_readout
        self.gate_conv = gate_conv
        if mimo_readout and backend != 'replicated':
            raise NotImplementedError('mimo_readout needs the replicated backend')
        if zoh_phase and backend != 'replicated':
            raise NotImplementedError('zoh_phase needs the replicated backend')
        if zoh_phase and (phase_selective or phase_offset):
            raise ValueError('zoh_phase is incompatible with phase paths')
        self.d_model = d_model
        self.k_max = k_max
        self.r = r_modes
        self.P = head_dim if head_dim is not None else d_model // k_max
        if head_dim is None and d_model % k_max:
            raise ValueError('d_model must divide by k_max when head_dim unset')
        self.use_zgate = use_zgate
        self.use_conv = use_conv
        self.chunk_size = chunk_size
        self.per_mode_gates = per_mode_gates
        self.phase_selective = phase_selective
        self.phase_offset = phase_offset
        self.gated_norm = gated_norm
        H, P, r = (k_max, self.P, r_modes)
        gate_rows = H * r if per_mode_gates else H
        proj_mult = 2 if use_zgate else 1
        self.in_proj = nn.Linear(d_model, proj_mult * H * P, bias=False)
        if use_conv:
            self.conv1d = nn.Conv1d(H * P, H * P, conv_width, groups=H * P, padding=conv_width - 1, bias=True)
        clock_rows = H * r if per_mode_clock else H
        self.dt_proj = nn.Linear(d_model, clock_rows, bias=False)
        self.dt_bias = nn.Parameter(torch.full((clock_rows,), -3.0))
        if dim_write_gate:
            self.dim_gate = nn.Linear(d_model, H * P, bias=True)
            nn.init.zeros_(self.dim_gate.weight)
            nn.init.zeros_(self.dim_gate.bias)
        if mimo_readout:
            self.mode_mix = nn.Parameter(torch.ones(H, r, P))
        if gate_conv:
            self.gctx = nn.Conv1d(d_model, d_model, 4, groups=d_model, padding=3, bias=False)
            nn.init.zeros_(self.gctx.weight)
            with torch.no_grad():
                self.gctx.weight[:, 0, -1] = 1.0
        self.rho_raw = nn.Parameter(torch.full((H, r), math.log(math.expm1(0.01))))
        self.theta = nn.Parameter(torch.zeros(H, r))
        self.c_cos = nn.Parameter(torch.zeros(H, r))
        self.c_sin = nn.Parameter(torch.zeros(H, r))
        if phase_selective:
            self.write_vec = nn.Linear(d_model, 2 * H * r, bias=False)
            self.read_vec = nn.Linear(d_model, 2 * H * r, bias=False)
            nn.init.zeros_(self.write_vec.weight)
            nn.init.zeros_(self.read_vec.weight)
            b_base = torch.zeros(H, r, 2)
            b_base[..., 0] = 1.0
            self.b_base = nn.Parameter(b_base)
        else:
            self.write_gate = nn.Linear(d_model, gate_rows, bias=True)
            self.read_gate = nn.Linear(d_model, gate_rows, bias=True)
            nn.init.zeros_(self.write_gate.weight)
            nn.init.zeros_(self.write_gate.bias)
            nn.init.zeros_(self.read_gate.weight)
            nn.init.zeros_(self.read_gate.bias)
        if phase_offset:
            self.phase_w = nn.Linear(d_model, H * r, bias=False)
            self.phase_r = nn.Linear(d_model, H * r, bias=False)
            nn.init.zeros_(self.phase_w.weight)
            nn.init.zeros_(self.phase_r.weight)
        self.bc_norm = bc_norm
        self.bc_norm_skip = int(bc_norm_skip)
        self.bc_norm_blend = bool(bc_norm_blend)
        if bc_norm_blend:
            self.v_blend_g = nn.Parameter(torch.zeros(k_max))
        self.trap = str(trap or 'none')
        if self.trap == 'mode':
            self.trap_lam = nn.Parameter(torch.full((H, r), 0.5))
        elif self.trap == 'token':
            self.lam_gate = nn.Linear(d_model, H * r, bias=True)
            nn.init.zeros_(self.lam_gate.weight)
            nn.init.zeros_(self.lam_gate.bias)
        elif self.trap != 'none':
            raise ValueError(f'trap={trap!r}')
        if bc_norm:
            self.v_norm_g = nn.Parameter(torch.ones(k_max))
        if gated_norm:
            self.out_norm_w = nn.Parameter(torch.ones(H * P))
        nn.init.zeros_(self.dt_proj.weight)
        self.out_proj = nn.Linear(H * P, d_model, bias=False)

    def _gs(self, t: torch.Tensor) -> torch.Tensor:
        a = self._gs_a
        return t if a >= 1.0 else t * a + t.detach() * (1.0 - a)

    def init_from_fits(self, fits_path: str | Path) -> None:
        data = json.loads(Path(fits_path).read_text())
        with torch.no_grad():
            rho = torch.tensor(data['rho'])[:self.k_max, :self.r].clamp(0.0001, 1 - 0.0001)
            self.rho_raw.copy_(torch.log(torch.expm1(-torch.log(rho))))
            self.theta.copy_(torch.tensor(data['theta'])[:self.k_max, :self.r])
            self.c_cos.copy_(torch.tensor(data['c_cos'])[:self.k_max, :self.r])
            self.c_sin.copy_(torch.tensor(data['c_sin'])[:self.k_max, :self.r])

    def _positional(self, L: int, K: int, device):
        t = torch.arange(L, device=device, dtype=torch.float32)
        ang = self.theta[:K].unsqueeze(-1) * t.view(1, 1, L)
        return (torch.cos(ang), torch.sin(ang))

    def forward(self, x: torch.Tensor, capacity: int | None=None, dw: int | None=None) -> torch.Tensor:
        Bsz, L, _ = x.shape
        dw = x.shape[-1] if dw is None else dw
        K = self.k_max if capacity is None else max(1, min(self.k_max, int(capacity)))
        P, r = (self.P, self.r)
        self._gs_a = self.mixer_slice_grad_scale if self.training and K < self.k_max else 1.0
        if self.use_zgate:
            HP = self.k_max * P
            w = torch.cat([self.in_proj.weight[:K * P, :dw], self.in_proj.weight[HP:HP + K * P, :dw]], dim=0)
            vz = F.linear(x, w)
            v, z = vz.chunk(2, dim=-1)
        else:
            v, z = (F.linear(x, self._gs(self.in_proj.weight[:K * P, :dw])), None)
        if self.use_conv:
            w_conv = self.conv1d.weight[:K * P]
            b_conv = self.conv1d.bias[:K * P]
            v = F.conv1d(v.transpose(1, 2), w_conv, b_conv, groups=K * P, padding=self.conv1d.padding[0])[..., :L].transpose(1, 2)
        v = v.view(Bsz, L, K, P)
        if self.bc_norm_blend:
            vn = v * torch.rsqrt(v.float().pow(2).mean(-1, keepdim=True) + 1e-06).to(v.dtype)
            g = self._gs(self.v_blend_g[:K]).view(1, 1, K, 1)
            v = v + g * (vn - v)
        elif self.bc_norm:
            s = min(self.bc_norm_skip, K)
            vn = v * torch.rsqrt(v.float().pow(2).mean(-1, keepdim=True) + 1e-06).to(v.dtype) * self.v_norm_g[:K].view(1, 1, K, 1)
            v = vn if s == 0 else torch.cat([v[:, :, :s], vn[:, :, s:]], dim=2)
        if self.dim_write_gate:
            s_dim = 2.0 * torch.sigmoid(F.linear(x, self.dim_gate.weight[:K * P], self.dim_gate.bias[:K * P]))
            v = v * s_dim.view(Bsz, L, K, P)
        xg = x
        if self.gate_conv:
            xg = self.gctx(x.transpose(1, 2))[..., :L].transpose(1, 2)
        c_rows = K * r if self.per_mode_clock else K
        clock = F.softplus(F.linear(xg, self._gs(self.dt_proj.weight[:c_rows, :dw])) + self._gs(self.dt_bias[:c_rows]))
        if self.phase_offset and self.backend != 'replicated':
            raise NotImplementedError('phase_offset needs the replicated backend')
        if self.phase_selective:
            if self.backend != 'replicated':
                raise NotImplementedError('phase_selective needs replicated backend')
            wb = F.linear(x, self.write_vec.weight[:2 * K * r]).view(Bsz, L, K * r, 2) + self.b_base[:K].reshape(1, 1, K * r, 2)
            cb = F.linear(x, self.read_vec.weight[:2 * K * r]).view(Bsz, L, K * r, 2) + torch.stack([self.c_cos[:K], self.c_sin[:K]], dim=-1).reshape(1, 1, K * r, 2)
        else:
            g_rows = K * r if self.per_mode_gates else K
            w_g = 2.0 * torch.sigmoid(F.linear(xg, self._gs(self.write_gate.weight[:g_rows, :dw]), self._gs(self.write_gate.bias[:g_rows])))
            r_g = 2.0 * torch.sigmoid(F.linear(xg, self._gs(self.read_gate.weight[:g_rows, :dw]), self._gs(self.read_gate.bias[:g_rows])))
        if self.backend == 'ms_ssd':
            ms_ssd = _import_ms_ssd()
            rho = torch.exp(-F.softplus(self._gs(self.rho_raw[:K])))
            if self.per_mode_gates:
                w_k = w_g.view(Bsz, L, K, r)
                r_k = r_g.view(Bsz, L, K, r)
            else:
                w_k, r_k = (w_g, r_g)
            clock_in = clock.view(Bsz, L, K, r) if self.per_mode_clock else clock
            if self.trap != 'none':
                if not self.per_mode_gates:
                    raise NotImplementedError('trap needs per-mode gates')
                if self.trap == 'token':
                    raise NotImplementedError('trap=token is disabled (next-token leak)')
                    lam = torch.sigmoid(F.linear(xg, self.lam_gate.weight[:K * r, :dw], self.lam_gate.bias[:K * r])).view(Bsz, L, K, r)
                    lam_nx = torch.cat([lam[:, 1:], lam[:, -1:]], dim=1)
                    w_in = w_k * (1.0 - lam + lam_nx)
                else:
                    lam_nx = self._gs(self.trap_lam[:K]).view(1, 1, K, r)
                    w_in = w_k
            else:
                w_in = w_k
            y = ms_ssd(v, w_in, r_k, clock_in, rho, self._gs(self.theta[:K]), self._gs(self.c_cos[:K]), self._gs(self.c_sin[:K]), chunk_size=self.chunk_size)
            if self.trap != 'none':
                coef = (lam_nx * self._gs(self.c_cos[:K]).view(1, 1, K, r) * r_k.float() * w_k.float()).sum(-1, keepdim=True)
                y = y - (coef * v.float()).to(y.dtype)
        else:
            if getattr(self, 'trap', 'none') != 'none':
                raise NotImplementedError('trap needs the ms_ssd backend')
            from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
            c_mode = F.softplus(self.rho_raw[:K])
            if self.per_mode_clock:
                dt_eff = clock.view(Bsz, L, K, r) + c_mode
            else:
                dt_eff = clock.unsqueeze(-1) + c_mode
            dt_h = dt_eff.reshape(Bsz, L, K * r)
            cos_m, sin_m = self._positional(L, K, x.device)
            if self.phase_selective:
                cos_h = cos_m.reshape(K * r, L).transpose(0, 1).view(1, L, K * r)
                sin_h = sin_m.reshape(K * r, L).transpose(0, 1).view(1, L, K * r)
                b1, b2 = wb.unbind(-1)
                c1, c2 = cb.unbind(-1)
                Bmat = torch.stack([b1 * cos_h - b2 * sin_h, b1 * sin_h + b2 * cos_h], dim=-1).to(v.dtype)
                Cmat = torch.stack([c1 * cos_h - c2 * sin_h, c1 * sin_h + c2 * cos_h], dim=-1).to(v.dtype)
            else:
                if self.per_mode_gates:
                    w_h, r_h = (w_g, r_g)
                else:
                    w_h = w_g.repeat_interleave(r, dim=-1)
                    r_h = r_g.repeat_interleave(r, dim=-1)
                if self.phase_offset:
                    t = torch.arange(L, device=x.device, dtype=torch.float32)
                    base = self.theta[:K].reshape(1, 1, K * r) * t.view(1, L, 1)
                    aw = base + math.pi * torch.tanh(F.linear(x, self.phase_w.weight[:K * r]))
                    ar = base + math.pi * torch.tanh(F.linear(x, self.phase_r.weight[:K * r]))
                    cw, sw = (torch.cos(aw), torch.sin(aw))
                    cr_, sr_ = (torch.cos(ar), torch.sin(ar))
                    cc = self.c_cos[:K].reshape(1, 1, K * r)
                    cs = self.c_sin[:K].reshape(1, 1, K * r)
                    Bmat = (torch.stack([cw, sw], dim=-1) * w_h.unsqueeze(-1)).to(v.dtype)
                    Cmat = (torch.stack([cc * cr_ - cs * sr_, cc * sr_ + cs * cr_], dim=-1) * r_h.unsqueeze(-1)).to(v.dtype)
                elif self.zoh_phase:
                    c0 = F.softplus(torch.tensor(-3.0, device=x.device, dtype=torch.float32))
                    ck = clock.float().view(Bsz, L, K, r).mean(-1) if self.per_mode_clock else clock.float()
                    q = (torch.cumsum(ck, dim=1) - ck) / c0
                    ang = self.theta[:K].view(1, 1, K, r) * q.unsqueeze(-1)
                    cos_q = torch.cos(ang).reshape(Bsz, L, K * r)
                    sin_q = torch.sin(ang).reshape(Bsz, L, K * r)
                    cc = self.c_cos[:K].reshape(1, 1, K * r)
                    cs = self.c_sin[:K].reshape(1, 1, K * r)
                    Bmat = (torch.stack([cos_q, sin_q], dim=-1) * w_h.unsqueeze(-1)).to(v.dtype)
                    Cmat = (torch.stack([cc * cos_q - cs * sin_q, cc * sin_q + cs * cos_q], dim=-1) * r_h.unsqueeze(-1)).to(v.dtype)
                else:
                    b_pos = torch.stack([cos_m, sin_m], dim=-1)
                    c_pos = torch.stack([self.c_cos[:K].unsqueeze(-1) * cos_m - self.c_sin[:K].unsqueeze(-1) * sin_m, self.c_cos[:K].unsqueeze(-1) * sin_m + self.c_sin[:K].unsqueeze(-1) * cos_m], dim=-1)
                    Bmat = (b_pos.permute(2, 0, 1, 3).reshape(1, L, K * r, 2) * w_h.unsqueeze(-1)).to(v.dtype)
                    Cmat = (c_pos.permute(2, 0, 1, 3).reshape(1, L, K * r, 2) * r_h.unsqueeze(-1)).to(v.dtype)
            v_h = v.unsqueeze(3).expand(Bsz, L, K, r, P).reshape(Bsz, L, K * r, P)
            x_in = (v_h / dt_h.unsqueeze(-1)).to(v.dtype)
            A = -torch.ones(K * r, device=x.device)
            y = mamba_chunk_scan_combined(x_in, dt_h, A, Bmat, Cmat, chunk_size=self.chunk_size)
            if self.mimo_readout:
                y = (y.view(Bsz, L, K, r, P) * self.mode_mix[:K]).sum(3)
            else:
                y = y.view(Bsz, L, K, r, P).sum(3)
        if self.use_zgate:
            y = y * F.silu(z.view(Bsz, L, K, P))
        if self.gated_norm:
            yf = y.reshape(Bsz, L, K * P).float()
            yf = yf * torch.rsqrt(yf.square().mean(-1, keepdim=True) + 1e-05)
            y = (yf * self.out_norm_w[:K * P].float()).to(y.dtype).view(Bsz, L, K, P)
        else:
            y = y / math.sqrt(K)
        if getattr(self, 'capture_channel_energy', False):
            with torch.no_grad():
                W = self.out_proj.weight[:dw, :K * P].view(-1, K, P).float()
                G = torch.einsum('dkp,dkq->kpq', W, W)
                yf = y.float()
                self.channel_energy = torch.einsum('blkp,kpq,blkq->k', yf, G, yf) / (Bsz * L)
        out = F.linear(y.reshape(Bsz, L, K * P), self._gs(self.out_proj.weight[:dw, :K * P]))
        return out

    def implied_filters(self, L: int, K: int | None=None) -> torch.Tensor:
        K = K or self.k_max
        with torch.no_grad():
            c_mode = F.softplus(self.rho_raw[:K]).double()
            dt0 = F.softplus(self.dt_bias[:K]).double().unsqueeze(-1) + c_mode
            rho = torch.exp(-dt0)
            tau = torch.arange(L, dtype=torch.float64, device=self.theta.device)
            ang = self.theta[:K].double().unsqueeze(-1) * tau.view(1, 1, L)
            mag = rho.unsqueeze(-1) ** tau.view(1, 1, L)
            phi = (self.c_cos[:K].double().unsqueeze(-1) * torch.cos(ang) - self.c_sin[:K].double().unsqueeze(-1) * torch.sin(ang)) * mag
            return phi.sum(dim=1)
