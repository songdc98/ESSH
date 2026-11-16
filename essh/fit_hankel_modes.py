import argparse
import json
import numpy as np
import torch

def _hankel_matvec(V, hf, L):
    W = torch.flip(V, dims=[0])
    Wp = torch.zeros(2 * L, V.shape[1], dtype=V.dtype)
    Wp[:L] = W
    Y = torch.fft.irfft(hf[:, None] * torch.fft.rfft(Wp, dim=0), n=2 * L, dim=0)
    return Y[:L]

def hankel_topk(L, K=32, oversample=16, iters=60, tol=1e-11, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.arange(2, 2 * L + 1, dtype=torch.float64)
    h = 2.0 / (q ** 3 - q)
    ms = torch.arange(-(L - 1), L, dtype=torch.long)
    tv = h[ms + L - 1]
    c = torch.zeros(2 * L, dtype=torch.float64)
    c[:L] = tv[L - 1:]
    c[L + 1:] = tv[:L - 1]
    hf = torch.fft.rfft(c)
    Q, _ = torch.linalg.qr(torch.randn(L, K + oversample, dtype=torch.float64, generator=g))
    sig = None
    for it in range(iters):
        Q, _ = torch.linalg.qr(_hankel_matvec(Q, hf, L))
        if (it + 1) % 15 == 0 or it == iters - 1:
            ZQ = _hankel_matvec(Q, hf, L)
            ev, Vr = torch.linalg.eigh(Q.T @ ZQ)
            idx = torch.argsort(ev, descending=True)
            ev, Vr = (ev[idx], Vr[:, idx])
            Q = Q @ Vr
            ZQ = _hankel_matvec(Q, hf, L)
            res = (ZQ[:, :K] - Q[:, :K] * ev[:K]).norm(dim=0) / ev[:K].abs()
            sig = ev[:K]
            if res.max() < tol:
                break
    return (sig.numpy(), Q[:, :K].T.numpy())

def matrix_pencil_poles(signal, r, pencil=512):
    L = signal.shape[0]
    Y = np.lib.stride_tricks.sliding_window_view(signal, pencil + 1)[:L - pencil]
    Y0, Y1 = (Y[:, :-1], Y[:, 1:])
    U, s, Vh = np.linalg.svd(Y0, full_matrices=False)
    M = U[:, :r].conj().T @ Y1 @ Vh[:r].conj().T / s[:r, None]
    return np.linalg.eigvals(M)

def fit_channel(f, r):
    poles = matrix_pencil_poles(f, r)
    mags = np.abs(poles).clip(1e-06, 1 - 0.0001)
    angles = np.angle(poles)
    z = mags * np.exp(1j * angles)
    V = np.power(z[None, :], np.arange(f.shape[0])[:, None])
    coeffs, *_ = np.linalg.lstsq(V, f.astype(complex), rcond=None)
    rel = float(np.linalg.norm(f - (V @ coeffs).real) / np.linalg.norm(f))
    return (mags, angles, coeffs, rel)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--L', type=int, default=2048)
    ap.add_argument('--K', type=int, default=32)
    ap.add_argument('--r', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    _, phi = hankel_topk(a.L, a.K, seed=a.seed)
    out = {'rho': [], 'theta': [], 'c_cos': [], 'c_sin': [], 'fit_rel_l2': []}
    for k in range(a.K):
        with np.errstate(all='ignore'):
            mags, angles, coeffs, rel = fit_channel(phi[k], a.r)
        out['rho'].append(mags.tolist())
        out['theta'].append(angles.tolist())
        out['c_cos'].append(coeffs.real.tolist())
        out['c_sin'].append(coeffs.imag.tolist())
        out['fit_rel_l2'].append(rel)
    json.dump(out, open(a.out, 'w'))
    rels = np.array(out['fit_rel_l2'])
    print(f'{a.out}: fit rel-L2 max over channels 1-8 {rels[:8].max():.3f}, median {np.median(rels):.3f}')
if __name__ == '__main__':
    main()
