"""Quantics ranks of the objects behind a response function chi(q,w).

Two routes are compared on closed-form models, with dense arrays and the
exact ranks of the unfoldings (no cross interpolation, so no pivot luck):

  literal   the Lindhard integrand F(w,k,q), summed over k afterwards
  time      the one-particle g<(k,t), g>(k,t), their product in real
            space chi(r,t), and the result chi(q,w)

The rank of a cut is the number of singular values kept so that the
discarded tail is eps times the Frobenius norm.
"""
import numpy as np, time, sys

EPS = (1e-3, 1e-4, 1e-5)

def cut_ranks(T, order, shape_bits):
    """T has one axis per variable; shape_bits gives the bits of each one.
    order is a list of (variable, bit) with bit 0 the coarsest."""
    nb = sum(shape_bits)
    off = np.cumsum([0] + list(shape_bits))
    A = T.reshape((2,) * nb)
    perm = [off[v] + b for (v, b) in order]
    A = np.ascontiguousarray(A.transpose(perm))
    out = []
    for l in range(1, nb):
        M = A.reshape(2 ** l, -1)
        G = M @ M.conj().T if M.shape[0] <= M.shape[1] else M.conj().T @ M
        s2 = np.linalg.eigvalsh(G)[::-1].clip(min=0.0)
        tail = np.sqrt(np.cumsum(s2[::-1])[::-1])  # tail[i] = norm of s[i:]
        tot = tail[0]
        out.append([int(np.sum(tail > e * tot)) for e in EPS])
    return np.array(out)  # (cuts, eps)

def interleave(shape_bits, align="coarse"):
    """level by level, all variables; the longer ones keep extra bits at
    the fine end (coarse) or at the coarse end (fine)."""
    R = max(shape_bits)
    order = []
    for l in range(R):
        for v, r in enumerate(shape_bits):
            b = l if align == "coarse" else l - (R - r)
            if 0 <= b < r: order.append((v, b))
    return order

def blocks(shape_bits, groups):
    """groups: lists of variables; inside a group the bits are interleaved,
    the groups follow each other."""
    order = []
    for g in groups:
        sub = interleave([shape_bits[v] for v in g])
        order += [(g[v], b) for (v, b) in sub]
    return order

def report(name, T, shape_bits, orders):
    for oname, order in orders.items():
        t0 = time.time()
        r = cut_ranks(T, order, shape_bits)
        mx = r.max(axis=0)
        cost = (r.astype(float) ** 2).sum(axis=0) * 2
        print(f"  {name:28s} {oname:12s} entries {T.size:9.2e}  max rank "
              f"{mx[0]:5d} {mx[1]:5d} {mx[2]:5d}   sum 2r^2 at 1e-4 {cost[1]:9.2e}"
              f"   ({time.time()-t0:.0f} s)", flush=True)

# ---------------------------------------------------------------- models
def chain_two_band(k, m=0.3, t1=1.0, t2=0.6):
    h = np.zeros((len(k), 2, 2), dtype=complex)
    h[:, 0, 0] = m; h[:, 1, 1] = -m
    h[:, 0, 1] = t1 + t2 * np.exp(-1j * k); h[:, 1, 0] = h[:, 0, 1].conj()
    e, u = np.linalg.eigh(h)
    return e, np.abs(u[:, 0, :]) ** 2          # energies, weight on site 0

def chain_one_band(k, mu=-0.6):
    return (-2 * np.cos(k) - mu)[:, None], np.ones((len(k), 1))

def honeycomb(kx, ky, m=0.3):
    KX, KY = np.meshgrid(kx, ky, indexing="ij")   # reduced coordinates
    f = 1 + np.exp(1j * KX) + np.exp(1j * KY)
    h = np.zeros(KX.shape + (2, 2), dtype=complex)
    h[..., 0, 0] = m; h[..., 1, 1] = -m
    h[..., 0, 1] = f; h[..., 1, 0] = f.conj()
    e, u = np.linalg.eigh(h)
    return e, np.abs(u[..., 0, :]) ** 2

def fermi(e, T):
    if T == 0: return (e < 0).astype(float)
    return 0.5 * (1 - np.tanh(e / (2 * T)))

# ---------------------------------------------------------------- 1D
def probe_1d(label, model, T, deltas, Rk=10, Rq=5, Rw=8, Rt=11, wmax=4.0):
    print(f"\n=== 1D {label}, T = {T}  (Rk={Rk}, Rq={Rq}, Rw={Rw}, Rt={Rt})")
    nk, nq, nw, nt = 2 ** Rk, 2 ** Rq, 2 ** Rw, 2 ** Rt
    k = 2 * np.pi * np.arange(nk) / nk
    e, w0 = model(k)
    f = fermi(e, T)
    ws = wmax * np.arange(nw) / nw
    step = nk // nq                      # q on the k-mesh
    for delta in deltas:
        print(f" delta = {delta}")
        # literal integrand F[k,q,w]
        F = np.zeros((nk, nq, nw), dtype=complex)
        for iq in range(nq):
            eq = np.roll(e, -iq * step, axis=0); fq = np.roll(f, -iq * step, axis=0)
            wq = np.roll(w0, -iq * step, axis=0)
            for n in range(e.shape[1]):
                for mm in range(e.shape[1]):
                    occ = (f[:, n] - fq[:, mm]) * w0[:, n] * wq[:, mm]
                    de = e[:, n] - eq[:, mm]
                    F[:, iq, :] += occ[:, None] / (ws[None, :] + 1j * delta + de[:, None])
        chi_direct = F.sum(axis=0) / nk                      # (q,w)
        sb = [Rk, Rq, Rw]
        report("F(k,q,w) literal", F, sb,
               {"interleaved": interleave(sb), "kq then w": blocks(sb, [[0, 1], [2]]),
                "w then kq": blocks(sb, [[2], [0, 1]])})
        del F
        # time route
        tmax = np.log(1e4) / delta
        t = tmax * np.arange(nt) / nt
        gl = np.einsum("kn,knt->kt", f * w0, np.exp(1j * e[:, :, None] * t[None, None, :]))
        gg = np.einsum("kn,knt->kt", (1 - f) * w0, np.exp(-1j * e[:, :, None] * t[None, None, :]))
        sb = [Rk, Rt]
        od = {"interleaved": interleave(sb), "fine-aligned": interleave(sb, "fine")}
        report("g<(k,t)", gl, sb, od)
        report("g>(k,t)", gg, sb, od)
        glr = np.fft.fft(gl, axis=0) / nk
        ggr = np.fft.ifft(gg, axis=0)
        report("g<(r,t)", glr, sb, od)
        report("g>(r,t)", ggr, sb, od)
        chirt = 2 * np.imag(glr * ggr)
        report("chi(r,t)", chirt.astype(complex), sb, od)
        chiqt = np.fft.fft(chirt, axis=0)                    # (q,t), all nk q
        report("chi(q,t)", chiqt, sb, od)
        dt = tmax / nt
        wt = np.full(nt, dt); wt[0] = dt / 2
        ker = np.exp(1j * (ws[None, :] + 1j * delta) * t[:, None]) * wt[:, None]
        chiqw = chiqt @ ker                                  # (nk q, w)
        err = np.abs(chiqw[::step] - chi_direct).max() / np.abs(chi_direct).max()
        print(f"  time route against the direct k-sum: relative difference {err:.1e}")
        sb = [Rk, Rw]
        report("chi(q,w) result", chiqw, sb, {"interleaved": interleave(sb)})

# ---------------------------------------------------------------- 2D
def probe_2d(deltas, T=0.0, Rk=7, Rt=10, m=0.3):
    print(f"\n=== 2D gapped honeycomb m={m}, T = {T}  (Rk={Rk} per direction, Rt={Rt})")
    nk, nt = 2 ** Rk, 2 ** Rt
    k = 2 * np.pi * np.arange(nk) / nk
    e, w0 = honeycomb(k, k, m)
    f = fermi(e, T)
    for delta in deltas:
        print(f" delta = {delta}")
        tmax = np.log(1e4) / delta
        t = tmax * np.arange(nt) / nt
        gl = np.zeros((nk, nk, nt), dtype=complex); gg = np.zeros_like(gl)
        for n in range(2):
            gl += (f * w0)[..., n, None] * np.exp(1j * e[..., n, None] * t)
            gg += ((1 - f) * w0)[..., n, None] * np.exp(-1j * e[..., n, None] * t)
        sb = [Rk, Rk, Rt]
        od = {"interleaved": interleave(sb), "fine-aligned": interleave(sb, "fine")}
        report("g>(k,t)", gg, sb, od)
        glr = np.fft.fftn(gl, axes=(0, 1)) / nk ** 2
        ggr = np.fft.ifftn(gg, axes=(0, 1))
        del gl, gg
        report("g>(r,t)", ggr, sb, od)
        chirt = (2 * np.imag(glr * ggr)).astype(complex)
        del glr, ggr
        report("chi(r,t)", chirt, sb, od)
        chiqt = np.fft.fftn(chirt, axes=(0, 1))
        del chirt
        report("chi(q,t)", chiqt, sb, od)
        nw = 128; ws = 6.0 * np.arange(nw) / nw
        dt = tmax / nt; wt = np.full(nt, dt); wt[0] = dt / 2
        ker = np.exp(1j * (ws[None, :] + 1j * delta) * t[:, None]) * wt[:, None]
        chiqw = chiqt @ ker
        del chiqt
        sb = [Rk, Rk, 7]
        report("chi(q,w) result", chiqw, sb, {"interleaved": interleave(sb)})

# ---------------------------------------------------------------- patches
def held(T, shape_bits, thr):
    """numbers that the train of T holds, sum of 2 r^2 over its cuts, and
    its largest rank, with a discarded tail of thr per cut (absolute)"""
    nb = sum(shape_bits)
    off = np.cumsum([0] + list(shape_bits))
    A = np.ascontiguousarray(T.reshape((2,) * nb).transpose(
        [off[v] + b for (v, b) in interleave(shape_bits)]))
    tot, mx = 0.0, 0
    for l in range(1, nb):
        M = A.reshape(2 ** l, -1)
        G = M @ M.conj().T if M.shape[0] <= M.shape[1] else M.conj().T @ M
        s2 = np.linalg.eigvalsh(G)[::-1].clip(min=0.0)
        tail = np.sqrt(np.cumsum(s2[::-1])[::-1])
        r = int(np.sum(tail > thr))
        tot += 2.0 * r * r; mx = max(mx, r)
    return tot, mx

def patched(name, T, Rk, Rt, eps=1e-4):
    """T[x,y,t] cut into patches by fixing the l coarsest bits of x and y
    (and of t when time is patched too). The tail allowed per patch is
    eps*|T|/sqrt(patches), so the total error is that of the whole train"""
    norm = np.linalg.norm(T)
    for withtime in (False, True):
        for l in range(0, 5):
            px = 2 ** l; pt = 2 ** l if withtime else 1
            if withtime and l == 0: continue
            npatch = px * px * pt
            thr = eps * norm / np.sqrt(npatch)
            sb = [Rk - l, Rk - l, Rt - (l if withtime else 0)]
            nx, nt = 2 ** sb[0], 2 ** sb[2]
            tot, mx, active = 0.0, 0, 0
            for ix in range(px):
                for iy in range(px):
                    for it in range(pt):
                        P = T[ix*nx:(ix+1)*nx, iy*nx:(iy+1)*nx, it*nt:(it+1)*nt]
                        if np.linalg.norm(P) <= thr: continue
                        a, b = held(P, sb, thr)
                        tot += a; mx = max(mx, b); active += 1
            print(f"  {name:10s} patches in {'x,y,t' if withtime else 'x,y  '} "
                  f"{npatch:6d} (active {active:6d})  largest rank {mx:5d}  "
                  f"numbers held {tot:9.2e} of {T.size:9.2e}", flush=True)

def probe_2d_patches(deltas, Rk=7, Rt=10, m=0.3):
    print(f"\n=== 2D gapped honeycomb m={m}, T = 0, ranks per patch (Rk={Rk}, Rt={Rt})")
    nk, nt = 2 ** Rk, 2 ** Rt
    k = 2 * np.pi * np.arange(nk) / nk
    e, w0 = honeycomb(k, k, m)
    f = fermi(e, 0.0)
    for delta in deltas:
        print(f" delta = {delta}")
        tmax = np.log(1e4) / delta
        t = tmax * np.arange(nt) / nt
        gl = np.zeros((nk, nk, nt), dtype=complex); gg = np.zeros_like(gl)
        for n in range(2):
            gl += (f * w0)[..., n, None] * np.exp(1j * e[..., n, None] * t)
            gg += ((1 - f) * w0)[..., n, None] * np.exp(-1j * e[..., n, None] * t)
        glr = np.fft.fftn(gl, axes=(0, 1)) / nk ** 2
        ggr = np.fft.ifftn(gg, axes=(0, 1))
        del gl, gg
        # r from -N/2 to N/2, so that a patch is a region of space
        ggr = np.fft.fftshift(ggr, axes=(0, 1)); glr = np.fft.fftshift(glr, axes=(0, 1))
        patched("g>(r,t)", ggr, Rk, Rt)
        chirt = (2 * np.imag(glr * ggr)).astype(complex)
        del glr, ggr
        patched("chi(r,t)", chirt, Rk, Rt)

if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("all", "1d"):
        probe_1d("gapped two-band chain", chain_two_band, 0.0, (0.2, 0.1, 0.05, 0.025))
        probe_1d("one-band metal", chain_one_band, 0.05, (0.1, 0.025))
        probe_1d("one-band metal", chain_one_band, 0.0, (0.1, 0.025))
    if what in ("all", "2d"):
        probe_2d((0.4, 0.2, 0.1, 0.05))
    if what in ("all", "patches"):
        probe_2d_patches((0.4, 0.2, 0.1))
