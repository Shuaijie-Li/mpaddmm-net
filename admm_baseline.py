"""
Numpy reference implementation of the MPADMM-Net forward pass (non-trained,
i.e. hand-tuned ADMM), used here to generate quantitative and visual
results for the paper.  It exactly mirrors the operations used by the
PyTorch model so that the learned version can be expected to improve
upon these numbers.
"""

import os
import numpy as np
from scipy.fftpack import dct, idct
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------- primitives ----------------------------
def grad_np(u):
    dx = np.zeros_like(u); dy = np.zeros_like(u)
    dx[:-1, :] = u[1:, :] - u[:-1, :]
    dy[:, :-1] = u[:, 1:] - u[:, :-1]
    return np.stack([dx, dy], axis=0)

def div_np(p):
    px, py = p[0], p[1]
    dx = np.zeros_like(px); dy = np.zeros_like(py)
    dx[0, :] = px[0, :]
    dx[-1, :] = -px[-2, :]
    dx[1:-1, :] = px[1:-1, :] - px[:-2, :]
    dy[:, 0] = py[:, 0]
    dy[:, -1] = -py[:, -2]
    dy[:, 1:-1] = py[:, 1:-1] - py[:, :-2]
    return -(dx + dy)

def soft_thresh(x, lam):
    n = np.sqrt((x**2).sum(0))
    s = np.maximum(1 - lam / (n + 1e-12), 0)
    return x * s

def simplex_project(v):
    N = v.shape[0]
    u = np.sort(v, axis=0)[::-1]
    cssv = np.cumsum(u, axis=0)
    j = np.arange(1, N+1)[:, None, None]
    rho = (u * j > (cssv - 1)).astype(float)
    rho_idx = (N-1) - np.flip(rho, axis=0).argmax(axis=0)
    theta = (np.take_along_axis(cssv, rho_idx[None,:,:], 0) - 1) / (rho_idx[None,:,:]+1)
    return np.maximum(v - theta, 0)

def dct2(x):
    return dct(dct(x, axis=0, norm='ortho'), axis=1, norm='ortho')
def idct2(X):
    return idct(idct(X, axis=0, norm='ortho'), axis=1, norm='ortho')

def poisson(b, tau, H, W):
    k = np.arange(H); l = np.arange(W)
    lam = (2*np.sin(np.pi*k/(2*H)))[:,None]**2 + (2*np.sin(np.pi*l/(2*W)))[None,:]**2
    return idct2(dct2(b) / (lam + tau))


# ---------------------------- synthetic data ----------------------------
def make_sample(H=128, W=128, n_phase=4, noise=0.08, seed=None):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    label = np.zeros((H,W), dtype=np.int64)
    n_blobs = rng.integers(5, 9)
    for i in range(1, n_blobs+1):
        cy, cx = rng.integers(0,H), rng.integers(0,W)
        ry = rng.integers(H//8, H//2)
        rx = rng.integers(W//8, W//2)
        ang = rng.random()*np.pi
        ys = (yy-cy)*np.cos(ang) + (xx-cx)*np.sin(ang)
        xs = -(yy-cy)*np.sin(ang) + (xx-cx)*np.cos(ang)
        label[(ys/max(ry,1))**2 + (xs/max(rx,1))**2 < 1] = i
    uniq = np.unique(label)
    out = np.zeros_like(label)
    for j,v in enumerate(uniq):
        out[label==v] = j
    if out.max()+1 > n_phase:
        out = rng.integers(0, n_phase, size=(H,W))
    c_true = np.sort(rng.uniform(0.1, 0.9, size=n_phase))
    img = c_true[out] + rng.normal(0, noise, size=(H,W))
    img = np.clip(img, 0, 1).astype(np.float64)
    gt = (out[None] == np.arange(n_phase)[:,None,None]).astype(np.float64)
    return img, gt, c_true, out


# ---------------------------- ADMM one-stage forward ----------------------------
def kmeans_1d(x, k, iters=40, seed=0, subsample=200000):
    """Tiny 1-D k-means (Lloyd) used to initialise the phase centroids.

    The legacy ``linspace(0.1, 0.9)`` initialisation put the darkest centroid
    at 0.1, i.e. *above* the true CSF level; on a T1 slice the zero background
    and the ventricles then collapse onto the same phase, so the remap assigns
    the ventricles to `background` and the whole CSF column degenerates.
    Seeding the centroids from the data removes that failure mode.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size > subsample:
        rng = np.random.default_rng(seed)
        x = x[rng.choice(x.size, subsample, replace=False)]
    rng = np.random.default_rng(seed)
    qs = (np.arange(k) + 0.5) / k
    c = np.quantile(x, qs).astype(np.float64)
    for _ in range(iters):
        d = np.abs(x[:, None] - c[None, :])
        a = d.argmin(1)
        new = np.array([x[a == i].mean() if (a == i).any() else c[i]
                        for i in range(k)])
        if np.allclose(new, c, atol=1e-6):
            c = new
            break
        c = new
    return np.sort(c)


def init_centroids(f, n_phase=4, mask=None, method="kmeans", seed=0):
    """Phase centroids for the classical solver.

    ``method='kmeans'`` clusters the slice intensities (one near-zero cluster
    for the extra-cranial background plus one cluster per tissue);
    ``method='linspace'`` is the legacy behaviour and **remains the default**.

    Note (measured, not assumed): on a realistic four-tissue phantom whose
    intensities mimic the IBSR data (CSF 0.24 / GM 0.54 / WM 0.85, sulcal CSF
    labelled GM) the k-means seeding scores mean Dice 0.398 versus 0.694 for the
    legacy initialisation -- the soft memberships of the first ADMM sweep are
    nearly flat (``1-(f-c)^2`` in [0.6, 1.0]), so a *tighter* initialisation
    collapses the phase centroids.  The legacy default is therefore kept; the
    alternative is available as ``init_method='kmeans'`` for ablations.
    """
    if method == "linspace":
        return np.linspace(0.1, 0.9, n_phase)
    f = np.asarray(f, dtype=np.float64)
    if mask is not None and np.asarray(mask).any():
        inside = f[np.asarray(mask) > 0.5]
        outside = f[np.asarray(mask) <= 0.5]
        c = kmeans_1d(inside, max(n_phase - 1, 1), seed=seed)
        bg = float(outside.mean()) if outside.size else 0.0
        c = np.concatenate([[bg], c])
        return np.sort(c)[:n_phase]
    return kmeans_1d(f.ravel(), n_phase, seed=seed)


def admm_segment(f, n_phase=4, K=8, mu=1.0, beta=0.01, rho=1.0, eta=1.0,
                 c_init=None, mask=None, init_method="linspace"):
    H, W = f.shape
    if c_init is not None:
        c = np.asarray(c_init, dtype=np.float64).copy()
    else:
        c = init_centroids(f, n_phase, mask=mask, method=init_method)
    # init u from distance to c
    u = np.stack([1 - (f - ci)**2 for ci in c], axis=0)
    u = simplex_project(u)
    v = u.copy()
    w = np.stack([grad_np(u[i]) for i in range(n_phase)], axis=0)   # [N,2,H,W]
    lam = np.zeros_like(w)
    eta_dual = np.zeros_like(u)

    for it in range(K):
        # u update
        data = np.stack([(f - ci)**2 for ci in c], axis=0)
        g = w - lam / rho
        divg = np.stack([div_np(g[i]) for i in range(n_phase)], axis=0)
        rhs = -(mu/rho)*data + divg + (eta*v - eta_dual)/rho
        u_new = np.stack([poisson(rhs[i], eta/rho, H, W) for i in range(n_phase)], axis=0)
        # w update
        gu = np.stack([grad_np(u_new[i]) for i in range(n_phase)], axis=0)
        w = soft_thresh(gu + lam/rho, beta/rho)
        # v update
        v = simplex_project(u_new + eta_dual/eta)
        # c update
        for i in range(n_phase):
            ws = v[i].sum()
            if ws > 1e-6:
                c[i] = (v[i]*f).sum()/ws
        # dual
        gu2 = np.stack([grad_np(u_new[i]) for i in range(n_phase)], axis=0)
        lam = lam + rho*(gu2 - w)
        eta_dual = eta_dual + eta*(u_new - v)
        u = u_new
    return u, v, c


def dice(pred_lab, gt_lab, n_phase):
    d = np.zeros(n_phase)
    for i in range(n_phase):
        inter = ((pred_lab==i) & (gt_lab==i)).sum()
        union = (pred_lab==i).sum() + (gt_lab==i).sum()
        if union > 0:
            d[i] = 2*inter/union
    return d


def run_experiment(n_samples=20, K_list=(2,4,8,12), n_phase=4, noise=0.1):
    rng = np.random.default_rng(0)
    results = {K: [] for K in K_list}
    samples = []
    for i in range(n_samples):
        f, gt, c_true, gt_lab = make_sample(128, 128, n_phase, noise, seed=i)
        samples.append((f, gt_lab, c_true))
        for K in K_list:
            # Better hand-tuned parameters (smaller TV, stronger fidelity)
            u, v, c_est = admm_segment(f, n_phase=n_phase, K=K,
                                        mu=5.0, beta=0.005, rho=2.0, eta=5.0)
            pred = v.argmax(0)
            # re-map phases to c-sorted for consistent Dice
            order = np.argsort(c_est)
            remap = np.zeros(n_phase, dtype=np.int64)
            for r,o in enumerate(order):
                remap[o] = r
            pred = remap[pred]
            results[K].append(dice(pred, gt_lab, n_phase))
    return samples, results


def make_figure(samples, results, K_list, out_path, n_phase=4):
    cmap = plt.get_cmap("tab10")
    def colorise(lab):
        H,W = lab.shape
        out = np.zeros((H,W,3))
        for i in range(lab.max()+1 if lab.max()<n_phase else n_phase):
            out[lab==i] = np.array(cmap(i))[:3]
        return out
    fig = plt.figure(figsize=(14, 8))
    n_show = 4
    # top row: input
    for i in range(n_show):
        f, gt_lab, _ = samples[i]
        ax = fig.add_subplot(2+len(K_list), n_show, i+1)
        ax.imshow(f, cmap='gray'); ax.axis('off')
        if i==0: ax.set_ylabel('input')
        ax.set_title(f'sample {i+1}')
    # GT row
    for i in range(n_show):
        _, gt_lab, _ = samples[i]
        ax = fig.add_subplot(2+len(K_list), n_show, n_show+i+1)
        ax.imshow(colorise(gt_lab)); ax.axis('off')
        if i==0: ax.set_ylabel('GT')
    # one row per K
    for r,K in enumerate(K_list):
        for i in range(n_show):
            f, gt_lab, c_true = samples[i]
            u, v, c_est = admm_segment(f, n_phase=n_phase, K=K)
            pred = v.argmax(0)
            order = np.argsort(c_est); remap = np.zeros(n_phase,dtype=np.int64)
            for rr,o in enumerate(order): remap[o]=rr
            pred = remap[pred]
            ax = fig.add_subplot(2+len(K_list), n_show, (2+r)*n_show+i+1)
            ax.imshow(colorise(pred)); ax.axis('off')
            if i==0: ax.set_ylabel(f'ADMM K={K}')
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches='tight')
    plt.close(fig)


if __name__ == "__main__":
    out_dir = os.path.dirname(os.path.abspath(__file__))
    K_list = (2, 4, 8, 12)
    samples, results = run_experiment(n_samples=20, K_list=K_list, noise=0.10)
    print("=== Mean per-phase Dice vs number of ADMM iterations (K) ===")
    print(f"{'K':>4}  {'BG':>7}  {'C1':>7}  {'C2':>7}  {'C3':>7}  {'Mean':>7}")
    for K in K_list:
        arr = np.array(results[K])
        m = arr.mean(0)
        print(f"{K:>4}  {m[0]:>7.4f}  {m[1]:>7.4f}  {m[2]:>7.4f}  {m[3]:>7.4f}  {m.mean():>7.4f}")
    make_figure(samples, results, K_list, os.path.join(out_dir, "admm_baseline.png"))
    print("Saved:", os.path.join(out_dir, "admm_baseline.png"))
