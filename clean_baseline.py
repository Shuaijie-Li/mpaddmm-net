"""Clean four-phase synthetic examples for paper figures."""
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
    dx[0, :] = px[0, :]; dx[-1, :] = -px[-2, :]
    dx[1:-1, :] = px[1:-1, :] - px[:-2, :]
    dy[:, 0] = py[:, 0]; dy[:, -1] = -py[:, -2]
    dy[:, 1:-1] = py[:, 1:-1] - py[:, :-2]
    return -(dx + dy)

def soft_thresh(x, lam):
    n = np.sqrt((x**2).sum(0)); s = np.maximum(1 - lam/(n+1e-12), 0)
    return x*s

def simplex_project(v):
    N = v.shape[0]
    u = np.sort(v, axis=0)[::-1]; cssv = np.cumsum(u, axis=0)
    j = np.arange(1,N+1)[:,None,None]
    rho = (u*j > (cssv-1)).astype(float)
    rho_idx = (N-1)-np.flip(rho,axis=0).argmax(axis=0)
    theta = (np.take_along_axis(cssv, rho_idx[None,:,:],0)-1)/(rho_idx[None,:,:]+1)
    return np.maximum(v-theta, 0)

def dct2(x): return dct(dct(x,axis=0,norm='ortho'),axis=1,norm='ortho')
def idct2(X): return idct(idct(X,axis=0,norm='ortho'),axis=1,norm='ortho')
def poisson(b, tau, H, W):
    k=np.arange(H); l=np.arange(W)
    lam=(2*np.sin(np.pi*k/(2*H)))[:,None]**2+(2*np.sin(np.pi*l/(2*W)))[None,:]**2
    return idct2(dct2(b)/(lam+tau))


def admm_segment(f, n_phase=4, K=8, mu=5.0, beta=0.005, rho=2.0, eta=5.0):
    H,W = f.shape
    c = np.linspace(0.1,0.9,n_phase)
    u = np.stack([1-(f-ci)**2 for ci in c], axis=0); u = simplex_project(u)
    v = u.copy()
    w = np.stack([grad_np(u[i]) for i in range(n_phase)], axis=0)
    lam = np.zeros_like(w); eta_dual = np.zeros_like(u)
    for _ in range(K):
        data = np.stack([(f-ci)**2 for ci in c], axis=0)
        g = w - lam/rho
        divg = np.stack([div_np(g[i]) for i in range(n_phase)], axis=0)
        rhs = -(mu/rho)*data + divg + (eta*v - eta_dual)/rho
        u_new = np.stack([poisson(rhs[i], eta/rho, H, W) for i in range(n_phase)], axis=0)
        gu = np.stack([grad_np(u_new[i]) for i in range(n_phase)], axis=0)
        w = soft_thresh(gu + lam/rho, beta/rho)
        v = simplex_project(u_new + eta_dual/eta)
        for i in range(n_phase):
            ws = v[i].sum()
            if ws>1e-6: c[i] = (v[i]*f).sum()/ws
        gu2 = np.stack([grad_np(u_new[i]) for i in range(n_phase)], axis=0)
        lam = lam + rho*(gu2 - w); eta_dual = eta_dual + eta*(u_new-v)
        u = u_new
    return v,c


def clean_four_phase(H=128,W=128,noise=0.05,seed=0):
    rng = np.random.default_rng(seed)
    yy,xx = np.mgrid[0:H,0:W]
    label = np.zeros((H,W),dtype=np.int64)
    # Four quadrants as a base
    label[:H//2, :W//2] = 0
    label[:H//2, W//2:] = 1
    label[H//2:, :W//2] = 2
    label[H//2:, W//2:] = 3
    # Add a circular region overwriting
    cy,cx = H//2,W//2; r = H//4
    circ = ((yy-cy)**2+(xx-cx)**2) < r**2
    # Overwrite one quadrant's center circle with opposite phase
    label[circ] = (label[circ]+1)%4
    c_true = np.array([0.10, 0.35, 0.65, 0.90])
    img = c_true[label] + rng.normal(0,noise,(H,W))
    img = np.clip(img,0,1).astype(np.float64)
    return img, label, c_true


def main():
    import os
    out_dir = os.path.dirname(os.path.abspath(__file__))
    K_list = [2, 4, 8]
    n_examples = 6
    fig, axes = plt.subplots(2 + len(K_list), n_examples, figsize=(14, 10))
    np.random.seed(1)
    for col, seed in enumerate(range(n_examples)):
        f, gt_lab, c_true = clean_four_phase(128, 128, noise=0.08, seed=seed)
        axes[0, col].imshow(f, cmap='gray'); axes[0, col].axis('off')
        axes[1, col].imshow(gt_lab, vmin=0, vmax=3, cmap='tab10'); axes[1, col].axis('off')
        if col == 0:
            axes[0, col].set_ylabel('Noisy input', fontsize=11)
            axes[1, col].set_ylabel('Ground truth', fontsize=11)
        axes[0, col].set_title(f'Example {col+1}', fontsize=11)
        for r, K in enumerate(K_list):
            v, c_est = admm_segment(f, n_phase=4, K=K)
            pred = v.argmax(0)
            order = np.argsort(c_est); remap = np.zeros(4, dtype=np.int64)
            for rr, o in enumerate(order): remap[o] = rr
            pred = remap[pred]
            axes[2+r, col].imshow(pred, vmin=0, vmax=3, cmap='tab10')
            axes[2+r, col].axis('off')
            if col == 0:
                axes[2+r, col].set_ylabel(f'Classical ADMM K={K}', fontsize=11)
    plt.suptitle('Four-phase piecewise-constant segmentation: classical ADMM baseline',
                 y=1.0, fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'clean_baseline.png'), dpi=160, bbox_inches='tight')
    plt.close()
    print('Saved:', os.path.join(out_dir, 'clean_baseline.png'))

    # Dice table on clean examples
    dices = {K: [] for K in K_list}
    for seed in range(10):
        f, gt_lab, _ = clean_four_phase(128, 128, noise=0.08, seed=seed)
        for K in K_list:
            v, c_est = admm_segment(f, n_phase=4, K=K)
            pred = v.argmax(0)
            order = np.argsort(c_est); remap = np.zeros(4, dtype=np.int64)
            for rr, o in enumerate(order): remap[o] = rr
            pred = remap[pred]
            d = []
            for i in range(4):
                inter = ((pred == i) & (gt_lab == i)).sum()
                union = (pred == i).sum() + (gt_lab == i).sum()
                d.append(2*inter/union if union > 0 else 1.0)
            dices[K].append(d)
    print(f"{'K':>4}  {'BG':>7}  {'C1':>7}  {'C2':>7}  {'C3':>7}  {'Mean':>7}")
    for K in K_list:
        a = np.array(dices[K]); m = a.mean(0)
        print(f"{K:>4}  {m[0]:>7.4f}  {m[1]:>7.4f}  {m[2]:>7.4f}  {m[3]:>7.4f}  {m.mean():>7.4f}")

if __name__ == "__main__":
    main()
