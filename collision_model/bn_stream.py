"""Why the density gate misses blur / darkness, and a deployable alternative.

A. Diagnosis on VALIDATION frames only: do penultimate features of degraded frames leave the training
   density, or collapse towards its centre? Compared with a density on early-layer channel statistics.
B. Causal BatchNorm re-estimation on TEST videos: statistics come only from the last W frames of the
   same video (current frame included), threshold unchanged from clean validation.
"""
import copy, sys
from pathlib import Path
import numpy as np, torch
from sklearn.metrics import roc_auc_score
from dronet_data import get_splits
from evaluate import load_model, predict
from metrics import save_json, select_thresholds
from ood_gate import FeatureDensities, embed
from robustness import degrade

dev = torch.device("cuda")
sp = get_splits(Path("cache"), 0.15, 0); tr, va, te = sp["train"], sp["val"], sp["test"]
T = lambda X: torch.from_numpy(X).to(dev).unsqueeze(1).float() / 255
models = [load_model(Path(f"runs/resnet8_s{s}/best.pt"), dev) for s in range(3)]
taus = [select_thresholds(va["y"], predict(m, va["X"], dev), 0.95, 0.0)["safety"] for m in models]

@torch.no_grad()
def early_stats(m, X):
    """Per-image channel mean and log-std at the inputs of the first two residual blocks."""
    out = []
    for i in range(0, len(X), 512):
        a = m.pool(m.conv1(T(X[i:i + 512]))); b = m.block1(a)
        out.append(torch.cat([f(z) for z in (a, b) for f in (lambda z: z.mean((2, 3)), lambda z: (z.std((2, 3)) + 1e-4).log())], 1))
    return torch.cat(out).cpu().numpy()

CONDS = [("motion_blur", 5), ("motion_blur", 9), ("motion_blur", 15), ("motion_blur", 21), ("noise", 20), ("noise", 30), ("low_light", .25), ("low_light", .15), ("jpeg", 8)]
res = {"A": {}, "B": {}}
print("A. VALIDATION: AUROC for telling degraded from clean frames (0.5 = blind); mean feature norm ratio degraded/clean")
acc = {c: [] for c in CONDS}
for m in models:
    F = embed(m, tr["X"], dev); d = FeatureDensities(F, tr["y"]); del F
    E = early_stats(m, tr["X"]); mu = E.mean(0); P = np.linalg.inv(np.cov(E.T) + 1e-4 * np.eye(E.shape[1]))
    es = lambda X: -np.einsum("ij,jk,ik->i", early_stats(m, X) - mu, P, early_stats(m, X) - mu)
    Fc = embed(m, va["X"], dev); s0, e0, n0 = d.scores(Fc), es(va["X"]), Fc.norm(dim=1).mean().item()
    for c in CONDS:
        Xd = degrade(va["X"], *c); Fd = embed(m, Xd, dev); s1 = d.scores(Fd)
        auroc = lambda a, b: roc_auc_score(np.r_[np.zeros(len(a)), np.ones(len(b))], -np.r_[a, b])
        acc[c].append([auroc(s0[k], s1[k]) for k in ("ppca", "gmm", "mahal")] + [auroc(e0, es(Xd)), Fd.norm(dim=1).mean().item() / n0])
for c in CONDS:
    v = np.mean(acc[c], 0); res["A"][f"{c[0]}:{c[1]}"] = v.tolist()
    print(f"  {c[0]:<12}{c[1]:>5}  ppca {v[0]:.2f} gmm {v[1]:.2f} mahal {v[2]:.2f} | early-layer stats {v[3]:.2f} | norm ratio {v[4]:.2f}")

@torch.no_grad()
def causal_bn_logits(m, X, exp, frame, W):
    m = copy.deepcopy(m).eval()
    bns = [x for x in m.modules() if isinstance(x, torch.nn.BatchNorm2d)]
    for b in bns: b.train(); b.momentum = 0.0      # normalise with the statistics of the current window
    z = np.empty(len(X), np.float32); G = T(X)
    for e in np.unique(exp):
        idx = np.where(exp == e)[0]; idx = idx[np.argsort(frame[idx])]
        for n, i in enumerate(idx):
            w = idx[max(0, n - W + 1):n + 1]
            z[i] = m(G[torch.from_numpy(w).to(dev)])[-1].item() if len(w) > 1 else m(G[[i, i]])[-1].item()
    return z
print("\nB. TEST: causal BN from the last W frames of the same video, threshold unchanged (false-proceed/false-stop, mean of 3 seeds)")
y = te["y"]
for c in [("motion_blur", 1)] + CONDS:
    X = degrade(te["X"], *c); rows = {}
    for W in (0, 16, 64):
        r = []
        for m, t in zip(models, taus):
            z = predict(m, X, dev) if W == 0 else causal_bn_logits(m, X, te["exp"], te["frame"], W)
            r.append([(z[y == 1] < t).mean(), (z[y == 0] >= t).mean()])
        rows[W] = np.array(r)
    res["B"][f"{c[0]}:{c[1]}"] = {str(W): v.tolist() for W, v in rows.items()}
    print(f"  {c[0]:<12}{c[1]:>5}  " + "   ".join(f"{'fixed' if W == 0 else f'W={W}'} {v[:,0].mean():.3f}/{v[:,1].mean():.3f}" for W, v in rows.items()), flush=True)
save_json(res, Path("runs/bn_stream/bn_stream.json"))
