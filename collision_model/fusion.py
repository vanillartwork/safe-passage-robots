"""Score-level fusion of CNN and HOG: logistic regression on (CNN logit, HOG margin), fitted on VALIDATION
(clean + blur/noise/low-light copies; JPEG is never used for fitting), threshold = 95% recall on CLEAN validation."""
from pathlib import Path
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from baseline_classical import hog_features, make_clf
from dronet_data import get_splits
from evaluate import load_model, predict
from metrics import save_json, select_thresholds
from robustness import LEVELS, degrade
dev = torch.device("cuda"); sp = get_splits(Path("cache"), .15, 0); tr, va, te = sp["train"], sp["val"], sp["test"]
hog = make_clf("svm", .001, 100).fit(hog_features(tr["X"], 8), tr["y"]); H = lambda X: hog.decision_function(hog_features(X, 8))
FIT = [("motion_blur", 1), ("motion_blur", 9), ("noise", 20), ("low_light", .25)]
Vx = {c: degrade(va["X"], *c) for c in FIT}; Vh = {c: H(x) for c, x in Vx.items()}
Tx = {(k, l): degrade(te["X"], k, l) for k, ls in LEVELS.items() for l in ls}; Th = {c: H(x) for c, x in Tx.items()}
y = te["y"]; out = {}
for g in ("resnet8", "resnet8_aug"):
    R = {c: [] for c in Tx}; W = []
    for s in range(3):
        m = load_model(Path(f"runs/{g}_s{s}/best.pt"), dev); V = {c: np.c_[predict(m, x, dev), Vh[c]] for c, x in Vx.items()}
        lr = LogisticRegression(class_weight="balanced", max_iter=1000).fit(np.concatenate(list(V.values())), np.tile(va["y"], len(FIT))); W.append(lr.coef_[0] * np.concatenate(list(V.values())).std(0))
        c0 = V[("motion_blur", 1)]; tc = select_thresholds(va["y"], c0[:, 0], .95, 0)["safety"]; tf = select_thresholds(va["y"], lr.decision_function(c0), .95, 0)["safety"]
        for c, x in Tx.items():
            z = predict(m, x, dev); f = lr.decision_function(np.c_[z, Th[c]])
            R[c].append([roc_auc_score(y, z), (z[y == 1] < tc).mean(), (z[y == 0] >= tc).mean(), roc_auc_score(y, f), (f[y == 1] < tf).mean(), (f[y == 0] >= tf).mean()])
    out[g] = {f"{k}:{l}": v for (k, l), v in R.items()}
    print(f"\n{g}: standardized weights CNN/HOG {np.mean(W,0).round(2)}   (AUC false-proceed false-stop)")
    for (k, l), v in R.items():
        if (k != "motion_blur" and l in (0, 1.0, 100)): continue
        v = np.mean(v, 0); print(f"  {k:<12}{l:>5}  CNN {v[0]:.3f} {v[1]:.3f} {v[2]:.3f}   fused {v[3]:.3f} {v[4]:.3f} {v[5]:.3f}")
save_json(out, Path("runs/fusion/fusion.json"))
