"""How much does the official frame-level partition inflate results? Same training recipe as pulp_finetune.py
(fine-tune from DroNet), but train/valid = official partitions and test = all official non-train, non-valid frames."""
from pathlib import Path
import numpy as np, torch
from sklearn.metrics import roc_auc_score
from evaluate import load_model
from metrics import save_json, select_thresholds
from pulp_data import load_pulp
from pulp_finetune import fit, logits
dev = torch.device("cuda"); Xn, m = load_pulp(Path("cache_pulp")); X = torch.from_numpy(np.asarray(Xn)).to(dev); yn = m["y"]; y = torch.from_numpy(yn).to(dev)
ok = m["keep"]; I = lambda b: np.where(b & ok)[0]; tr, va, te = I(m["part"] == "train"), I(m["part"] == "valid"), I(np.isin(m["part"], ["test", "None"])); T = lambda a: torch.from_numpy(a).to(dev)
out = []
for s in range(3):
    torch.manual_seed(s); mdl = load_model(Path(f"runs/resnet8_s{s}/best.pt"), dev); fit(mdl, X, y, T(tr), T(va), yn[va], 8, 3e-4)
    zv, zt = logits(mdl, X, T(va)), logits(mdl, X, T(te)); t = select_thresholds(yn[va], zv, .95, 0)["safety"]; yt = yn[te]
    out.append([roc_auc_score(yt, zt), (zt[yt == 1] < t).mean(), (zt[yt == 0] >= t).mean()]); print("seed", s, np.round(out[-1], 3), flush=True)
save_json(np.array(out).tolist(), Path("runs/pulp_finetune/official_split_leakage.json")); print("official frame-level split, mean AUC/FP/FS", np.mean(out, 0).round(3), "train", len(tr), "test", len(te))
