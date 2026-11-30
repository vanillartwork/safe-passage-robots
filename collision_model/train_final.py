"""Final deployable collision model: joint DroNet + PULP training (recipe chosen by pulp_joint.py), seed 0 fixed in advance.
PULP folds 0-2 train, fold 3 picks epoch and threshold. There is NO independent test set left for this model;
quote the cross-validation numbers (runs/pulp_joint/results.json, runs/cv_<arch>_imagenet/results.json), not scores of this model.

    python train_final.py                                   # ResNet-8 from the DroNet model -> runs/final
    python train_final.py --arch mnv3s --out runs/final_mnv3s   # ImageNet MobileNetV3-Small"""
import argparse, json
from pathlib import Path
import numpy as np, torch
from sklearn.metrics import roc_auc_score
from dronet_data import get_splits
from evaluate import load_model
from metrics import binary_metrics, select_thresholds
from model import ResNet8
from pulp_data import load_pulp
from pulp_finetune import logits
from pulp_joint import fit_joint
from backbones import Backbone
ap = argparse.ArgumentParser(); ap.add_argument("--arch", default="resnet8", choices=["resnet8", "resnet18", "mnv3s"])
ap.add_argument("--out", type=Path, default=Path("runs/final")); args = ap.parse_args()
out = args.out; out.mkdir(parents=True, exist_ok=True); dev = torch.device("cuda"); torch.backends.cudnn.benchmark = True
Xn, m = load_pulp(Path("cache_pulp")); X = torch.from_numpy(np.asarray(Xn)).to(dev); yn = m["y"]; y = torch.from_numpy(yn).to(dev)
sp = get_splits(Path("cache"), .15, 0); fold = np.where(m["keep"], m["fold"], -1)
tr, va = np.where((fold >= 0) & (fold != 3))[0], np.where(fold == 3)[0]
Dtr, Dva = (torch.from_numpy(sp[s]["X"]).to(dev) for s in ("train", "val"))
T = lambda a: torch.from_numpy(a).to(dev)
torch.manual_seed(0)
model = load_model(Path("runs/resnet8_s0/best.pt"), dev) if args.arch == "resnet8" else Backbone(args.arch, True, amp=False).to(dev)
s, ep = fit_joint(model, X, y, T(tr), T(va), yn[va], Dtr, torch.from_numpy(sp["train"]["y"]).to(dev), Dva, sp["val"]["y"], 8, 3e-4)
cpu = ResNet8() if args.arch == "resnet8" else Backbone(args.arch, False); cpu.load_state_dict({k: v.cpu() for k, v in model.state_dict().items()}); cpu.eval()
torch.onnx.export(cpu, torch.zeros(1, 1, 200, 200), str(out / "final.onnx"), input_names=["image"], output_names=["collision_logit"], opset_version=17, dynamo=False)
import onnxruntime as ort
so = ort.SessionOptions(); so.add_session_config_entry("session.set_denormal_as_zero", "1"); sess = ort.InferenceSession(str(out / "final.onnx"), so, providers=["CPUExecutionProvider"])
ort_z = lambda A, idx: np.array([float(sess.run(None, {"image": (A[i][None, None] / 255.).astype(np.float32)})[0].ravel()[0]) for i in idx], np.float32)
# thresholds come from the deployment engine itself: ONNX Runtime, CPU, fp32
zv, dz = ort_z(Xn, va), ort_z(sp["val"]["X"], range(len(sp["val"]["X"])))
tau = select_thresholds(yn[va], zv, .95, 0.)["safety"]; tau_d = select_thresholds(sp["val"]["y"], dz, .95, 0.)["safety"]
zg = logits(model, X, T(va))  # strict fp32 on GPU, for the consistency check
print(f"ORT CPU vs strict-fp32 GPU on {len(va)} selection frames: max |logit diff| {np.abs(zg - zv).max():.2e}, "
      f"decision flips at tau {int(((zg >= tau) != (zv >= tau)).sum())}")
pv, dv = binary_metrics(yn[va], zv, tau), binary_metrics(sp["val"]["y"], dz, tau)
print(f"epoch {ep}; tau(PULP val) {tau:.3f} tau(DroNet val) {tau_d:.3f} (logits)")
print(f"selection-set numbers, optimistic: PULP val AUC {roc_auc_score(yn[va], zv):.3f} FP {pv['false_proceed_rate']:.3f} FS {pv['false_stop_rate']:.3f} | DroNet val AUC {roc_auc_score(sp['val']['y'], dz):.3f} at PULP tau FP {dv['false_proceed_rate']:.3f} FS {dv['false_stop_rate']:.3f}")
cfg = {"threshold_logit": float(tau), "threshold_prob": float(1 / (1 + np.exp(-tau))), "threshold_logit_dronet_val": float(tau_d),
       "threshold_computed_with": "onnxruntime CPU fp32 (denormals flushed), final.onnx", "train_precision": "fp32 (TF32 allowed)",
       "epoch": ep, "seed": 0, "arch": args.arch, "init": "dronet" if args.arch == "resnet8" else "imagenet",
       "train_folds": [0, 1, 2], "select_fold": 3, "preprocess": "gray -> resize 320x240 -> bottom-center 200x200 -> /255", "license_note": "trained on PULP-Dronet v3 (CC BY-NC-SA 4.0)"}
torch.save({**({} if args.arch == "resnet8" else {"arch": args.arch, "precision": "fp32"}), "model": model.state_dict(), "config": cfg}, out / "final.pt"); (out / "config.json").write_text(json.dumps(cfg, indent=2))
idx = np.linspace(0, len(tr) - 1, 200).astype(int)
with torch.no_grad():
    d = [abs(float(ort_z(Xn, [i])[0]) - float(cpu(torch.from_numpy(Xn[i][None, None] / 255.).float())[0])) for i in tr[idx]]
print(f"ONNX vs PyTorch CPU on 200 real frames: max |logit diff| {max(d):.2e}")
