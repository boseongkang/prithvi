"""Endpoint weight fusion of two models that share the same starting weights
(EWF, Xiao et al. CVPR 2023; WiSE-FT, Wortsman et al. CVPR 2022).

theta = a * theta_new + (1 - a) * theta_old, trainable (non backbone) parts only.
Valid only if NEW was warm started from OLD (INIT=OLD in train_dino_next.py);
two models trained from scratch do not interpolate (Model soups).

For each a: Garlock val bF1 and Utah val bF1 (TTA, threshold picked on Garlock val),
fused weights saved as <out_dir>/fused_a<a>/best.pth with test_results.json holding
best_threshold, so the same predict and eval commands work.
EWF default a = sqrt(N_new / (N_new + N_old)); here N_old = Garlock train, N_new = Garlock + Utah train.

Usage (server, utah folder, fault_env):
    USE_UTAH=1 python fuse_heads.py ../outputs_wgf_v8/best.pth exp_q50kd_s42/best.pth exp_q50kd_s42
"""
import json
import sys
from pathlib import Path

import torch

import train_dino_next as T

old_path, new_path, out_dir = sys.argv[1:4]
out_dir = Path(out_dir)

va_g = T.FaultPatchDataset(T.GARLOCK_DIR, "val")
va_u = T.FaultPatchDataset(T.UTAH_DIR, "val")
n_old = len(T.FaultPatchDataset(T.GARLOCK_DIR, "train"))
n_new = n_old + len(T.FaultPatchDataset(T.UTAH_DIR, "train"))
a_ewf = round((n_new / (n_new + n_old)) ** 0.5, 2)
alphas = sorted({0.0, 0.3, 0.5, 0.7, a_ewf, 1.0})
print(f"N_old {n_old}, N_new {n_new}, EWF a = {a_ewf}; trying {alphas}")

kw = dict(shuffle=False, num_workers=0, pin_memory=T.PIN)
val_g = torch.utils.data.DataLoader(va_g, T.BATCH_SIZE, **kw)
val_u = torch.utils.data.DataLoader(va_u, T.BATCH_SIZE, **kw)


def trainable(path):
    sd = torch.load(path, map_location="cpu")
    return {k: v.float() for k, v in sd.items() if not k.startswith("backbone.")}


old, new = trainable(old_path), trainable(new_path)
assert old.keys() == new.keys(), "the two checkpoints do not have the same trainable parts"

model = T.DinoFaultNetV8().to(T.device)
rows = []
for a in alphas:
    fused = {k: a * new[k] + (1 - a) * old[k] for k in old}
    model.load_state_dict(fused, strict=False)
    pg, tg = T.collect_probs(model, val_g, tta=True)
    t_g, v_g = T.pick_threshold(pg, tg)
    pu, tu = T.collect_probs(model, val_u, tta=True)
    v_u = T.buffered_metrics(pu, tu, t_g)["b_f1"]
    rows.append((a, t_g, v_g, v_u))
    d = out_dir / f"fused_a{a:.2f}"
    d.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), d / "best.pth")
    with open(d / "test_results.json", "w") as f:
        json.dump({"fusion_a": a, "best_threshold": t_g, "garlock_val_bf1": v_g,
                   "utah_val_bf1_at_garlock_t": v_u, "old": old_path, "new": new_path}, f, indent=2)
    print(f"a {a:.2f} | threshold {t_g:.2f} | Garlock val bF1 {v_g:.4f} | Utah val bF1 {v_u:.4f}", flush=True)

print("rule (greedy soup): keep the largest a whose Garlock val bF1 is not below a = 0")
