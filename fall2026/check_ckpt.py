"""Check what the v8 checkpoint loads under the installed transformers version.

Run from ~/Desktop/phrithvi/utah:
    python check_ckpt.py model/best.pth
Reports
  1. missing / unexpected keys outside the backbone (must be empty)
  2. whether the checkpoint backbone equals the freshly downloaded DINOv2
     after renaming (attention.attention.query -> attention.q_proj, ...)
"""
import sys
import torch

ckpt_path = sys.argv[1]
sys.argv = ["x", "unused", "unused"]
from predict_region_v8 import DinoFaultNetV8  # noqa: E402

m = DinoFaultNetV8()
sd = torch.load(ckpt_path, map_location="cpu")
miss, unexp = m.load_state_dict(sd, strict=False)
nb_miss = [k for k in miss if not k.startswith("backbone.")]
nb_unexp = [k for k in unexp if not k.startswith("backbone.")]
print(f"missing {len(miss)} (non-backbone {len(nb_miss)}): {nb_miss}")
print(f"unexpected {len(unexp)} (non-backbone {len(nb_unexp)}): {nb_unexp}")

REN = [(".attention.attention.query.", ".attention.q_proj."),
       (".attention.attention.key.", ".attention.k_proj."),
       (".attention.attention.value.", ".attention.v_proj."),
       (".attention.output.dense.", ".attention.o_proj.")]


def rename(k):
    for a, b in REN:
        k = k.replace(a, b)
    return k


cur = m.state_dict()
renamed = {rename(k): v for k, v in sd.items()}
bb = [k for k in cur if k.startswith("backbone.")]
absent = [k for k in bb if k not in renamed]
diffs = [float((cur[k].float() - renamed[k].float()).abs().max()) for k in bb if k in renamed]
print(f"backbone tensors {len(bb)} | not found in checkpoint after rename {len(absent)} {absent[:5]}")
print(f"max abs difference, checkpoint vs downloaded backbone: {max(diffs) if diffs else 'n/a'}")
still = m.load_state_dict(renamed, strict=False)
print(f"after rename: missing {len(still.missing_keys)}, unexpected {len(still.unexpected_keys)}")
