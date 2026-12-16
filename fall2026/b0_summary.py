"""Per arm mean and spread of the area matched metrics, from area_match.txt (Utah C) and ca_area_match.txt
(California test mosaics, GT length weighted). Arms are experiment names without the _s<seed> suffix.
Usage (server, <work dir>/utah): python b0_summary.py [AREA, default 2]"""
import re
import sys
from collections import defaultdict

import numpy as np

AREA = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
utah = {}
for line in open("area_match.txt"):
    m = re.match(r"(\S+)\s+utahC_prob.tif T [\d.]+ \| predicted area ([\d.]+)% \| detected within 10 m: ([\d.]+)%", line)
    if m and abs(float(m.group(2)) - AREA) < 0.15:
        utah[m.group(1)] = float(m.group(3))          # last entry per experiment wins
ca = defaultdict(lambda: [0.0, 0.0])                   # exp -> [km, km * det]
try:
    km = area = None
    for line in open("ca_area_match.txt"):
        h = re.match(r"== (\S+) (\S+) ([\d.]+) km area ([\d.]+)%", line)
        if h:
            km, area = float(h.group(3)), float(h.group(4)); continue
        m = re.match(r"(\S+)\s+ca_\S+_prob.tif T [\d.]+ \| predicted area [\d.]+% \| detected within 10 m: ([\d.]+)%", line)
        if m and area is not None and abs(area - AREA) < 1e-6:
            ca[m.group(1)][0] += km; ca[m.group(1)][1] += km * float(m.group(2))
except FileNotFoundError:
    pass
arms = defaultdict(lambda: {"utah": [], "ca": []})
for exp, v in utah.items():
    arms[re.sub(r"_s\d+$", "", exp)]["utah"].append(v)
for exp, (k, s) in ca.items():
    if k > 0:
        arms[re.sub(r"_s\d+$", "", exp)]["ca"].append(s / k)
print(f"area matched at {AREA}% predicted area | mean (spread = max - min) over seeds")
print(f"{'arm':22s} {'n':>2s} {'Utah C 10 m':>18s} {'CA test 10 m':>18s}")
for arm, d in sorted(arms.items()):
    def fmt(v):
        return f"{np.mean(v):5.1f} ({np.ptp(v):4.1f})" if v else "       n/a"
    print(f"{arm:22s} {len(d['utah']):2d} {fmt(d['utah']):>18s} {fmt(d['ca']):>18s}")
