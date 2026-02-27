import numpy as np
import json
from collections import Counter

X = np.load("output_static_v2/X.npy")
y = np.load("output_static_v2/y.npy")

with open("output_static_v2/labels.json") as f:
    labels = json.load(f)

counts = Counter(y)

for idx, count in sorted(counts.items()):
    print(f"{labels[str(idx)]}: {count}")
