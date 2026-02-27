import numpy as np
import json
import os

DATA_DIR = "output_static_v4"   # adjust if needed

# Load .npy files
mean = np.load(os.path.join(DATA_DIR, "mean.npy"))
std = np.load(os.path.join(DATA_DIR, "std.npy"))

# Convert to normal Python lists
mean_list = mean.tolist()
std_list = std.tolist()

# Save as JSON
with open(os.path.join(DATA_DIR, "mean.json"), "w") as f:
    json.dump(mean_list, f)

with open(os.path.join(DATA_DIR, "std.json"), "w") as f:
    json.dump(std_list, f)

print("✅ Converted mean.npy and std.npy to JSON")
print("Mean length:", len(mean_list))
print("Std length:", len(std_list))
