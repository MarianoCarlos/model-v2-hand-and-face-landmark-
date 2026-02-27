import torch
import torch.nn as nn
import json
import os
import onnx

# -------------------------
# Paths
# -------------------------

DATA_DIR = "output_static_v4"
MODEL_DIR = "output_static_v4/model"
ONNX_PATH = os.path.join(MODEL_DIR, "sign_model.onnx")

os.makedirs(MODEL_DIR, exist_ok=True)


# -------------------------
# Model Definition (MUST match training exactly)
# -------------------------

class SignMLP(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(142, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.4),

            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.ReLU(),

            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.net(x)


# -------------------------
# Export Function
# -------------------------

def export():

    print("🔄 Loading labels...")

    with open(os.path.join(DATA_DIR, "labels.json")) as f:
        labels = json.load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("🔄 Loading trained weights...")

    model = SignMLP(len(labels)).to(device)

    model.load_state_dict(
        torch.load(
            os.path.join(MODEL_DIR, "best_model.pt"),
            map_location=device
        )
    )

    model.eval()

    dummy_input = torch.randn(1, 142).to(device)

    # 🧹 Delete old ONNX files to avoid corruption
    if os.path.exists(ONNX_PATH):
        os.remove(ONNX_PATH)

    data_file = ONNX_PATH + ".data"
    if os.path.exists(data_file):
        os.remove(data_file)

    print("🚀 Exporting ONNX (single file)...")

    torch.onnx.export(
    model,
    dummy_input,
    ONNX_PATH,
    input_names=["input"],
    output_names=["logits"],
    dynamic_axes={
        "input": {0: "batch_size"},
        "logits": {0: "batch_size"}
    },
    opset_version=18,
    do_constant_folding=True,
    export_params=True,   # 🔥 ensures weights embedded
    dynamo=False          # 🔥 forces legacy exporter (no .data file)
)


    print("🔍 Verifying ONNX file...")

    model_onnx = onnx.load(ONNX_PATH)
    onnx.checker.check_model(model_onnx)

    print("✅ ONNX export successful!")
    print("📁 File created:", ONNX_PATH)

    if os.path.exists(ONNX_PATH + ".data"):
        print("❌ ERROR: External .data file detected (should not happen)")
    else:
        print("✅ Confirmed: Single-file ONNX model (browser compatible)")


# -------------------------
# Run
# -------------------------

if __name__ == "__main__":
    export()
