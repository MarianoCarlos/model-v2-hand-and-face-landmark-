import torch
import torch.nn as nn
import json
import os
import onnx

DATA_DIR = "output_static_v4"
MODEL_DIR = "output_static_v4/model"
ONNX_PATH = os.path.join(MODEL_DIR, "sign_model.onnx")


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


def export():
    with open(os.path.join(DATA_DIR, "labels.json")) as f:
        labels = json.load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = SignMLP(len(labels)).to(device)
    model.load_state_dict(
        torch.load(os.path.join(MODEL_DIR, "best_model.pt"),
                   map_location=device)
    )
    model.eval()

    dummy = torch.randn(1, 142).to(device)

    torch.onnx.export(
        model,
        dummy,
        ONNX_PATH,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "logits": {0: "batch_size"}
        },
        opset_version=17
    )

    model_onnx = onnx.load(ONNX_PATH)
    onnx.checker.check_model(model_onnx)

    print("✅ ONNX export successful and verified")


if __name__ == "__main__":
    export()
