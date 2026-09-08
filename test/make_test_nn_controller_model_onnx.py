"""
Creates a tiny ONNX model to test OnnxNnController against: a one-step
PI-like control law

    e      = yref - y
    u      = kp * e + x        (x is the *previous* cycle's controller state)
    x_next = x + ki * e

exported with input names "yref", "y", "x" (each shape (1, n)) and output
names "u", "x_next" -- the convention OnnxNnController expects. This is the
ONNX counterpart of make_test_nn_controller_model.py.

Usage:
    python make_test_nn_controller_model_onnx.py
    python make_test_nn_controller_model_onnx.py --kp 2.0 --ki 0.5 --out ctrl_test.onnx
"""

import argparse

import torch
import torch.nn as nn


class NnControllerTestModel(nn.Module):
    """u = kp*(yref - y) + x; x_next = x + ki*(yref - y)."""

    def __init__(self, kp: float, ki: float):
        super().__init__()
        self.kp = kp
        self.ki = ki

    def forward(self, yref: torch.Tensor, y: torch.Tensor, x: torch.Tensor):
        e = yref - y
        u = self.kp * e + x
        x_next = x + self.ki * e
        return u, x_next


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--n",
        type=int,
        default=1,
        help="ny_ctrl == nu == ctrl_state_dim, for the sanity check only",
    )
    parser.add_argument("--kp", type=float, default=1.0)
    parser.add_argument("--ki", type=float, default=1.0)
    parser.add_argument("--out", default="nn_controller_test_model.onnx")
    args = parser.parse_args()

    model = NnControllerTestModel(args.kp, args.ki)
    model.eval()

    dummy = torch.zeros(1, args.n, dtype=torch.float32)
    with torch.no_grad():
        u, x_next = model(dummy, dummy, dummy)
    print(
        f"Quick check: forward(zeros(1,{args.n})) -> u={u.tolist()}, x_next={x_next.tolist()}"
    )

    torch.onnx.export(
        model,
        (dummy, dummy, dummy),
        args.out,
        input_names=["yref", "y", "x"],
        output_names=["u", "x_next"],
        opset_version=17,
        dynamo=False,
    )
    print(f"Saved ONNX model to '{args.out}' (kp={args.kp}, ki={args.ki})")


if __name__ == "__main__":
    main()
