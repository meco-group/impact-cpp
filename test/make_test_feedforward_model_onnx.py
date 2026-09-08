"""
Creates the simplest possible ONNX model to test OnnxFeedforwardSimulator
against: a single Linear layer, `y = forward(u)`, exported with input name
"u" and output name "y" (the convention OnnxFeedforwardSimulator expects).

This is the ONNX counterpart of make_test_feedforward_model.py -- see that
file's docstring for the rationale behind the identity-ish integrator gain.

Usage:
    python make_test_feedforward_model_onnx.py
    python make_test_feedforward_model_onnx.py --nu 3 --ny 3 --dt 0.01 --dtype float32 --out ff_test.onnx
"""

import argparse

import torch
import torch.nn as nn


class FeedforwardTestModel(nn.Module):
    """y = W @ u + b -- exported as the ONNX graph's default input -> output."""

    def __init__(self, nu: int, ny: int, dt: float, dtype: torch.dtype = torch.float64):
        super().__init__()
        # Cast to the target dtype *before* filling in weights, otherwise
        # values get rounded to float32 first and only then widened back to
        # float64 -- silently baking in float32 precision loss.
        self.linear = nn.Linear(nu, ny, bias=True).to(dtype)
        with torch.no_grad():
            self.linear.weight.zero_()
            for i in range(min(nu, ny)):
                self.linear.weight[i, i] = dt
            self.linear.bias.zero_()

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return self.linear(u)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nu", type=int, default=2, help="number of control inputs")
    parser.add_argument("--ny", type=int, default=2, help="number of measured outputs")
    parser.add_argument(
        "--dt", type=float, default=0.01, help="gain used as the integrator step"
    )
    parser.add_argument(
        "--dtype",
        choices=["float32", "float64"],
        default="float64",
        help="must match the OnnxDtype passed to OnnxFeedforwardSimulator",
    )
    parser.add_argument(
        "--out", default="feedforward_test_model.onnx", help="output .onnx path"
    )
    args = parser.parse_args()

    torch_dtype = torch.float32 if args.dtype == "float32" else torch.float64

    model = FeedforwardTestModel(args.nu, args.ny, args.dt, torch_dtype)
    model.eval()

    dummy_u = torch.ones(args.nu, dtype=torch_dtype)
    with torch.no_grad():
        y = model(dummy_u)
    print(f"Quick check: forward(ones({args.nu})) -> {y.tolist()}")

    torch.onnx.export(
        model,
        (dummy_u,),
        args.out,
        input_names=["u"],
        output_names=["y"],
        opset_version=17,
        dynamo=False,
    )
    print(
        f"Saved ONNX model to '{args.out}' "
        f"(nu={args.nu}, ny={args.ny}, dtype={args.dtype}, gain={args.dt})"
    )


if __name__ == "__main__":
    main()
