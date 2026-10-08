"""
Creates minimal ONNX models to test OnnxNLLFRSimulator against: a scalar
integrator,

    x_next = x + u [+ d]
    y      = x_next

exported with input names "x", "u" (and "d") and output names "y",
"x_next" -- the convention OnnxNLLFRSimulator expects -- plus a custom
"sampling_time" metadata key (read back by
OnnxNLLFRSimulator::validate_model() and checked against
sampling_time_ns). This is the ONNX counterpart of make_test_nllfr_model.py.

Usage:
    python make_test_nllfr_model_onnx.py --out nllfr_test_model.onnx
    python make_test_nllfr_model_onnx.py --disturbance --out nllfr_disturbance_test_model.onnx
"""

import argparse

import onnx
import torch
import torch.nn as nn


class NLLFRTestModel(nn.Module):
    """No disturbance input: forward(x, u) -> (y, x_next)."""

    def forward(self, x: torch.Tensor, u: torch.Tensor):
        x_next = x + u
        y = x_next
        return y, x_next


class NLLFRDisturbanceTestModel(nn.Module):
    """With a disturbance input: forward(x, u, d) -> (y, x_next)."""

    def forward(self, x: torch.Tensor, u: torch.Tensor, d: torch.Tensor):
        x_next = x + u + d
        y = x_next
        return y, x_next


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dt",
        type=float,
        default=0.01,
        help="must match sampling_time_ns passed to OnnxNLLFRSimulator",
    )
    parser.add_argument(
        "--disturbance", action="store_true", help="generate the (x,u,d) variant"
    )
    parser.add_argument("--out", default="nllfr_test_model.onnx")
    args = parser.parse_args()

    model = NLLFRDisturbanceTestModel() if args.disturbance else NLLFRTestModel()
    model.eval()

    x0 = torch.zeros(1, dtype=torch.float64)
    u0 = torch.ones(1, dtype=torch.float64)
    if args.disturbance:
        d0 = torch.ones(1, dtype=torch.float64)
        with torch.no_grad():
            y, x_next = model(x0, u0, d0)
        inputs = (x0, u0, d0)
        input_names = ["x", "u", "d"]
    else:
        with torch.no_grad():
            y, x_next = model(x0, u0)
        inputs = (x0, u0)
        input_names = ["x", "u"]
    print(f"Quick check: step(...) -> y={y.tolist()}, x_next={x_next.tolist()}")

    torch.onnx.export(
        model,
        inputs,
        args.out,
        input_names=input_names,
        output_names=["y", "x_next"],
        opset_version=17,
        dynamo=False,
    )

    # ONNX graphs have no equivalent of TorchScript's extra
    # @torch.jit.export sampling_time() method -- stamp it into the model's
    # custom metadata instead, which OnnxNLLFRSimulator::validate_model()
    # reads back via read_onnx_metadata_double().
    onnx_model = onnx.load(args.out)
    meta = onnx_model.metadata_props.add()
    meta.key = "sampling_time"
    meta.value = str(args.dt)
    onnx.save(onnx_model, args.out)

    print(
        f"Saved ONNX model to '{args.out}' (dt={args.dt}, disturbance={args.disturbance})"
    )


if __name__ == "__main__":
    main()
