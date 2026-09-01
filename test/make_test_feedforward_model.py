"""
Creates the simplest possible TorchScript model to test
TorchFeedforwardSimulator against: a single Linear layer, `y = forward(u)`.

By default it's wired up as a plain integrator gain (nu == ny, weight =
identity * dt, bias = 0), so if you feed it a constant control input and
watch the simulator's `y` accumulate at `u * dt` per cycle, you know the
whole u -> forward() -> y pipeline (including the float32/float64 tensor
plumbing) is working end-to-end.

Usage:
    python make_test_feedforward_model.py
    python make_test_feedforward_model.py --nu 3 --ny 3 --dt 0.01 --dtype float32 --out ff_test.pt
"""

import argparse

import torch
import torch.nn as nn


class FeedforwardTestModel(nn.Module):
    """y = W @ u + b, exported as TorchScript's default `forward` method --
    exactly what TorchNnSimulatorBase::simulate_dynamics() calls by default."""

    def __init__(self, nu: int, ny: int, dt: float, dtype: torch.dtype = torch.float64):
        super().__init__()
        # Cast to the target dtype *before* filling in weights, otherwise
        # values get rounded to float32 first and only then widened back to
        # float64 -- silently baking in float32 precision loss.
        self.linear = nn.Linear(nu, ny, bias=True).to(dtype)
        with torch.no_grad():
            # Identity-ish integrator gain: y = dt * u (only exact when
            # nu == ny; for nu != ny it's just some fixed, inspectable
            # linear map so the test still has predictable output).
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
        help="must match the torch::Dtype passed to TorchFeedforwardSimulator",
    )
    parser.add_argument(
        "--out", default="feedforward_test_model.pt", help="output .pt path"
    )
    args = parser.parse_args()

    torch_dtype = torch.float32 if args.dtype == "float32" else torch.float64

    model = FeedforwardTestModel(args.nu, args.ny, args.dt, torch_dtype)
    model.eval()

    scripted = torch.jit.script(model)

    # Sanity-check with a dummy input before saving, same shape/dtype the
    # simulator will use (a 1-D tensor of length nu).
    dummy_u = torch.ones(args.nu, dtype=torch_dtype)
    y = scripted(dummy_u)
    print(f"Quick check: forward(ones({args.nu})) -> {y.tolist()}")

    scripted.save(args.out)
    print(
        f"Saved TorchScript model to '{args.out}' "
        f"(nu={args.nu}, ny={args.ny}, dtype={args.dtype}, gain={args.dt})"
    )


if __name__ == "__main__":
    main()
