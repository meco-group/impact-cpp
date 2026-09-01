"""
Creates minimal TorchScript models to test TorchNLLFRSimulator against: a
scalar integrator,

    x_next = x + u [+ d]
    y      = x_next

exported as the `step(x, u[, d]) -> (y, x_next)` method
TorchNLLFRSimulator::simulate_dynamics() calls (via `run_method`, so `step`
needs @torch.jit.export -- it isn't the module's default `forward`), plus
the `sampling_time() -> float` method TorchNLLFRSimulator::validate_model()
checks against sampling_time_ns.

Usage:
    python make_test_nllfr_model.py --out nllfr_test_model.pt
    python make_test_nllfr_model.py --disturbance --out nllfr_disturbance_test_model.pt
"""

import argparse

import torch
import torch.nn as nn


class NLLFRTestModel(nn.Module):
    """No disturbance input: step(x, u) -> (y, x_next)."""

    def __init__(self, dt: float):
        super().__init__()
        self.dt = dt

    # Trivial, typed forward so torch.jit.script has something valid to
    # compile for the module's default entry point; the simulator only
    # ever calls step()/sampling_time() via run_method().
    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return u

    @torch.jit.export
    def sampling_time(self) -> float:
        return self.dt

    @torch.jit.export
    def step(self, x: torch.Tensor, u: torch.Tensor):
        x_next = x + u
        y = x_next
        return y, x_next


class NLLFRDisturbanceTestModel(nn.Module):
    """With a disturbance input: step(x, u, d) -> (y, x_next)."""

    def __init__(self, dt: float):
        super().__init__()
        self.dt = dt

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return u

    @torch.jit.export
    def sampling_time(self) -> float:
        return self.dt

    @torch.jit.export
    def step(self, x: torch.Tensor, u: torch.Tensor, d: torch.Tensor):
        x_next = x + u + d
        y = x_next
        return y, x_next


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dt",
        type=float,
        default=0.01,
        help="must match sampling_time_ns passed to TorchNLLFRSimulator",
    )
    parser.add_argument(
        "--disturbance", action="store_true", help="generate the step(x,u,d) variant"
    )
    parser.add_argument("--out", default="nllfr_test_model.pt")
    args = parser.parse_args()

    model = (
        NLLFRDisturbanceTestModel(args.dt)
        if args.disturbance
        else NLLFRTestModel(args.dt)
    )
    model.eval()
    scripted = torch.jit.script(model)

    x0 = torch.zeros(1, dtype=torch.float64)
    u0 = torch.ones(1, dtype=torch.float64)
    if args.disturbance:
        y, x_next = scripted.step(x0, u0, torch.ones(1, dtype=torch.float64))
    else:
        y, x_next = scripted.step(x0, u0)
    print(f"Quick check: step(...) -> y={y.tolist()}, x_next={x_next.tolist()}")

    scripted.save(args.out)
    print(
        f"Saved TorchScript model to '{args.out}' (dt={args.dt}, disturbance={args.disturbance})"
    )


if __name__ == "__main__":
    main()
