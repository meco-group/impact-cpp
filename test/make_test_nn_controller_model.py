"""
Creates a tiny TorchScript model to test TorchNnController against: a
one-step PI-like control law

    e      = yref - y
    u      = kp * e + x        (x is the *previous* cycle's controller state)
    x_next = x + ki * e

returned as the (u, x_next) tuple TorchNnController::compute_control()
expects from the model's default `forward(yref, y, x)` method. Shapes are
(1, n) to match the {1, ny_ctrl_}/{1, nx_} tensors TorchNnController wires
up internally (always float32 -- see torch_nn_controller.hpp).

Usage:
    python make_test_nn_controller_model.py
    python make_test_nn_controller_model.py --kp 2.0 --ki 0.5 --out ctrl_test.pt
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
    parser.add_argument("--out", default="nn_controller_test_model.pt")
    args = parser.parse_args()

    model = NnControllerTestModel(args.kp, args.ki)
    model.eval()
    scripted = torch.jit.script(model)

    # Sanity-check with dummy (1, n) float32 inputs, same shape/dtype the
    # controller will use.
    dummy = torch.zeros(1, args.n, dtype=torch.float32)
    u, x_next = scripted(dummy, dummy, dummy)
    print(
        f"Quick check: forward(zeros(1,{args.n})) -> u={u.tolist()}, x_next={x_next.tolist()}"
    )

    scripted.save(args.out)
    print(f"Saved TorchScript model to '{args.out}' (kp={args.kp}, ki={args.ki})")


if __name__ == "__main__":
    main()
