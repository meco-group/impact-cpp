import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import glob
import argparse
from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass
class ExperimentData:
    time: np.ndarray
    y: np.ndarray
    u: np.ndarray
    yref: np.ndarray
    dt: float
    meta: Dict


def load_ctrl_data_csv(csv_file) -> ExperimentData:
    """Loads CSV with robust metadata and matrix parsing."""
    with open(csv_file, "r") as f:
        first_line = f.readline().strip()
        if not first_line.startswith("#"):
            raise RuntimeError("CSV does not contain metadata in the first line")

        meta_str = first_line[1:].strip()
        meta = {}

        for kv in meta_str.split(","):
            k, v = kv.split("=")
            k, v = k.strip(), v.strip()

            if v.startswith("[") and v.endswith("]"):
                content = v[1:-1].strip()
                if ";" in content:  # Matrix handling
                    rows = content.split(";")
                    meta[k] = np.array([[float(x) for x in r.split()] for r in rows])
                else:  # List handling
                    meta[k] = np.array([float(x) for x in content.split()])
            else:
                try:
                    meta[k] = float(v)
                except ValueError:
                    meta[k] = v

    nx = int(meta.get("nx_current", 0))
    ny = int(meta.get("ny_current", 0))
    nu = int(meta.get("nu_current", 0))
    dt = float(meta.get("dt", 0.01))

    df = pd.read_csv(csv_file, comment="#")

    return ExperimentData(
        time=df["timestep"].values * dt,
        y=np.ascontiguousarray(df[[f"y_current_{i}" for i in range(ny)]].values.T),
        u=np.ascontiguousarray(df[[f"u_current_{i}" for i in range(nu)]].values.T),
        yref=(
            np.ascontiguousarray(df[[f"y_ref_{i}" for i in range(ny)]].values.T)
            if "y_ref_0" in df
            else np.array([])
        ),
        dt=dt,
        meta=meta,
    )


def plot_experiment_logs(csv_path: str):
    """Loads data and generates the 2-panel plot (Velocity/Torque)."""
    data = load_ctrl_data_csv(csv_path)

    fig, axs = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # Panel 0: Velocity / Output
    axs[0].plot(data.time, data.y[0, :], color="steelblue", lw=2, label="Measured")
    if data.yref.size > 0:
        axs[0].plot(
            data.time,
            data.yref[0, :],
            color="grey",
            linestyle="--",
            lw=1.5,
            label="Reference",
        )

    axs[0].set_ylabel("Velocity (rad/s)")
    axs[0].legend(loc="upper right")
    axs[0].grid(True, linestyle="--", alpha=0.5)

    # Panel 1: Torque / Control Input
    axs[1].plot(data.time, data.u[0, :], color="steelblue", lw=2)
    axs[1].set_ylabel("Torque (u)")
    axs[1].set_xlabel("Time (s)")
    axs[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()

    # Save logic
    png_path = os.path.splitext(csv_path)[0] + ".png"
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    print(f"Plot saved to: {png_path}")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot Control Logs.")
    parser.add_argument(
        "log_name", nargs="?", default=None, help="CSV file in 'log/' folder"
    )
    args = parser.parse_args()

    log_dir = "log"

    if args.log_name:
        # If user provides a path, use it; otherwise check in log_dir
        log_path = (
            args.log_name
            if os.path.exists(args.log_name)
            else os.path.join(log_dir, args.log_name)
        )
    else:
        # Find latest
        csv_files = glob.glob(os.path.join(log_dir, "*.csv"))
        if not csv_files:
            print(f"No log files found in {log_dir}/")
            exit(1)
        log_path = max(csv_files, key=os.path.getmtime)
        print(f"Using latest log: {os.path.basename(log_path)}")

    plot_experiment_logs(log_path)
