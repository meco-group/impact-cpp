import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os


def plot_mpc_logs(csv_file):
    # --- Load CSV ---
    with open(csv_file, "r") as f:
        # read first line as metadata
        first_line = f.readline().strip()
        if first_line.startswith("#"):
            meta_str = first_line[1:]  # remove #
            meta = {}
            for kv in meta_str.split(","):
                k, v = kv.split("=")
                meta[k.strip()] = float(v)
        else:
            raise RuntimeError("CSV does not contain metadata in the first line")

    nx_current = int(meta["nx_current"])
    ny_current = int(meta["ny_current"])
    nu_current = int(meta["nu_current"])
    dt = float(meta["dt"])
    dt_traj = 0.1

    # Load rest of the CSV
    df = pd.read_csv(csv_file, comment="#")

    # Extract actual states and controls
    x_current = df[[f"x_current_{i}" for i in range(nx_current)]].values.T
    y_current = df[[f"y_current_{i}" for i in range(ny_current)]].values.T
    u_current = df[[f"u_current_{i}" for i in range(nu_current)]].values.T

    time_current = df["timestep"].values * dt
    x1_current = x_current[0, :]
    x2_current = x_current[1, :]
    y1_current = y_current[0, :]
    u_current = u_current[0, :]

    x2_fd = np.gradient(y1_current, dt)

    # Plotting
    fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    axs[0].set_xlabel("time (s)")
    axs[0].set_ylabel("x1")
    axs[1].set_xlabel("time (s)")
    axs[1].set_ylabel("x2")
    axs[2].set_xlabel("time (s)")
    axs[2].set_ylabel("u")

    axs[0].plot(time_current, x1_current, color="steelblue", lw=2, label="estimated x1")
    axs[0].plot(time_current, y1_current, color="firebrick", lw=2, label="measured y1")
    axs[1].plot(time_current, x2_current, color="steelblue", lw=2, label="estimated x2")
    axs[1].plot(
        time_current, x2_fd, color="firebrick", lw=2, label="finite difference y1"
    )
    axs[2].plot(time_current, u_current, color="steelblue", lw=2)
    plt.tight_layout()
    axs[0].legend()
    axs[1].legend()

    # Save figure in same directory as CSV with .png extension
    csv_name = os.path.basename(csv_file)
    png_name = os.path.splitext(csv_name)[0] + ".png"
    png_path = os.path.join(os.path.dirname(csv_file), png_name)
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    print(f"Plot saved to {png_path}")
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    import os
    import glob

    parser = argparse.ArgumentParser(description="Plot MPC log data.")
    parser.add_argument(
        "log_name",
        nargs="?",
        default=None,
        help="Name of the log file (with .csv extension). If not provided, the latest log will be used.",
    )
    args = parser.parse_args()

    log_dir = "log"

    if args.log_name:
        # Use the provided filename
        log_path = os.path.join(log_dir, args.log_name)
    else:
        # Automatically find the latest log file
        csv_files = glob.glob(os.path.join(log_dir, "*.csv"))
        if not csv_files:
            raise FileNotFoundError(f"No .csv log files found in {log_dir}/")
        latest_file = max(csv_files, key=os.path.getmtime)
        log_path = latest_file
        print(f"No log specified — using latest file: {os.path.basename(latest_file)}")

    plot_mpc_logs(log_path)
