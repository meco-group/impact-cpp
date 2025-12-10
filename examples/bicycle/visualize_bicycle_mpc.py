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
    nu_current = int(meta["nu_current"])
    nx_opt = int(meta["nx_opt"])
    nu_opt = int(meta["nu_opt"])
    dt = float(meta["dt"])
    dt_traj = 0.1

    # Load rest of the CSV
    df = pd.read_csv(csv_file, comment="#")

    # Extract actual states and controls
    x_current = df[[f"x_current_{i}" for i in range(nx_current)]].values.T
    u_current = df[[f"u_current_{i}" for i in range(nu_current)]].values.T

    # Extract planned trajectories
    x_opt_cols = [f"x_opt_{i}" for i in range(nx_opt)]
    x_opt_data = df[x_opt_cols].values
    u_opt_cols = df[[f"u_opt_{i}" for i in range(nu_opt)]]
    u_opt_data = u_opt_cols.values
    n_steps = x_opt_data.shape[0]

    # Prepare x1_opt and x2_opt for plotting
    x1_opt_all = []
    x2_opt_all = []
    x3_opt_all = []
    x4_opt_all = []
    x5_opt_all = []
    u1_opt_all = []
    u2_opt_all = []
    time_opt_all = []

    for t in range(n_steps):
        x_traj = x_opt_data[t].reshape(-1, nx_current).T
        u_traj = u_opt_data[t].reshape(-1, nu_current).T

        n_traj_steps = x_traj.shape[1]
        x1_opt_all.append(x_traj[0, :])
        x2_opt_all.append(x_traj[1, :])
        x3_opt_all.append(x_traj[2, :])
        x4_opt_all.append(x_traj[3, :])
        x5_opt_all.append(x_traj[4, :])
        u1_opt_all.append(u_traj[0, :])
        u2_opt_all.append(u_traj[1, :])
        time_opt_all.append(np.arange(n_traj_steps) * dt_traj + t * dt)

    time_current = df["timestep"].values * dt
    x1_current = x_current[0, :]
    x2_current = x_current[1, :]
    u1_current = u_current[0, :]
    u2_current = u_current[1, :]

    # Plotting
    fig, axs = plt.subplots(2, 1, figsize=(10, 8), sharex=False)
    axs[0].set_xlabel("px (m)")
    axs[0].set_ylabel("py (m)")
    axs[1].set_xlabel("time (s)")
    axs[1].set_ylabel("u1, u2")

    for step in range(n_steps):
        # Planned state 1
        axs[0].plot(x1_opt_all[step], x2_opt_all[step], color="lightgrey", alpha=0.5)

        # planned control input
        axs[1].plot(
            time_opt_all[step][:-1], u1_opt_all[step], color="lightgrey", alpha=0.5
        )
        axs[1].plot(
            time_opt_all[step][:-1], u2_opt_all[step], color="lightgrey", alpha=0.5
        )

    axs[0].plot(x1_current, x2_current, color="steelblue", lw=2)
    axs[1].plot(time_current, u1_current, color="steelblue", lw=2)
    axs[1].plot(time_current, u2_current, color="firebrick", lw=2)
    plt.tight_layout()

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
