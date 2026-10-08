import impact as im
import casadi as ca
import matplotlib.pyplot as plt

CL_SIM = False
EXPORT = True


mpc = im.MPC(T=5)

x = mpc.state(2)
p = x[0]
v = x[1]
u = mpc.control()
x0 = mpc.parameter("x_current", 2)
umax = mpc.parameter("umax", 1)

rhs = ca.vertcat(v, u)
mpc.set_der(x, rhs)

mpc.subject_to(mpc.at_t0(x) == x0)
mpc.subject_to((-umax <= u) <= umax)
mpc.subject_to((-0.5 <= v) <= 0.5, include_first=False)


Q = ca.diag([10, 1])
R = ca.diag([1])
S = 1e5
mpc.add_objective(mpc.sum(x.T @ Q @ x + u.T @ R @ u))


mpc.method(im.MultipleShooting(N=50, M=1, intg="rk"))
mpc.solver(
    "fatrop",
    {
        "expand": True,
        "structure_detection": "auto",
        "verbose": False,
        "print_time": False,
        "error_on_fail": True,
        "fatrop": {
            "tol": 1e-4,
            "print_level": 1,
        },
    },
)

mpc.set_value(x0, ca.vertcat(1, 0))
mpc.set_value(umax, 0.5)

sol = mpc.solve()

ts, xs = sol.sample(x, grid="integrator")
ts, us = sol.sample(u, grid="integrator")
xs = xs.T


plt.figure()
plt.subplot(2, 1, 1)
plt.plot(ts, xs[0, :], color="steelblue", label="position (m)")
plt.plot(ts, xs[1, :], color="firebrick", label="velocity (m/s)")
plt.legend()
plt.subplot(2, 1, 2)
plt.plot(ts, us, color="steelblue", label="acceleration (control) (m/s^2)")


## Closed loop sim:
if CL_SIM:
    import numpy as np

    def create_rk4_function(dt):
        x = ca.MX.sym("x", 2)
        u = ca.MX.sym("u", 1)
        rhs = ca.vertcat(x[1], u[0])
        f = ca.Function("f", [x, u], [rhs])

        k1 = dt * f(x, u)
        k2 = dt * f(x + k1 / 2, u)
        k3 = dt * f(x + k2 / 2, u)
        k4 = dt * f(x + k3, u)
        xnext = x + (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
        return ca.Function("rk4_step", [x, u], [xnext])

    dt = 0.1
    sim_steps = 50
    x_current = np.array([1, 0], dtype=float)

    rk4_step = create_rk4_function(dt)

    # Storage for plotting
    x_hist = [x_current.copy()]
    u_hist = []
    # u_hist = [np.array([0.0]), np.array([0.0])]
    planned_x_trajs = []
    planned_u_trajs = []

    # --- Closed-loop loop ---
    for k in range(sim_steps):
        print(k)
        # Set current state
        mpc.set_value(x0, x_current)
        sol = mpc.solve()

        # Sample planned trajectory
        ts, xs = sol.sample(x, grid="integrator")
        ts, us = sol.sample(u, grid="integrator")
        us = us.reshape(-1, 1)
        xs = np.array(xs).T
        us = np.array(us).T

        planned_x_trajs.append(xs)
        planned_u_trajs.append(us)

        # Apply first control
        u_hist.append(us[:, 0])
        u_apply = u_hist[-1]

        # if k == 0:
        #     u_apply = np.array([0.0])
        # else:
        #     u_apply = u_hist[-1]

        # Integrate plant with RK4
        x_next = np.array(rk4_step(x_current, u_apply)).squeeze()
        x_current = x_next
        x_hist.append(x_current.copy())

    # --- Convert logs ---
    x_hist = np.array(x_hist)
    u_hist = np.array(u_hist)

    # --- Plot ---
    fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=False)

    # --- Planned trajectories (grey) ---
    for k, (xs, us) in enumerate(zip(planned_x_trajs, planned_u_trajs)):
        # Predicted state path
        t_opt = np.arange(xs.shape[1]) * dt + k * dt
        axs[0].plot(t_opt, xs[0, :], color="lightgrey", alpha=0.6)
        axs[1].plot(t_opt, xs[1, :], color="lightgrey", alpha=0.6)

        # Predicted control path, shifted in time
        t_opt = np.arange(us.shape[1]) * dt + k * dt
        axs[2].plot(t_opt, us[0, :], color="lightgrey", alpha=0.5)

    # --- Executed (actual) trajectory ---
    time = np.arange(len(x_hist)) * dt
    axs[0].plot(time, x_hist[:, 0], color="steelblue", lw=2, label="executed path")
    axs[0].set_xlabel("time (s)")
    axs[0].set_ylabel("position (m)")
    axs[0].legend()
    axs[0].grid(True)

    axs[1].plot(time, x_hist[:, 1], color="steelblue", lw=2, label="velocity (m/s)")
    axs[1].set_xlabel("time (s)")
    axs[1].set_ylabel("velocity (m/s)")
    axs[1].legend()
    axs[1].grid(True)

    time = np.arange(len(u_hist)) * dt
    axs[2].plot(time, u_hist[:, 0], color="steelblue", lw=2, label="a (m/s²)")
    axs[2].set_xlabel("time (s)")
    axs[2].set_ylabel("control input")
    axs[2].legend()
    axs[2].grid(True)

    plt.tight_layout()

    # plt.show()
    plt.savefig("double_integrator_mpc.png")

if EXPORT:
    mpc.export("double_integrator")
