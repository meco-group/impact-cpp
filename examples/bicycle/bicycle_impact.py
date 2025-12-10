import impact as im
import casadi as ca
import matplotlib.pyplot as plt

CL_SIM = True
EXPORT = True


mpc = im.MPC(T=5)

L = 3.0

x = mpc.state(5)
px = x[0]
py = x[1]
psi = x[2]
v = x[3]
delta = x[4]
u = mpc.control(2)
a = u[0]
deltadot = u[1]

x0 = mpc.parameter("x_current", 5)

rhs = ca.vertcat(
    x[3] * ca.cos(x[2]),  # pxdot
    x[3] * ca.sin(x[2]),  # pydot
    x[3] / L * ca.tan(x[4]),  # psidot
    u[0],  # vdot
    u[1],  # deltadot
)
mpc.set_der(x, rhs)

mpc.subject_to(mpc.at_t0(x) == x0)
# mpc.subject_to(p <= 0)
mpc.subject_to(-10 <= (v <= 10), include_first=False)
# mpc.subject_to(-2 <= (u <= 2))

xref = ca.vertcat(0, 0.0, 0, 5, 0)
uref = ca.vertcat(0, 0)
dx = x - xref
du = u - uref

Q = ca.diag([0, 0.1, 0, 0.1, 0])
R = ca.diag([1, 1])
mpc.add_objective(mpc.sum(dx.T @ Q @ dx + du.T @ R @ du))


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
            "print_level": 0,
        },
    },
)

mpc.set_value(x0, ca.vertcat(0, 0.1, 0, 0, 0))

sol = mpc.solve()

ts, xs = sol.sample(x, grid="integrator")
ts, us = sol.sample(u, grid="integrator")
xs = xs.T
us = us.T


plt.figure()
plt.subplot(2, 1, 1)
plt.plot(xs[0, :], xs[1, :], color="steelblue", label="position (m)")
plt.legend()
plt.subplot(2, 1, 2)
plt.plot(ts, us[0, :], color="steelblue", label="acceleration (control) (m/s^2)")
plt.plot(ts, us[1, :], color="steelblue", label="acceleration (control) (m/s^2)")


## Closed loop sim:
if CL_SIM:
    import numpy as np

    def create_rk4_function(dt):
        x = ca.MX.sym("x", 5)
        u = ca.MX.sym("u", 2)
        rhs = ca.vertcat(
            x[3] * ca.cos(x[2]),
            x[3] * ca.sin(x[2]),
            x[3] / L * ca.tan(x[4]),
            u[0],
            u[1],
        )
        f = ca.Function("f", [x, u], [rhs])

        k1 = dt * f(x, u)
        k2 = dt * f(x + k1 / 2, u)
        k3 = dt * f(x + k2 / 2, u)
        k4 = dt * f(x + k3, u)
        xnext = x + (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
        return ca.Function("rk4_step", [x, u], [xnext])

    dt = 0.1
    sim_steps = 100
    x_current = np.array([0, 0.1, 0, 0, 0], dtype=float)

    rk4_step = create_rk4_function(dt / 10)

    # Storage for plotting
    x_hist = [x_current.copy()]
    # u_hist = [np.array([0.0, 0.0]), np.array([0.0, 0.0])]
    u_hist = []
    planned_x_trajs = []
    planned_u_trajs = []

    # --- Closed-loop loop ---
    for k in range(sim_steps):
        print(k)
        # Set current state
        print(x_current)
        mpc.set_value(x0, x_current)
        sol = mpc.solve()

        # Sample planned trajectory
        ts, xs = sol.sample(x, grid="integrator")
        ts, us = sol.sample(u, grid="integrator")
        xs = np.array(xs).T
        us = np.array(us).T

        planned_x_trajs.append(xs)
        planned_u_trajs.append(us)

        # Apply first control
        u_hist.append(us[:, 0])
        u_apply = u_hist[-1]
        print(u_apply)

        # Integrate plant with RK4
        for _ in range(10):
            print(x_current)
            print(u_apply)
            x_next = np.array(rk4_step(x_current, u_apply)).squeeze()
            x_current = x_next
        x_hist.append(x_current.copy())

    # --- Convert logs ---
    x_hist = np.array(x_hist)
    u_hist = np.array(u_hist)

    # --- Plot ---
    fig, axs = plt.subplots(2, 1, figsize=(10, 8), sharex=False)

    # --- Planned trajectories (grey) ---
    for k, (xs, us) in enumerate(zip(planned_x_trajs, planned_u_trajs)):
        # Predicted state path
        axs[0].plot(xs[0, :], xs[1, :], color="lightgrey", alpha=0.6)

        # Predicted control path, shifted in time
        t_opt = np.arange(us.shape[1]) * dt + k * dt
        axs[1].plot(t_opt, us[0, :], color="lightgrey", alpha=0.5)
        axs[1].plot(t_opt, us[1, :], color="lightgrey", alpha=0.5)

    # --- Executed (actual) trajectory ---
    axs[0].plot(
        x_hist[:, 0], x_hist[:, 1], color="steelblue", lw=2, label="executed path"
    )
    axs[0].set_xlabel("px (m)")
    axs[0].set_ylabel("py (m)")
    axs[0].legend()
    axs[0].grid(True)

    time = np.arange(len(u_hist)) * dt
    axs[1].plot(time, u_hist[:, 0], color="steelblue", lw=2, label="a (m/s²)")
    axs[1].plot(time, u_hist[:, 1], color="firebrick", lw=2, label="deltadot (rad/s)")
    axs[1].set_xlabel("time (s)")
    axs[1].set_ylabel("controls")
    axs[1].legend()
    axs[1].grid(True)

    plt.tight_layout()

    # plt.show()
    plt.savefig("bicycle.png")

# Export
if EXPORT:
    mpc.export("bicycle")
