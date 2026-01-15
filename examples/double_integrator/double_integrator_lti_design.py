import casadi as ca
import numpy as np
import control as ctrl
import matplotlib.pyplot as plt


INVERTED = False

# Double integrator model
x = ca.SX.sym("x", 2)  # state: [position, velocity]
p, v = x[0], x[1]
u = ca.SX.sym("u", 1)  # input: acceleration
a = u[0]

dt = 0.1


xdot = ca.vertcat(
    v,
    a,
)
f = ca.Function("f", [x, u], [xdot])

f.save("double_integrator_nonlinear_model.casadi")

# Linearize around the equilibrium point
x_eq = ca.DM([0, 0])
u_eq = ca.DM([0])
dfdx = ca.Function("dfdx", [x, u], [ca.jacobian(f(x, u), x)])
dfdu = ca.Function("dfdu", [x, u], [ca.jacobian(f(x, u), u)])
A = dfdx(x_eq, u_eq)
B = dfdu(x_eq, u_eq)

Ad = ca.DM.eye(A.shape[0]) + A * dt
Bd = B * dt

# open loop poles
eigenvalues = np.linalg.eigvals(A)
print("Open loop poles:", eigenvalues)
# [-0.4060428+8.04487683j -0.4060428-8.04487683j  0.       +0.j  0.       +0.j        ]

# Design continuous-time poles
pc = [-1.1, -1]
# Transform to discrete poles
pd = [np.exp(p * dt) for p in pc]

# Design state feedback controller using pole placement
K = ca.DM(ctrl.place(Ad, Bd, pd))


print("State feedback gain K:", K)
print("Closed loop poles:", np.linalg.eigvals(A - B @ K))


# Simulate open-loop system
def create_rk4_function(dt, f):
    k1 = dt * f(x, u)
    k2 = dt * f(x + k1 / 2, u)
    k3 = dt * f(x + k2 / 2, u)
    k4 = dt * f(x + k3, u)
    xnext = x + (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
    return ca.Function("rk4_step", [x, u], [xnext])


rk4_step = create_rk4_function(dt, f)

N = 100
x0 = ca.DM([1, 0])
x_free_log = ca.DM.zeros((N, 2))
u_free_log = ca.DM.zeros((N, 1))
x_free_next = ca.DM.zeros(2)

for i in range(N):
    x_current = x0 if i == 0 else x_free_next
    u_current = 0
    x_free_next = rk4_step(x_current, u_current)
    # print(f"Step {i}: x = {x_current}, u = {u_current}")
    x_free_log[i, :] = np.array(x_current).squeeze()
    u_free_log[i, :] = np.array(u_current).squeeze()


# Simulate closed-loop system
x_log = ca.DM.zeros((N, 2))
u_log = ca.DM.zeros((N, 1))
x_next = ca.DM.zeros(2)  # initial condition

for i in range(N):
    x_current = x0 if i == 0 else x_next
    u_current = -K @ (x_current - x_eq)
    x_next = rk4_step(x_current, u_current)
    # print(f"Step {i}: x = {x_current}, u = {u_current}")
    x_log[i, :] = np.array(x_current).squeeze()
    u_log[i, :] = np.array(u_current).squeeze()


time = np.arange(N) * dt

plt.figure(figsize=(10, 8))
plt.subplot(3, 1, 1)
plt.plot(time, x_free_log[:, 0], label="x1 free", color="gray")
plt.plot(time, x_log[:, 0], label="x1")
plt.ylabel("x1")
plt.subplot(3, 1, 2)
plt.plot(time, x_free_log[:, 1], label="x2 free", color="gray")
plt.plot(time, x_log[:, 1], label="x2")
plt.ylabel("x2")
plt.subplot(3, 1, 3)
plt.plot(time, u_free_log[:, 0], label="u free", color="gray")
plt.plot(time, u_log[:, 0], label="u")
plt.ylabel("u")
plt.xlabel("Time (s)")
plt.tight_layout()
# plt.show()
plt.savefig("double_integrator_lti_sf.png")
