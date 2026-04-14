# import numpy as np
# import control as ct
# import matplotlib.pyplot as plt


# def design_pi_lead_discretized(Kp, Ti, alpha, T_lead, Ts):
#     """
#     Designs a PI + Lead controller and returns its Tustin-discretized state space.

#     Parameters:
#     Kp      : Proportional Gain
#     Ti      : Integration Time (seconds)
#     alpha   : Lead parameter (0 < alpha < 1)
#     T_lead  : Lead time constant
#     Ts      : Sampling time (seconds)
#     """

#     # 1. Define the Continuous PI Controller: Kp * (1 + 1/(Ti*s))
#     # s = (Ti*s + 1) / (Ti*s)
#     num_pi = [Kp * Ti, Kp]
#     den_pi = [Ti, 0]
#     C_pi = ct.TransferFunction(num_pi, den_pi)

#     # 2. Define the Continuous Lead Compensator: (1 + T*s) / (1 + alpha*T*s)
#     num_lead = [T_lead, 1]
#     den_lead = [alpha * T_lead, 1]
#     C_lead = ct.TransferFunction(num_lead, den_lead)

#     # 3. Combined Continuous Controller
#     C_cont = C_pi * C_lead

#     # 4. Discretize using Tustin (Bilinear) Transformation
#     C_disc = ct.sample_system(C_cont, Ts, method="tustin")

#     # 5. Convert to State-Space Representation (A, B, C, D)
#     ss_disc = ct.tf2ss(C_disc)

#     return ss_disc, C_disc


# def simulate_system(ss_disc, Ts, duration=10.0):
#     # 1. Define the Continuous Plant (Double Integrator)
#     # x_dot = [0 1; 0 0]x + [0; 1]u
#     # y = [1 0]x
#     A_p = [[0, 1], [0, 0]]
#     B_p = [[0], [1]]
#     C_p = [[1, 0]]
#     D_p = [[0]]
#     plant = ct.ss(A_p, B_p, C_p, D_p)

#     # 2. Discretize the Plant
#     plant_disc = ct.sample_system(plant, Ts, method="zoh")

#     # 3. Create Closed-Loop System
#     # Feedback structure: u = C * (ref - y)
#     # We use ct.feedback(Controller * Plant, 1)
#     closed_loop = ct.feedback(ss_disc * plant_disc, 1)

#     # 4. Simulation Time and Reference (Step Input)
#     t = np.arange(0, duration, Ts)
#     ref = np.ones_like(t)

#     # 5. Run Simulation
#     t_out, y_out = ct.forced_response(closed_loop, t, ref)

#     return t_out, y_out, ref


# # --- Parameters (from your snippet) ---
# Kp_val = 5
# Ti_val = 1e4  # Very slow integration, acting almost like a PD+Lead
# alpha_val = 0.01
# T_lead_val = 1.0
# T_sampling = 0.01

# # Compute Controller
# system_ss, system_tf = design_pi_lead_discretized(
#     Kp_val, Ti_val, alpha_val, T_lead_val, T_sampling
# )

# print("--- Discrete Transfer Function (Tustin) ---")
# print(system_tf)

# print("\n--- Discrete State Space Matrices ---")
# print(f"A:\n{system_ss.A}")
# print(f"B:\n{system_ss.B}")
# print(f"C:\n{system_ss.C}")
# print(f"D:\n{system_ss.D}")


# # Run Simulation
# t, y, r = simulate_system(system_ss, T_sampling)

# # Plotting
# plt.figure(figsize=(10, 5))
# plt.plot(t, r, color="grey", linestyle="--", label="Reference")
# plt.plot(t, y, color="steelblue", label="System Output (Position)")
# plt.title("PI+Lead Control of Double Integrator")
# plt.xlabel("Time [s]")
# plt.ylabel("Output")
# plt.grid(True)
# plt.legend()
# plt.savefig("pi_lead_response.png", dpi=300, bbox_inches="tight")

import numpy as np
import control as ct
import matplotlib.pyplot as plt


def design_pi_lead_discretized(Kp, Ti, alpha, T_lead, Ts):
    """
    Designs a PI + Lead controller and returns its Tustin-discretized state space.

    Parameters:
    Kp      : Proportional Gain
    Ti      : Integration Time (seconds)
    alpha   : Lead parameter (0 < alpha < 1)
    T_lead  : Lead time constant
    Ts      : Sampling time (seconds)
    """

    # 1. Define the Continuous PI Controller: Kp * (1 + 1/(Ti*s))
    # s = (Ti*s + 1) / (Ti*s)
    num_pi = [Kp * Ti, Kp]
    den_pi = [Ti, 0]
    C_pi = ct.TransferFunction(num_pi, den_pi)

    # 2. Define the Continuous Lead Compensator: (1 + T*s) / (1 + alpha*T*s)
    num_lead = [T_lead, 1]
    den_lead = [alpha * T_lead, 1]
    C_lead = ct.TransferFunction(num_lead, den_lead)

    # 3. Combined Continuous Controller
    C_cont = C_pi * C_lead

    # 4. Discretize using Tustin (Bilinear) Transformation
    C_disc = ct.sample_system(C_cont, Ts, method="tustin")

    # 5. Convert to State-Space Representation (A, B, C, D)
    ss_disc = ct.tf2ss(C_disc)

    return ss_disc, C_disc


def simulate_system(ss_disc, Ts, duration=10.0):
    # 1. Define the Continuous Plant (Double Integrator)
    # x_dot = [0 1; 0 0]x + [0; 1]u
    # y = [1 0]x
    A_p = [[0, 1], [0, 0]]
    B_p = [[0], [1]]
    C_p = [[1, 0]]
    D_p = [[0]]
    plant = ct.ss(A_p, B_p, C_p, D_p)

    # 2. Discretize the Plant
    plant_disc = ct.sample_system(plant, Ts, method="zoh")

    # 3. Create Closed-Loop System
    # Feedback structure: u = C * (ref - y)
    # We use ct.feedback(Controller * Plant, 1)
    closed_loop = ct.feedback(ss_disc * plant_disc, 1)

    # 4. Simulation Time and Reference (Step Input)
    t = np.arange(0, duration, Ts)
    ref = np.ones_like(t)

    # 5. Run Simulation
    t_out, y_out = ct.forced_response(closed_loop, t, ref)

    return t_out, y_out, ref


def simulate_system_with_control(ss_disc, Ts, duration=10.0):
    # 1. Define the Continuous Plant (Double Integrator)
    A_p = [[0, 1], [0, 0]]
    B_p = [[0], [1]]
    C_p = [[1, 0]]
    D_p = [[0]]
    plant = ct.ss(A_p, B_p, C_p, D_p)
    plant_disc = ct.sample_system(plant, Ts, method="zoh")

    # 2. Closed-Loop: Reference -> Output (y)
    # T = (C*P) / (1 + C*P)
    loop_gain = ss_disc * plant_disc
    closed_loop_y = ct.feedback(loop_gain, 1)

    # 3. Closed-Loop: Reference -> Control Signal (u)
    # U = C / (1 + C*P)
    closed_loop_u = ct.feedback(ss_disc, plant_disc)

    # 4. Simulation Time and Reference
    t = np.arange(0, duration, Ts)
    ref = np.ones_like(t)

    # 5. Run Simulations
    _, y_out = ct.forced_response(closed_loop_y, t, ref)
    _, u_out = ct.forced_response(closed_loop_u, t, ref)

    return t, y_out, u_out, ref


# --- Parameters ---
Kp_val = 4
Ti_val = 1e4
alpha_val = 0.05
T_lead_val = 1.0
T_sampling = 0.01

# Compute Controller
system_ss, system_tf = design_pi_lead_discretized(
    Kp_val, Ti_val, alpha_val, T_lead_val, T_sampling
)

print("--- Discrete Transfer Function (Tustin) ---")
print(system_tf)

print("--- Discrete State Space Matrices ---")
print("A =", system_ss.A)
print("B =", system_ss.B)
print("C =", system_ss.C)
print("D =", system_ss.D)

# Run Simulation
t, y, u, r = simulate_system_with_control(system_ss, T_sampling)

# Plotting
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

# Subplot 1: Position
ax1.plot(t, r, color="grey", linestyle="--", label="Reference")
ax1.plot(t, y, color="steelblue", linewidth=2, label="System Output (y)")
ax1.set_title("PI+Lead Control of Double Integrator")
ax1.set_ylabel("Position")
ax1.grid(True, alpha=0.3)
ax1.legend()

# Subplot 2: Control Effort
ax2.plot(t, u, color="steelblue", linewidth=1.5, label="Control Signal (u)")
ax2.set_title("Control Effort")
ax2.set_xlabel("Time (s)")
ax2.set_ylabel("u")
ax2.grid(True, alpha=0.3)
ax2.legend()

plt.tight_layout()
plt.savefig("pi_lead_response.png", dpi=300)
