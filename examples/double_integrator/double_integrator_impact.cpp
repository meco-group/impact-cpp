#include <iostream>
#include <atomic>
#include <signal.h>
#include <casadi/casadi.hpp>

#include "simulator.hpp"
#include "impact_mpc.hpp"
#include "fullstatefeedback_estimator.hpp"
#include "shared_vector.hpp"
#include "utils.hpp"

using namespace std;

#define NS_PER_SEC 1e9
#define ENABLE_LOGGING true

#define KILOBYTE (1024UL)
#define STACK_KB 64
#define PREFAULT_KB 16

SimulationModel simulation_model()
{
    using namespace casadi;
    size_t nx = 2;
    size_t ny = 2;
    size_t nu = 1;
    size_t nd = 0;
    MX x = MX::sym("x", nx);
    MX u = MX::sym("u", nu);
    MX d = MX::sym("d", nd);

    MX rhs = vertcat(x(1), u); // introduce some plant-model mismatch

    Function f = Function("f", {x, u, d}, {rhs});
    Function h = Function("h", {x}, {x});

    return {f, h, nx, ny, nu, nd};
}

int main(int argc, char **argv)
{
    bool rt_enable = parse_rt_enable(argc, argv);

    signal(SIGINT, handle_sigint);

    SharedVector measurement{0., 0.};
    SharedVector control_input{0.};

    SimulationModel model = simulation_model();

    Simulator simulator(model, measurement, control_input);
    vector<double> x0 = {1.0, 0.0};
    simulator.set_x0(x0);

    double dt = 0.1;

    FullStateFeedbackEstimator state_estimator(model.nx);

    ImpactMPC controller(
        "double_integrator",
        measurement,
        control_input,
        state_estimator,
        model.nx,
        model.nu,
        dt * NS_PER_SEC,
        ENABLE_LOGGING);

    // Set a scalar OCP parameter (defined via mpc.parameter("vmax", 1) in the
    // generating Python script). Must be called after the controller (and thus
    // the impact library) has been constructed/loaded.
    controller.set_param("umax", 0.5);
    // Vector parameters work the same way, e.g.:
    // controller.set_param("some_vector_param", std::vector<double>{1.0, 2.0, 3.0});

    simulator.run_sim_thread(rt_enable, STACK_KB * KILOBYTE, PREFAULT_KB * KILOBYTE);
    usleep(100000);
    controller.run_ctrl_thread(rt_enable, STACK_KB * KILOBYTE, PREFAULT_KB * KILOBYTE);

    // while (!g_stop)  // run until Ctrl-C
    // {
    //     usleep(100000);
    //     // cout << "gstop: " << g_stop << endl;
    // }

    usleep(10000000); // run for 10 seconds

    simulator.stop();
    controller.stop();

    cout << "sim and ctrl stopped. Program finished." << endl;

    return 0;
}