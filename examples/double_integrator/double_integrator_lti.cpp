#include <iostream>
#include <atomic>
#include <signal.h>
#include <casadi/casadi.hpp>

#include "simulator.hpp"
#include "impact_mpc.hpp"
#include "lti_statefeedback.hpp"
#include "fullstatefeedback_estimator.hpp"
#include "shared_vector.hpp"
#include "utils.hpp"

using namespace std;

#define NS_PER_SEC 1e9
#define ENABLE_LOGGING true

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

int main()
{

    bool rt_enable =
#ifdef ENABLE_RT
        true;
#else
        false;
#endif

    signal(SIGINT, handle_sigint);

    SharedVector measurement{0., 0.};
    SharedVector control_input{0.};
    SharedVector state_ref{0., 0.};

    SimulationModel model = simulation_model();

    Simulator simulator(model, measurement, control_input);
    vector<double> x0 = {1.0, 0.0};
    simulator.set_x0(x0);

    // ImpactMPC controller("double_integrator", state, control_input, 0.1 * NS_PER_SEC, ENABLE_LOGGING);

    FullStateFeedbackEstimator state_estimator(model.nx);

    double dt = 0.1;
    std::vector<double> K{0.991269, 1.99328};
    LTIStateFeedback controller(
        K, // K matrix
        measurement,
        control_input,
        state_ref,
        state_estimator,
        model.nx,
        model.nu,
        dt * NS_PER_SEC,
        ENABLE_LOGGING);

    simulator.run_sim_thread(rt_enable);
    controller.run_ctrl_thread(rt_enable);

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
