#include <iostream>
#include <atomic>
#include <signal.h>
#include <casadi/casadi.hpp>

#include "simulator.hpp"
#include "impact_mpc.hpp"
#include "open_loop_controller.hpp"
#include "shared_vector.hpp"
#include "utils.hpp"

using namespace std;

#define NS_PER_SEC 1e9
#define ENABLE_LOGGING true

SimulationModel simulation_model()
{
    using namespace casadi;
    size_t nx = 2;
    size_t ny = 1;
    size_t nu = 1;
    size_t nd = 0;
    MX x = MX::sym("x", nx);
    MX u = MX::sym("u", nu);
    MX d = MX::sym("d", nd);

    MX rhs = vertcat(x(1), u); // introduce some plant-model mismatch

    Function f = Function("f", {x, u, d}, {rhs});
    Function h = Function("h", {x}, {x(0)});

    return {f, h, nx, ny, nu, nd};
}

std::vector<double> make_u_sequence(double dt, double T, double amplitude, int repeats)
{
    int N = static_cast<int>(T / dt);
    std::vector<double> sequence;
    for (int r = 0; r < repeats; ++r)
    {
        for (int i = 0; i < N; ++i)
        {
            if (i < N / 2)
                sequence.push_back(amplitude);
            else
                sequence.push_back(-amplitude);
        }
    }
    return sequence;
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

    SharedVector measurement{0.};
    SharedVector control_input{0.};

    SimulationModel model = simulation_model();

    Simulator simulator(model, measurement, control_input);
    vector<double> x0 = {1.0, 0.0};
    simulator.set_x0(x0);

    // ImpactMPC controller("double_integrator", state, control_input, 0.1 * NS_PER_SEC, ENABLE_LOGGING);
    // std::vector<double> K{1, 1};
    // LTIStateFeedback controller(K, state, control_input, 0.1 * NS_PER_SEC, ENABLE_LOGGING);

    double dt = 0.1;

    std::vector<double> estimator_gain{0.3, 0.1};
    StateEstimator state_estimator(model, estimator_gain, dt);

    std::vector<double> u_sequence = make_u_sequence(dt, 2.0, 1.0, 5); // 5 repeats of 2s square wave
    OpenLoopController controller(
        u_sequence,
        measurement,
        control_input,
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
