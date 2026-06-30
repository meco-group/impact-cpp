#include <iostream>
#include <signal.h>
#include <unistd.h>
#include <casadi/casadi.hpp>

#include <impact_cpp/utils.hpp>
#include <impact_cpp/shared_vector.hpp>
#include <impact_cpp/simulator.hpp>
#include <impact_cpp/output_feedback_controller.hpp>

using namespace std;

#define NS_PER_SEC 1e9
#define US_PER_SEC 1e6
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

    MX rhs = vertcat(x(1), u(0));

    Function f = Function("f", {x, u, d}, {rhs});
    Function h = Function("h", {x}, {x(0)});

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

    double dt_ctrl = 0.01;
    double dt_sim = 0.001;

    SharedVector measurement{0};
    SharedVector control_input{0};
    SharedVector yref{1.0};

    SimulationModel model = simulation_model();

    Simulator simulator(model, measurement, control_input, dt_sim * NS_PER_SEC);
    vector<double> x0{0.0, 0.0};
    simulator.set_x0(x0);

    StateSpaceMatrices controller_ss = {
        .Ad = (Eigen::MatrixXd(2, 2) << 1.81818182, -0.81818182, 1.0, 0.0).finished(),
        .Bd = (Eigen::MatrixXd(2, 1) << 1.0, 0.0).finished(),
        .Cd = (Eigen::MatrixXd(1, 2) << -12.56191666, 12.56191739).finished(),
        .Dd = (Eigen::MatrixXd(1, 1) << 73.09094564).finished()};

    OutputFeedbackController controller(controller_ss, measurement, control_input, yref, 1, dt_ctrl * NS_PER_SEC, ENABLE_LOGGING);

    simulator.run_sim_thread(rt_enable);
    controller.run_ctrl_thread(rt_enable);

    usleep(5 * US_PER_SEC);
    yref.write({0.0});
    usleep(5 * US_PER_SEC);

    controller.stop();
    simulator.stop();

    return 0;
}