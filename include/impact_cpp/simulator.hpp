#ifndef SIMULATOR_HPP
#define SIMULATOR_HPP

#include <vector>
#include <casadi/casadi.hpp>

#include "realtime_loop.hpp"
#include "shared_vector.hpp"

#define CYCLE_NS_SIM 10000000
#ifndef NSEC_PER_SEC
#define NSEC_PER_SEC 1000000000
#endif

casadi::Function init_rk4(const casadi::Function &f, const double &dt, const int &nx, const int &nu);

struct SimulationModel
{
    casadi::Function f; // system dynamics
    casadi::Function h; // measurement equation
    int nx;
    int ny;
    int nu;
};

class Simulator
{
public:
    Simulator(const SimulationModel &model, SharedVector &state_sv, SharedVector &control_sv);
    void set_x0(std::vector<double> &x0);
    std::vector<double> x();
    std::vector<double> u();
    void run_sim_thread(bool rt_enable = false);
    void stop();

private:
    SharedVector &control_sv_;
    SharedVector &state_sv_;
    std::vector<double> u_;
    std::vector<double> x_;
    std::vector<double> xnext_;
    casadi::Function F;
    std::vector<const double *> F_arg_numeric_;
    std::vector<double *> F_res_numeric_;

    void init_discrete_system_dynamics(const SimulationModel &model);
    void read_control();
    void simulate_dynamics();

    RealtimeLoop rt_loop_;
};

#endif // SIMULATOR_HPP
