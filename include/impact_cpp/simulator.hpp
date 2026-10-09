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

inline SharedVector sim_dummy_sv;

casadi::Function init_rk4(const casadi::Function &f, const double &dt, const int &nx, const int &nu, const int &nd);

struct SimulationModel
{
    casadi::Function f; // system dynamics
    casadi::Function h; // measurement equation
    size_t nx;
    size_t ny;
    size_t nu;
    size_t nd;
};

class Simulator
{
public:
    Simulator(const SimulationModel &model, SharedVector &measurement_sv, SharedVector &control_sv, double sampling_time_ns = CYCLE_NS_SIM);
    Simulator(const SimulationModel &model, SharedVector &measurement_sv, SharedVector &control_sv, SharedVector &disturbance_sv, double sampling_time_ns = CYCLE_NS_SIM);
    void set_x0(std::vector<double> &x0);
    std::vector<double> x();
    std::vector<double> u();
    void run_sim_thread(bool rt_enable = false,
                        size_t stack_size = 0,
                        size_t prefault_bytes = 0);
    void stop();

    // ---- Simulation step, split for synchronous execution ---------------
    // sim_acquire() publishes y(k) = h(x(k)); sim_dispatch() consumes u(k)
    // and advances the state to x(k+1). A SyncLoop brackets the controllers
    // with them, which reproduces the textbook discrete loop exactly:
    //
    //     y(k) = h(x(k));  u(k) = K(y(k));  x(k+1) = f(x(k), u(k))
    //
    // Unlike run_sim_thread() this introduces no sampling delay of its own,
    // so a synchronous simulation is the clean reference to compare an
    // asynchronous run against.
    void sim_acquire(int k);
    void sim_dispatch(int k);

    void set_loop_attached(bool attached) { loop_attached_ = attached; }
    bool loop_attached() const { return loop_attached_; }

private:
    bool loop_attached_ = false;
    SharedVector &control_sv_;
    SharedVector &measurement_sv_;
    SharedVector &disturbance_sv_;
    std::vector<double> x_;
    std::vector<double> y_;
    std::vector<double> u_;
    std::vector<double> d_;
    std::vector<double> xnext_;
    const SimulationModel &model_;
    casadi::Function F;
    std::vector<const double *> F_arg_numeric_;
    std::vector<double *> F_res_numeric_;
    std::vector<const double *> h_arg_numeric_;
    std::vector<double *> h_res_numeric_;

    void init_discrete_system_dynamics(const SimulationModel &model);
    void read_control();
    void read_disturbance();
    void simulate_dynamics();
    void do_measurement();

    double dt_sec_;
    RealtimeLoop rt_loop_;
};

#endif // SIMULATOR_HPP
