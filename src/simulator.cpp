#include <iostream>
#include <csignal>
#include <casadi/casadi.hpp>

#include "simulator.hpp"
#include "realtime_loop.hpp"
#include "shared_vector.hpp"

using namespace casadi;
using namespace std;

Function init_rk4(const Function &f, const double &dt, const int &nx, const int &nu, const int &nd)
{

    MX x = MX::sym("x", nx);
    MX u = MX::sym("u", nu);
    MX d = MX::sym("d", nd);

    MX k1 = dt * f(std::vector<MX>{x, u, d})[0];
    MX k2 = dt * f(std::vector<MX>{x + k1 / 2, u, d})[0];
    MX k3 = dt * f(std::vector<MX>{x + k2 / 2, u, d})[0];
    MX k4 = dt * f(std::vector<MX>{x + k3, u, d})[0];

    MX xnext = x + (k1 + 2 * k2 + 2 * k3 + k4) / 6.;

    Function rk4("rk4", {x, u, d}, {xnext});
    return rk4;
};

Simulator::Simulator(const SimulationModel &model, SharedVector &measurement_sv, SharedVector &control_sv, double sampling_time_ns)
    : rt_loop_(sampling_time_ns, "Simulation loop"), measurement_sv_(measurement_sv), control_sv_(control_sv), disturbance_sv_(sim_dummy_sv), model_(model)
{
    dt_sec_ = sampling_time_ns / NSEC_PER_SEC;
    init_discrete_system_dynamics(model);
    x_.assign(model.nx, 0.0);
    y_.assign(model.ny, 0.0);
    u_.assign(model.nu, 0.0);
    d_.assign(model.nd, 0.0);
    xnext_.assign(model.nx, 0.0);

    F_arg_numeric_ = {x_.data(), u_.data(), d_.data()};
    F_res_numeric_ = {xnext_.data()};

    h_arg_numeric_ = {x_.data()};
    h_res_numeric_ = {y_.data()};
}

Simulator::Simulator(const SimulationModel &model, SharedVector &measurement_sv, SharedVector &control_sv, SharedVector &disturbance_sv, double sampling_time_ns)
    : rt_loop_(sampling_time_ns, "Simulation loop"), measurement_sv_(measurement_sv), control_sv_(control_sv), disturbance_sv_(disturbance_sv), model_(model)
{
    dt_sec_ = sampling_time_ns / NSEC_PER_SEC;
    init_discrete_system_dynamics(model);
    x_.assign(model.nx, 0.0);
    y_.assign(model.ny, 0.0);
    u_.assign(model.nu, 0.0);
    d_.assign(model.nd, 0.0);
    xnext_.assign(model.nx, 0.0);

    F_arg_numeric_ = {x_.data(), u_.data(), d_.data()};
    F_res_numeric_ = {xnext_.data()};

    h_arg_numeric_ = {x_.data()};
    h_res_numeric_ = {y_.data()};
}

void Simulator::set_x0(std::vector<double> &x0)
{
    if (x0.size() != x_.size())
    {
        throw std::invalid_argument("Vector size mismatch in set_x0");
    }
    copy(x0.begin(), x0.end(), x_.begin());
}

std::vector<double> Simulator::x() { return x_; }

std::vector<double> Simulator::u() { return u_; }

void Simulator::init_discrete_system_dynamics(const SimulationModel &model)
{
    F = init_rk4(model.f, dt_sec_, model.nx, model.nu, model.nd);
};

void Simulator::sim_acquire(int)
{
    do_measurement();
    measurement_sv_.write(y_);
}

void Simulator::sim_dispatch(int)
{
    read_control();
    read_disturbance();
    simulate_dynamics();
}

void Simulator::run_sim_thread(bool rt_enable, size_t stack_size, size_t prefault_bytes)
{
    cout << "SIM - Start simulation thread." << endl;
    if (loop_attached_)
    {
        cerr << "SIM - This simulator is driven by a SyncLoop; it must not also run its own "
                "thread. Ignoring run_sim_thread()."
             << endl;
        return;
    }

    bool rt_loop_running = rt_loop_.start(
        [this](int i, double dt)
        {
            read_control();
            read_disturbance();
            simulate_dynamics();
            do_measurement();
            measurement_sv_.write(y_);
        },
        80, rt_enable, RealtimeLoop::pick_rt_cpu(),
        stack_size, prefault_bytes);

    if (!rt_loop_running)
    {
        cerr << "SIM - Failed to start realtime loop! Do you need root privileges?" << endl;
    }
}

void Simulator::read_control()
{
    control_sv_.read_into(u_);
}

void Simulator::read_disturbance()
{
    disturbance_sv_.read_into(d_);
}

void Simulator::simulate_dynamics()
{
    F(F_arg_numeric_, F_res_numeric_);
    copy(xnext_.begin(), xnext_.end(), x_.begin());
};

void Simulator::do_measurement()
{
    model_.h(h_arg_numeric_, h_res_numeric_);
}

void Simulator::stop()
{
    cout << "SIM - User called stop: shutting down." << endl;
    rt_loop_.stop();
}