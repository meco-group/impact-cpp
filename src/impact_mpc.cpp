#include "impact_mpc.hpp"

#include <iostream>
#include <vector>
#include <string>

#include "impact_loader.hpp"
#include "realtime_loop.hpp"
#include "utils.hpp"
#include "logging_utils.hpp"

using namespace std;

ImpactMPC::ImpactMPC(
    const char *impact_lib_name,
    SharedVector &state_sv,
    SharedVector &control_sv,
    double sampling_time_ns,
    bool enable_logging)
    : state_sv_(state_sv),
      control_sv_(control_sv),
      rt_loop_(sampling_time_ns),
      enable_logging_(enable_logging)
{
    load_impact_libraries(impact_lib_name);

    mpc_struct_ = impact_.initialize(c_print, nullptr);
    if (!mpc_struct_)
    {
        printf("Failed to initialize controller\n");
    }

    allocate_opt_vars();

    logger_.enable(enable_logging);
    logger_.init("impact_mpc_log", nx_row_, nu_row_, nx_opt_, nu_opt_, this->dt());
}

ImpactMPC::~ImpactMPC()
{
    impact_.destroy(mpc_struct_);
}

const std::vector<double> ImpactMPC::x() const { return x_; }
const std::vector<double> ImpactMPC::u() const { return u_; }
const double ImpactMPC::dt() const { return rt_loop_.cycle_sec(); };

void ImpactMPC::load_impact_libraries(const char *impact_lib_name)
{
    std::string lib_path = std::string("lib") + impact_lib_name + ".so";
    if (!impact_.load(lib_path.c_str()))
    {
        std::cerr << "ERROR: Could not load IMPACT library!" << std::endl;
        std::exit(1);
    }

    lib_path = std::string("lib") + impact_lib_name + "_codegen.so";
    if (!impactcg_.load(lib_path.c_str()))
    {
        std::cerr << "ERROR: Could not load IMPACT CODEGEN library!" << std::endl;
        std::exit(1);
    }
}

void ImpactMPC::allocate_opt_vars()
{
    impact_.get_size(mpc_struct_, "x_opt", IMPACT_ALL, IMPACT_EVERYWHERE, IMPACT_FULL, &nx_row_, &nx_col_);
    impact_.get_size(mpc_struct_, "u_opt", IMPACT_ALL, IMPACT_EVERYWHERE, IMPACT_FULL, &nu_row_, &nu_col_);

    nx_opt_ = nx_row_ * nx_col_;
    nu_opt_ = nu_row_ * nu_col_;

    x_.assign(nx_row_, 0.0);
    u_.assign(nu_row_, 0.0);
    x_opt_.assign(nx_opt_, 0.0);
    u_opt_.assign(nu_opt_, 0.0);
}

void ImpactMPC::run_ctrl_thread(bool rt_enable)
{
    cout << "CTRL - Start control thread." << endl;
    impact_.coldstart(mpc_struct_);

    bool rt_loop_running = rt_loop_.start(
        [this](int i, double dt)
        {
            read_state();
            solve_ocp();
            apply_control();
            // print_trajectories(x_opt_, u_opt_, nx_row_, nx_col_, nu_row_, nu_col_);
            impact_.hotstart(mpc_struct_); // Prepare for hotstart next time
            logger_.append_row(i, x_, u_, x_opt_, u_opt_);
        },
        80, rt_enable);
    if (!rt_loop_running)
    {
        cerr << "CTRL - Failed to start realtime loop! Do you need root privileges?" << endl;
    }
}

void ImpactMPC::read_state()
{
    state_sv_.read_into(x_);
}

void ImpactMPC::solve_ocp()
{
    // Update current state and solve
    impact_.set(mpc_struct_, "x_current", IMPACT_ALL, IMPACT_EVERYWHERE, x_.data(), IMPACT_FULL);

    int flag = impact_.solve(mpc_struct_);
    if (flag)
    {
        cout << "Solve indicates a problem: return code " << flag << endl;
        cout << "Current state x: [" << x_[0] << ", " << x_[1] << "]" << endl;
    }
    // Store solution
    impact_.get(mpc_struct_, "u_opt", IMPACT_ALL, IMPACT_EVERYWHERE, u_opt_.data(), IMPACT_FULL);
    impact_.get(mpc_struct_, "x_opt", IMPACT_ALL, IMPACT_EVERYWHERE, x_opt_.data(), IMPACT_FULL);
}

void ImpactMPC::apply_control()
{
    std::copy(u_opt_.begin(), u_opt_.begin() + nu_row_, u_.begin());
    control_sv_.write(u_);
}

void ImpactMPC::stop()
{
    cout << "CTRL - User called stop: shutting down." << endl;
    rt_loop_.stop();
}