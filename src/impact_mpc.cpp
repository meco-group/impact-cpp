#include "impact_mpc.hpp"

#include <iostream>
#include <vector>
#include <string>

#include "statefeedback_controller.hpp"
#include "estimator_base.hpp"
#include "impact_loader.hpp"
#include "realtime_loop.hpp"
#include "utils.hpp"
#include "logging_utils.hpp"

using namespace std;

ImpactMPC::ImpactMPC(
    const char *impact_lib_name,
    SharedVector &measurement_sv,
    SharedVector &control_sv,
    EstimatorBase &state_estimator,
    size_t nx,
    size_t nu,
    double sampling_time_ns,
    bool enable_logging,
    const std::string &log_prefix)
    : StateFeedbackController(measurement_sv, control_sv, state_estimator, nx, nu, sampling_time_ns)
{
    load_impact_libraries(impact_lib_name);

    mpc_struct_ = impact_.initialize(c_print, nullptr);

    allocate_opt_vars();

    logger_.enable(enable_logging);
    std::string final_prefix = log_prefix.empty() ? std::string(impact_lib_name) : log_prefix;
    logger_.init(final_prefix, nx_, ny_, nu_, nx_opt_, nu_opt_, this->dt());
    ctrl_logger_ = &logger_;
}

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
    int nx_row, nu_row, nx_col, nu_col;

    impact_.get_size(mpc_struct_, "x_opt", IMPACT_ALL, IMPACT_EVERYWHERE, IMPACT_FULL, &nx_row, &nx_col);
    impact_.get_size(mpc_struct_, "u_opt", IMPACT_ALL, IMPACT_EVERYWHERE, IMPACT_FULL, &nu_row, &nu_col);

    assert(nu_row == nu_ && "MPC u_current size does not match control size!");
    assert(nx_row == nx_ && "MPC x_current size does not match state size!");

    nx_ = nx_row;
    nx_opt_ = nx_ * nx_col;
    nu_opt_ = nu_ * nu_col;

    x_.assign(nx_row, 0.0);
    // u_.assign(nu_, 0.0);  // already assigned in initializer list
    x_opt_.assign(nx_opt_, 0.0);
    u_opt_.assign(nu_opt_, 0.0);
}

bool ImpactMPC::compute_control()
{
    impact_.set(mpc_struct_, "x_current", IMPACT_ALL, IMPACT_EVERYWHERE, x_.data(), IMPACT_FULL);

    int flag = impact_.solve(mpc_struct_);
    if (flag)
    {
        std::cout << "Solve error " << flag << std::endl;
        return false;
    }

    impact_.get(mpc_struct_, "u_opt", IMPACT_ALL, IMPACT_EVERYWHERE, u_opt_.data(), IMPACT_FULL);
    impact_.get(mpc_struct_, "x_opt", IMPACT_ALL, IMPACT_EVERYWHERE, x_opt_.data(), IMPACT_FULL);

    std::copy(u_opt_.begin(), u_opt_.begin() + nu_, u_.begin());

    impact_.hotstart(mpc_struct_);
    return true;
}

void ImpactMPC::apply_zero_control()
{
    std::fill(u_.begin(), u_.end(), 0.0);
    std::fill(u_cmd_.begin(), u_cmd_.end(), 0.0);

    std::fill(u_opt_.begin(), u_opt_.end(), 0.0);
    std::fill(x_opt_.begin(), x_opt_.end(), 0.0);

    this->apply_control();
}

void ImpactMPC::set_param(const std::string &name, double value, int stage)
{
    set_param(name, std::vector<double>{value}, stage);
}

void ImpactMPC::set_param(const std::string &name, const std::vector<double> &values, int stage)
{
    int n_row, n_col;
    int size_flag = impact_.get_size(mpc_struct_, "p", name.c_str(), stage, IMPACT_FULL, &n_row, &n_col);
    if (size_flag < 0)
    {
        std::cerr << "ERROR: set_param: unknown parameter \"" << name << "\"" << std::endl;
        return;
    }

    size_t expected_size = static_cast<size_t>(n_row) * static_cast<size_t>(n_col);
    if (expected_size != values.size())
    {
        std::cerr << "ERROR: set_param(\"" << name << "\") expects " << expected_size
                  << " value(s) but got " << values.size() << std::endl;
        return;
    }

    int flag = impact_.set(mpc_struct_, "p", name.c_str(), stage, values.data(), IMPACT_FULL);
    if (flag < 0)
    {
        std::cerr << "ERROR: set_param: failed to set \"" << name << "\" (impact_set returned " << flag << ")" << std::endl;
    }
}

void ImpactMPC::log(int i)
{
    if (logger_.enabled())
    {
        logger_.append_row(i, ctrl_enabled_, x_, y_, u_, x_opt_, u_opt_);
    }
}