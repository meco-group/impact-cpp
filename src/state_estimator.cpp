#include "state_estimator.hpp"
#include "simulator.hpp"
#include "utils.hpp"

StateEstimator::StateEstimator(const SimulationModel &model, const std::vector<double> estimator_gain, const double dt)
    : model_(model), L_(estimator_gain), dt_(dt)
{
    F_ = init_rk4(model.f, dt, model.nx, model.nu);
    xhat_.assign(model.nx, 0.0);
    u_.assign(model.nu, 0.0);
    xnext_.assign(model.nx, 0.0);

    F_arg_numeric_ = {&xhat_[0], &u_[0]};
    F_res_numeric_ = {&xnext_[0]};

    h_arg_numeric_ = {&xhat_[0]};
    h_res_numeric_ = {&yhat_[0]};
}

void StateEstimator::update(std::vector<double> u, std::vector<double> y)
{
    predict(u);
    correct(y);
}

void StateEstimator::predict(std::vector<double> u)
{
    copy(u.begin(), u.end(), u_.begin());
    F_(F_arg_numeric_, F_res_numeric_);
    copy(xnext_.begin(), xnext_.end(), xhat_.begin());
}

void StateEstimator::correct(std::vector<double> y)
{
    model_.h(h_arg_numeric_, h_res_numeric_);
    for (int i = 0; i < model_.ny; ++i)
    {
        nu_[i] = y[i] - yhat_[i];
    }

    std::vector<double> correction = matrix_vector_product(L_, nu_, model_.nx, model_.ny);

    for (int i = 0; i < model_.nx; ++i)
    {
        xhat_[i] = xhat_[i] + correction[i];
    }
}