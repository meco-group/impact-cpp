#include "state_estimator.hpp"
#include "simulator.hpp"
#include "utils.hpp"

StateEstimator::StateEstimator(
    const SimulationModel &model,
    const std::vector<double> &estimator_gain,
    const double dt)
    : EstimatorBase(),
      model_(model),
      L_(estimator_gain),
      dt_(dt),
      u_(model.nu, 0.0),
      xnext_(model.nx, 0.0),
      yhat_(model.ny, 0.0),
      innov_(model.ny, 0.0),
      correction_(model.nx, 0.0)
{
    xhat_.assign(model.nx, 0.0);
    F_ = init_rk4(model.f, dt, model.nx, model.nu, 0);

    F_arg_numeric_ = {&xhat_[0], &u_[0], 0};
    F_res_numeric_ = {&xnext_[0]};

    h_arg_numeric_ = {&xhat_[0]};
    h_res_numeric_ = {&yhat_[0]};
}

void StateEstimator::update(const std::vector<double> &u, const std::vector<double> &y)
{
    predict(u);
    correct(y);
}

void StateEstimator::predict(const std::vector<double> &u)
{
    copy(u.begin(), u.end(), u_.begin());
    F_(F_arg_numeric_, F_res_numeric_);
    copy(xnext_.begin(), xnext_.end(), xhat_.begin());
}

void StateEstimator::correct(const std::vector<double> &y)
{
    model_.h(h_arg_numeric_, h_res_numeric_);
    for (int i = 0; i < model_.ny; ++i)
    {
        innov_[i] = y[i] - yhat_[i];
    }

    matrix_vector_product(L_, innov_, model_.nx, model_.ny, correction_);

    for (int i = 0; i < model_.nx; ++i)
    {
        xhat_[i] = xhat_[i] + correction_[i];
    }
}