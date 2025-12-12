#ifndef STATE_ESTIMATOR_HPP
#define STATE_ESTIMATOR_HPP

#include <vector>

#include "simulator.hpp"

class StateEstimator
{
public:
    StateEstimator(const SimulationModel &model, const std::vector<double> estimator_gain, const double dt);
    void update(std::vector<double> u, std::vector<double> y);
    void predict(std::vector<double> u);
    void correct(std::vector<double> y);
    std::vector<double> xhat() const { return xhat_; };

private:
    double dt_;
    std::vector<double> u_;
    std::vector<double> xhat_;
    std::vector<double> xnext_;
    std::vector<double> yhat_;
    std::vector<double> nu_;
    std::vector<double> L_;
    SimulationModel model_;
    casadi::Function F_;
    std::vector<const double *> F_arg_numeric_;
    std::vector<double *> F_res_numeric_;
    std::vector<const double *> h_arg_numeric_;
    std::vector<double *> h_res_numeric_;
};

#endif // STATE_ESTIMATOR_HPP