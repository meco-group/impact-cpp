#ifndef STATE_ESTIMATOR_HPP
#define STATE_ESTIMATOR_HPP

#include "simulator.hpp"
#include "estimator_base.hpp"

class StateEstimator : public EstimatorBase
{
public:
    StateEstimator(
        const SimulationModel &model,
        const std::vector<double> &estimator_gain,
        double dt);

    virtual void update(
        const std::vector<double> &u,
        const std::vector<double> &y);

protected:
    void predict(const std::vector<double> &u) override;
    void correct(const std::vector<double> &y) override;

    double dt_;
    std::vector<double> u_;
    std::vector<double> xnext_;
    std::vector<double> yhat_;
    std::vector<double> innov_;
    std::vector<double> correction_;
    std::vector<double> L_;

    const SimulationModel &model_;
    casadi::Function F_;
    std::vector<const double *> F_arg_numeric_;
    std::vector<double *> F_res_numeric_;
    std::vector<const double *> h_arg_numeric_;
    std::vector<double *> h_res_numeric_;
};

#endif // STATE_ESTIMATOR_HPP
