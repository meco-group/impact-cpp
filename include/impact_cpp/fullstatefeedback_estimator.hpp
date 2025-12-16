#ifndef FULLSTATEFEEDBACK_ESTIMATOR_HPP
#define FULLSTATEFEEDBACK_ESTIMATOR_HPP

#include <iostream>
#include <vector>

#include "estimator_base.hpp"

/**
 * @brief Estimator bypass for full-state measurement.
 *
 * x̂ = y
 */
class FullStateFeedbackEstimator : public EstimatorBase
{
public:
    FullStateFeedbackEstimator(size_t nx)
    {
        xhat_.assign(nx, 0.0);
    }

    void update(
        const std::vector<double> &,
        const std::vector<double> &y) override
    {
        xhat_ = y;
        std::cout << "peupdate y, xhat_ = " << y[0] << ", " << xhat_[0] << std::endl;
    }

protected:
    void predict(const std::vector<double> &) override {}
    void correct(const std::vector<double> &) override {}
};

#endif // FULLSTATEFEEDBACK_ESTIMATOR_HPP
