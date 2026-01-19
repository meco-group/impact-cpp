#ifndef ESTIMATOR_BASE_HPP
#define ESTIMATOR_BASE_HPP

#include <vector>

class EstimatorBase
{
public:
    EstimatorBase() = default;
    EstimatorBase(size_t nx) : xhat_(nx, 0.0) {}
    virtual ~EstimatorBase() = default;
    virtual void update(const std::vector<double> &u,
                        const std::vector<double> &y) = 0;

    void set_estimate(const std::vector<double> xhat) {xhat_ = std::move(xhat);};

    const std::vector<double> &xhat() const { return xhat_; };

protected:
    virtual void predict(const std::vector<double> &u) = 0;
    virtual void correct(const std::vector<double> &y) = 0;

    std::vector<double> xhat_;
};

#endif // ESTIMATOR_BASE_HPP