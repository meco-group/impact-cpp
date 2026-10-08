#ifndef IMPACT_MPC_HPP
#define IMPACT_MPC_HPP

#include <vector>
#include <string>
#include "statefeedback_controller.hpp"
#include "estimator_base.hpp"
#include "realtime_loop.hpp"
#include "shared_vector.hpp"
#include "mpc_logger.hpp"
#include "impact_loader.hpp"

class ImpactMPC : public StateFeedbackController
{
public:
    ImpactMPC(
        const char *impact_lib_name,
        SharedVector &measurement_sv,
        SharedVector &control_sv,
        EstimatorBase &state_estimator,
        size_t nx,
        size_t nu,
        double sampling_time_ns,
        bool enable_logging = false,
        const std::string &log_prefix = "");

    ~ImpactMPC() = default;

    void set_param(const std::string &name, double value, int stage = IMPACT_EVERYWHERE);
    void set_param(const std::string &name, const std::vector<double> &values, int stage = IMPACT_EVERYWHERE);

private:
    std::vector<double> x_opt_;
    std::vector<double> u_opt_;
    size_t nx_opt_, nu_opt_;

    impact_struct *mpc_struct_;
    MPCLogger logger_;

    ImpactLib impact_;
    ImpactCodegenLib impactcg_;

    // Overrides
    bool compute_control() override;
    void apply_zero_control() override;
    void log(int i) override;

    void load_impact_libraries(const char *impact_lib_name);
    void allocate_opt_vars();
};

#endif // IMPACT_MPC_HPP