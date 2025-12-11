#ifndef IMPACT_MPC_HPP
#define IMPACT_MPC_HPP

#include <vector>
#include "controller.hpp"
#include "realtime_loop.hpp"
#include "shared_vector.hpp"
#include "mpc_logger.hpp"
#include "impact_loader.hpp"

class ImpactMPC : public Controller
{
public:
    ImpactMPC(
        const char *impact_lib_name,
        SharedVector &state_sv,
        SharedVector &control_sv,
        double sampling_time_ns,
        bool enable_logging = false);

    ~ImpactMPC() {};

private:
    std::vector<double> x_opt_;
    std::vector<double> u_opt_;
    int nx_row_, nx_col_, nu_row_, nu_col_, nx_opt_, nu_opt_;

    impact_struct *mpc_struct_;
    bool enable_logging_;
    MPCLogger logger_;

    ImpactLib impact_;
    ImpactCodegenLib impactcg_;

    // Overrides
    void read_state() override;
    void compute_control() override; // replaces solve_ocp()
    void apply_control() override;
    void log(int i) override;

    void load_impact_libraries(const char *impact_lib_name);
    void allocate_opt_vars();
};

#endif // IMPACT_MPC_HPP