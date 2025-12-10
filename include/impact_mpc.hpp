#ifndef IMPACT_MPC_HPP
#define IMPACT_MPC_HPP

#include <vector>
#include "realtime_loop.hpp"
#include "shared_vector.hpp"
#include "mpc_logger.hpp"
#include "impact_loader.hpp"

class ImpactMPC
{
public:
    ImpactMPC(
        const char *impact_lib_name,
        SharedVector &state_sv,
        SharedVector &control_sv,
        double sampling_time_ns,
        bool enable_logging = false);
    ~ImpactMPC();
    const std::vector<double> x() const;
    const std::vector<double> u() const;
    const double dt() const;

    void run_ctrl_thread(bool rt_enable = false);
    void stop();

private:
    SharedVector &state_sv_;
    SharedVector &control_sv_;

    std::vector<double> x_;
    std::vector<double> u_;
    std::vector<double> x_opt_;
    std::vector<double> u_opt_;
    int nx_row_, nx_col_, nu_row_, nu_col_, nx_opt_, nu_opt_;

    RealtimeLoop rt_loop_;
    impact_struct *mpc_struct_;
    bool enable_logging_;
    MPCLogger logger_;

    ImpactLib impact_;
    ImpactCodegenLib impactcg_;

    void load_impact_libraries(const char *impact_lib_name);
    void allocate_opt_vars();
    void read_state();
    void solve_ocp();
    void apply_control();
};

#endif // IMPACT_MPC_HPP