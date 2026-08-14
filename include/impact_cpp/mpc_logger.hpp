#pragma once
#include <vector>
#include <string>
#include <fstream>
#include <time.h>

#include "cycle_logger.hpp"

class MPCLogger : public CycleLogger
{
public:
    MPCLogger() {}
    ~MPCLogger();
    void enable(bool enable);
    bool enabled() const { return enabled_; }
    void init(const std::string &base_name,
              size_t nx_current,
              size_t ny_current,
              size_t nu_current,
              size_t nx_opt,
              size_t nu_opt,
              double dt);
    /// Record the start-of-cycle timestamp (absolute CLOCK_REALTIME).
    void log_cycle_start() override;
    /// Record the end-of-computation timestamp (absolute CLOCK_REALTIME).
    void log_compute_end() override;

    void append_row(int timestep,
                    bool ctrl_enabled,
                    const std::vector<double> &x_current,
                    const std::vector<double> &y_current,
                    const std::vector<double> &u_current,
                    const std::vector<double> &x_opt,
                    const std::vector<double> &u_opt);

    std::string filename() const;

private:
    bool enabled_ = false;
    std::ofstream file_;
    std::string filename_;
    size_t nx_current_, ny_current_, nu_current_, nx_opt_, nu_opt_;

    // Cycle timing (absolute CLOCK_REALTIME seconds)
    double t_cycle_start_sec_ = 0.0;
    double t_compute_end_sec_ = 0.0;

    std::string current_timestamp() const;
};
