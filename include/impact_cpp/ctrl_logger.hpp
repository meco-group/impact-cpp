#pragma once
#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <map>
#include <time.h>

#include "cycle_logger.hpp"
#include "logging_mode.hpp"

class CtrlLogger : public CycleLogger
{
public:
    CtrlLogger() {}
    ~CtrlLogger();
    void enable(bool enable);
    bool enabled() const { return enabled_; }
    // An empty log_directory preserves the default <current working directory>/log.
    void init(
        const std::string &base_name,
        size_t nx, size_t ny, size_t nu,
        double dt,
        const std::map<std::string, std::string> &metadata = {},
        size_t nu_ff = 0,
        // Ahead of mode/max_duration_s: callers that pass a directory
        // generally do not care about the buffering strategy, and this is the
        // position they already use.
        const std::string &log_directory = "",
        LoggingMode mode = LoggingMode::LineByLine,
        double max_duration_s = 120.0);
    /// Record the start-of-cycle timestamp (absolute CLOCK_REALTIME).
    void log_cycle_start() override;
    /// Record the end-of-computation timestamp (absolute CLOCK_REALTIME).
    void log_compute_end() override;

    void append_row(int timestep,
                    bool ctrl_enabled,
                    const std::vector<double> &x_current,
                    const std::vector<double> &y_current,
                    const std::vector<double> &u_current,
                    const std::vector<double> &u_ff_current,
                    const std::vector<double> &x_ref,
                    const std::vector<double> &y_ref);
    void append_row(int timestep,
                    bool ctrl_enabled,
                    const std::vector<double> &x_current,
                    const std::vector<double> &y_current,
                    const std::vector<double> &u_current,
                    const std::vector<double> &x_ref,
                    const std::vector<double> &y_ref);

    void flush();
    std::string filename() const;
    size_t rows_logged() const { return head_; }

private:
    bool enabled_ = false;
    LoggingMode mode_ = LoggingMode::LineByLine;
    std::ofstream file_;
    std::string filename_;
    size_t nx_current_, ny_current_, nu_current_, nuff_current_;
    double dt_ = 0.0;
    std::map<std::string, std::string> metadata_;

    // Batch mode
    size_t row_size_ = 0;
    size_t head_ = 0;
    bool overrun_ = false;
    std::vector<double> buffer_;

    // Cycle timing, in seconds on CLOCK_MONOTONIC -- see ctrl_logger.cpp
    double t_cycle_start_sec_ = 0.0;
    double t_compute_end_sec_ = 0.0;

    /// CLOCK_REALTIME at construction, written to the header so the
    /// monotonic stamps can be put back on a calendar when that is wanted.
    double t0_realtime_sec_ = 0.0;

    std::string current_timestamp() const;
    void write_header(std::ofstream &f) const;
};
