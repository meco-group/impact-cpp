#pragma once
#include <vector>
#include <string>
#include <fstream>
#include <map>
#include <time.h>

#include "logging_mode.hpp"

// Per-cycle timing logger for IOBase-derived IO loops. Mirrors CtrlLogger's
// cycle timing (log_cycle_start / log_compute_end) but breaks the cycle down
// into the individual IO sub-steps, so overruns can be traced to a specific
// stage (e.g. the EtherCAT frame exchange) instead of just the loop total.
class IOLogger
{
public:
    IOLogger() {}
    ~IOLogger();
    void enable(bool enable);
    bool enabled() const { return enabled_; }
    void init(
        const std::string &base_name,
        double dt,
        const std::map<std::string, std::string> &metadata = {},
        LoggingMode mode = LoggingMode::Batch,
        double max_duration_s = 120.0);

    /// Record the start-of-cycle timestamp (absolute CLOCK_REALTIME).
    void log_cycle_start();
    /// Record checkpoints after each IO sub-step. Call only the ones your
    /// loop actually performs; skipped checkpoints are logged as 0.
    void log_read_control_end();
    /// Checkpoint right after the EtherCAT frame send (ec_send_processdata),
    /// to split the TX side of the exchange from the RX/wait side.
    void log_ec_send_end();
    /// Checkpoint for the EtherCAT frame exchange (e.g. send_receive_processdata),
    /// to be called by the IO_prep() override right after that call returns.
    void log_ec_exchange_end();
    void log_io_prep_end();
    void log_write_control_end();
    void log_read_measurement_end();
    void log_write_measurement_end();

    void append_row(int timestep);

    void flush();
    std::string filename() const;
    size_t rows_logged() const { return head_; }

private:
    bool enabled_ = false;
    LoggingMode mode_ = LoggingMode::Batch;
    std::ofstream file_;
    std::string filename_;
    double dt_ = 0.0;
    std::map<std::string, std::string> metadata_;

    static constexpr size_t kNumCheckpoints = 8; // cycle_start + 7 stage-end checkpoints
    static constexpr size_t kRowSize = 1 + kNumCheckpoints; // timestep + checkpoints

    // Batch mode
    size_t head_ = 0;
    bool overrun_ = false;
    std::vector<double> buffer_;

    // Cycle timing (absolute CLOCK_REALTIME seconds)
    double t_cycle_start_sec_ = 0.0;
    double t_read_control_end_sec_ = 0.0;
    double t_ec_send_end_sec_ = 0.0;
    double t_ec_exchange_end_sec_ = 0.0;
    double t_io_prep_end_sec_ = 0.0;
    double t_write_control_end_sec_ = 0.0;
    double t_read_measurement_end_sec_ = 0.0;
    double t_write_measurement_end_sec_ = 0.0;

    std::string current_timestamp() const;
    void write_header(std::ofstream &f) const;
    static double now_sec();
};
