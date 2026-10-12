#pragma once
#include <vector>
#include <string>
#include <fstream>
#include <map>
#include <time.h>

#include "logging_mode.hpp"

/**
 * @brief Per-cycle logger for IOBase-derived IO loops: what the IO saw, and
 *        optionally where its cycle time went.
 *
 * The IO counterpart of CtrlLogger. A controller logs the signals it works
 * with from its own thread; this does the same for the IO, from the IO thread,
 * and so is the only record of the control that actually reached the hardware
 * and the measurement that actually came back. Anything sampling the
 * SharedVectors between the two from a third thread takes its snapshot at an
 * instant of its own, and can catch one device's control from one cycle and
 * another device's from the cycle before -- a combination the hardware never
 * saw. This logger cannot, because one thread copies everything inside one
 * cycle.
 *
 * Two things are optional, separately:
 *
 *  - **Logging at all.** Nothing is allocated and no clock is read until
 *    enable() and init() are called. The IO cycle is the fastest loop in the
 *    system, so a run that does not need the record pays only the null check
 *    IOBase already makes.
 *  - **The detailed timing.** With `include_timing` the row also carries the
 *    end of each IO sub-step, so an overrun can be traced to a stage (the
 *    EtherCAT frame exchange, say) rather than just the loop total. That costs
 *    five more clock reads per cycle. Without it a row still carries
 *    `t_cycle_start`, which is what lines the record up against the controller
 *    logs and anything else stamped on the same clock.
 *
 * Columns: `timestep, t_cycle_start, u_0.., y_0.., [t_read_control_end,
 * t_io_prep_end, t_write_control_end, t_read_measurement_end,
 * t_write_measurement_end]`. All times are absolute CLOCK_REALTIME seconds,
 * the same clock CtrlLogger stamps with. What the u and y channels *mean* is
 * the caller's to describe -- pass it in `metadata`, which is written into the
 * `# key=value` header line.
 *
 * `nu = ny = 0` gives the timing-only logger this class used to be.
 */
class IOLogger
{
public:
    IOLogger() {}
    ~IOLogger();
    void enable(bool enable);
    bool enabled() const { return enabled_; }

    /**
     * @param base_name       file name stem; a timestamp and .csv are appended
     * @param dt              cycle time, for the header and the batch capacity
     * @param metadata        extra `key=value` pairs for the header line
     * @param mode            Batch keeps rows in memory until flush(); a
     *                        LineByLine write inside an IO cycle is file IO on
     *                        the fastest loop in the system
     * @param max_duration_s  how long the Batch buffer must cover
     * @param nu              control channels per row (0: log no controls)
     * @param ny              measurement channels per row (0: log none)
     * @param log_directory   empty keeps the default <cwd>/log/io_log
     * @param include_timing  also record the per-stage cycle checkpoints
     *
     * nu, ny, log_directory and include_timing come after max_duration_s
     * rather than with the other shape parameters so that callers written
     * against the timing-only logger keep working unchanged.
     */
    void init(
        const std::string &base_name,
        double dt,
        const std::map<std::string, std::string> &metadata = {},
        LoggingMode mode = LoggingMode::Batch,
        double max_duration_s = 120.0,
        size_t nu = 0,
        size_t ny = 0,
        const std::string &log_directory = "",
        bool include_timing = true);

    /// Start of the cycle. Always recorded when logging is on: a row without a
    /// time is of no use to anyone.
    void log_cycle_start();

    /// @name Per-stage checkpoints -- no-ops unless `include_timing`.
    /// @{
    void log_read_control_end();
    void log_io_prep_end();
    void log_write_control_end();
    void log_read_measurement_end();
    void log_write_measurement_end();
    /// @}

    /**
     * @brief Close the row for this cycle.
     *
     * `u` and `y` are the IO's own buffers. Only the first nu / ny entries are
     * taken; a shorter vector is zero-filled and reported once, since that
     * means the logger was sized for a different IO than the one calling it.
     */
    void append_row(int timestep,
                    const std::vector<double> &u = {},
                    const std::vector<double> &y = {});

    void flush();
    std::string filename() const;
    /// Rows currently held in the Batch buffer. flush() writes them out and
    /// resets this to zero, so it answers "how much is pending", not "how much
    /// was recorded" -- for that, see total_rows_logged().
    size_t rows_logged() const { return head_; }
    /// Rows recorded over the whole run, across any number of flushes.
    size_t total_rows_logged() const { return total_rows_; }
    /// True if the run outlasted the Batch buffer, so the record stops early.
    bool overran() const { return overrun_; }

private:
    bool enabled_ = false;
    LoggingMode mode_ = LoggingMode::Batch;
    std::ofstream file_;
    std::string filename_;
    double dt_ = 0.0;
    std::map<std::string, std::string> metadata_;

    size_t nu_ = 0;
    size_t ny_ = 0;
    bool include_timing_ = true;
    size_t n_timing_ = 0; // trailing checkpoint columns: 5, or 0
    size_t row_size_ = 0; // timestep + t_cycle_start + nu + ny + n_timing_

    // Batch mode
    size_t head_ = 0;
    size_t total_rows_ = 0;
    bool overrun_ = false;
    bool size_mismatch_reported_ = false;
    std::vector<double> buffer_;

    // Cycle timing (absolute CLOCK_REALTIME seconds)
    double t_cycle_start_sec_ = 0.0;
    double t_read_control_end_sec_ = 0.0;
    double t_io_prep_end_sec_ = 0.0;
    double t_write_control_end_sec_ = 0.0;
    double t_read_measurement_end_sec_ = 0.0;
    double t_write_measurement_end_sec_ = 0.0;

    void fill_row(double *row, int timestep,
                  const std::vector<double> &u, const std::vector<double> &y);
    std::string current_timestamp() const;
    void write_header(std::ofstream &f) const;
    static double now_sec();
};
