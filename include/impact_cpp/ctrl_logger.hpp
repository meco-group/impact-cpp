#pragma once
#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <map>
#include <time.h>

enum class LoggingMode
{
    LineByLine,
    Batch
};

class CtrlLogger
{
public:
    CtrlLogger() {}
    ~CtrlLogger();
    void enable(bool enable);
    bool enabled() const { return enabled_; }
    void init(
        const std::string &base_name,
        size_t nx, size_t ny, size_t nu,
        double dt,
        const std::map<std::string, std::string> &metadata = {},
        size_t nu_ff = 0,
        LoggingMode mode = LoggingMode::LineByLine,
        double max_duration_s = 120.0);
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
    struct timespec start_time_;

    std::string current_timestamp() const;
    void write_header(std::ofstream &f) const;
};
