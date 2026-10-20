#include "ctrl_logger.hpp"
#include <iostream>
#include <sstream>
#include <iomanip>
#include <stdexcept>
#include <filesystem>
#include <map>
#include <cmath>

namespace fs = std::filesystem;

void CtrlLogger::init(
    const std::string &base_name,
    size_t nx, size_t ny, size_t nu,
    double dt,
    const std::map<std::string, std::string> &metadata,
    size_t nu_ff,
    const std::string &log_directory,
    LoggingMode mode,
    double max_duration_s)
{
    if (!enabled_)
        return;

    nx_current_ = nx;
    ny_current_ = ny;
    nu_current_ = nu;
    nuff_current_ = nu_ff;
    dt_ = dt;
    metadata_ = metadata;
    mode_ = mode;

    fs::path log_dir = log_directory.empty()
                           ? fs::current_path() / "log"
                           : fs::path(log_directory);
    if (!fs::exists(log_dir))
    {
        fs::create_directories(log_dir);
    }

    filename_ = log_dir / (base_name + "_" + current_timestamp() + ".csv");

    if (mode_ == LoggingMode::LineByLine)
    {
        file_.open(filename_, std::ios::out);
        if (!file_.is_open())
            throw std::runtime_error("Cannot open file: " + filename_);
        write_header(file_);
    }
    else // Batch
    {
        // row: timestep(1) + t_cycle_start(1) + t_compute_end(1) + ctrl_enabled(1) + x(nx) + y(ny) + u(nu) + u_ff(nu_ff) + x_ref(nx) + y_ref(ny)
        row_size_ = 4 + 2 * nx + 2 * ny + nu + nu_ff;
        size_t capacity = static_cast<size_t>(std::ceil(max_duration_s / dt)) + 1;
        buffer_.assign(capacity * row_size_, 0.0);
        head_ = 0;
        overrun_ = false;
    }

    std::cout << "Logging to file: " << filename_
              << " [" << (mode_ == LoggingMode::Batch ? "Batch" : "LineByLine") << "]"
              << std::endl;
    struct timespec wall;
    clock_gettime(CLOCK_REALTIME, &wall);
    t0_realtime_sec_ = static_cast<double>(wall.tv_sec) +
                       static_cast<double>(wall.tv_nsec) * 1e-9;
}

CtrlLogger::~CtrlLogger()
{
    if (enabled_ && mode_ == LoggingMode::Batch && head_ > 0)
        flush();
    if (file_.is_open())
        file_.close();
}

void CtrlLogger::enable(bool enable)
{
    enabled_ = enable;
}

// Cycle stamps come from CLOCK_MONOTONIC, not CLOCK_REALTIME.
//
// The loops are paced on CLOCK_MONOTONIC already -- realtime_loop sleeps with
// clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME) against absolute deadlines
// -- so stamping the log from the same clock is what makes a logged interval
// mean the same thing as the interval the loop actually kept.
//
// CLOCK_REALTIME can be stepped by time sync while a run is in progress, and
// then the column is not merely imprecise, it is unordered: measured on a
// WSL2 host, fourteen backward steps of ~0.35 s over a four-minute run, a
// total of 5 s lost against a loop whose cadence never left 10.000 ms. Any
// analysis differencing that column -- every plot of these logs does -- reads
// the clock correction as if the machine had done something.
//
// The wall-clock instant the run began is kept in the header (t0_realtime)
// and in the file name, which is all that is wanted of a calendar here:
// elapsed time is what the rows are for, and dates are for finding the run.
void CtrlLogger::log_cycle_start()
{
    if (!enabled_)
        return;
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    t_cycle_start_sec_ = static_cast<double>(ts.tv_sec) +
                         static_cast<double>(ts.tv_nsec) * 1e-9;
}

void CtrlLogger::log_compute_end()
{
    if (!enabled_)
        return;
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    t_compute_end_sec_ = static_cast<double>(ts.tv_sec) +
                         static_cast<double>(ts.tv_nsec) * 1e-9;
}

void CtrlLogger::append_row(int timestep,
                            bool ctrl_enabled,
                            const std::vector<double> &x_current,
                            const std::vector<double> &y_current,
                            const std::vector<double> &u_current,
                            const std::vector<double> &u_ff_current,
                            const std::vector<double> &x_ref,
                            const std::vector<double> &y_ref)
{
    if (!enabled_)
        return;

    if (mode_ == LoggingMode::LineByLine)
    {
        if (!file_.is_open())
            return;
        file_ << timestep;
        file_ << std::fixed << std::setprecision(9) << "," << t_cycle_start_sec_;
        file_ << "," << t_compute_end_sec_;
        file_ << std::defaultfloat << "," << (ctrl_enabled ? 1 : 0);
        for (double v : x_current)
            file_ << "," << v;
        for (double v : y_current)
            file_ << "," << v;
        for (double v : u_current)
            file_ << "," << v;
        for (double v : u_ff_current)
            file_ << "," << v;
        for (double v : x_ref)
            file_ << "," << v;
        for (double v : y_ref)
            file_ << "," << v;
        file_ << "\n";
    }
    else // Batch
    {
        if (head_ * row_size_ + row_size_ > buffer_.size())
        {
            overrun_ = true;
            return;
        }
        double *row = buffer_.data() + head_ * row_size_;
        size_t col = 0;
        row[col++] = static_cast<double>(timestep);
        row[col++] = t_cycle_start_sec_;
        row[col++] = t_compute_end_sec_;
        row[col++] = ctrl_enabled ? 1.0 : 0.0;
        for (double v : x_current)
            row[col++] = v;
        for (double v : y_current)
            row[col++] = v;
        for (double v : u_current)
            row[col++] = v;
        for (double v : u_ff_current)
            row[col++] = v;
        for (double v : x_ref)
            row[col++] = v;
        for (double v : y_ref)
            row[col++] = v;
        ++head_;
    }
}

void CtrlLogger::append_row(int timestep,
                            bool ctrl_enabled,
                            const std::vector<double> &x_current,
                            const std::vector<double> &y_current,
                            const std::vector<double> &u_current,
                            const std::vector<double> &x_ref,
                            const std::vector<double> &y_ref)
{
    append_row(timestep, ctrl_enabled, x_current, y_current, u_current, {}, x_ref, y_ref);
}

void CtrlLogger::flush()
{
    if (!enabled_ || mode_ != LoggingMode::Batch || head_ == 0)
        return;

    std::ofstream f(filename_, std::ios::out);
    if (!f.is_open())
        throw std::runtime_error("Cannot open file for flush: " + filename_);

    write_header(f);

    for (size_t r = 0; r < head_; ++r)
    {
        const double *row = buffer_.data() + r * row_size_;
        size_t col = 0;
        f << static_cast<int>(row[col++]);                             // timestep
        f << std::fixed << std::setprecision(9) << "," << row[col++];  // t_cycle_start
        f << "," << row[col++];                                        // t_compute_end
        f << std::defaultfloat << "," << static_cast<int>(row[col++]); // ctrl_enabled
        size_t remaining = row_size_ - 4;
        for (size_t i = 0; i < remaining; ++i)
            f << "," << row[col++];
        f << "\n";
    }

    if (overrun_)
        std::cerr << "CtrlLogger warning: batch buffer overrun, some rows dropped.\n";

    head_ = 0;
    overrun_ = false;
}

std::string CtrlLogger::filename() const
{
    return filename_;
}

std::string CtrlLogger::current_timestamp() const
{
    std::time_t now_time = std::time(nullptr);
    std::tm local_tm = *std::localtime(&now_time);

    std::ostringstream oss;
    oss << std::put_time(&local_tm, "%Y-%m-%d_%H-%M-%S");
    return oss.str();
}

void CtrlLogger::write_header(std::ofstream &f) const
{
    f << "# nx_current=" << nx_current_
      << ",ny_current=" << ny_current_
      << ",nu_current=" << nu_current_
      << ",dt=" << dt_
      << std::fixed << std::setprecision(9)
      << ",t0_realtime=" << t0_realtime_sec_ << std::defaultfloat;

    for (const auto &[key, value] : metadata_)
        f << "," << key << "=" << value;
    f << "\n";

    f << "timestep";
    f << ",t_cycle_start";
    f << ",t_compute_end";
    f << ",ctrl_enabled";
    for (size_t i = 0; i < nx_current_; ++i)
        f << ",x_current_" << i;
    for (size_t i = 0; i < ny_current_; ++i)
        f << ",y_current_" << i;
    for (size_t i = 0; i < nu_current_; ++i)
        f << ",u_current_" << i;
    for (size_t i = 0; i < nuff_current_; ++i)
        f << ",u_ff_" << i;
    for (size_t i = 0; i < nx_current_; ++i)
        f << ",x_ref_" << i;
    for (size_t i = 0; i < ny_current_; ++i)
        f << ",y_ref_" << i;
    f << "\n";
}
