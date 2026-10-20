#include "io_logger.hpp"
#include <algorithm>
#include <iostream>
#include <sstream>
#include <iomanip>
#include <stdexcept>
#include <filesystem>
#include <cmath>

namespace fs = std::filesystem;

namespace
{
constexpr size_t kTimingColumns = 5; // the per-stage checkpoints after t_cycle_start
}

void IOLogger::init(
    const std::string &base_name,
    double dt,
    const std::map<std::string, std::string> &metadata,
    LoggingMode mode,
    double max_duration_s,
    size_t nu,
    size_t ny,
    const std::string &log_directory,
    bool include_timing)
{
    if (!enabled_)
        return;

    dt_ = dt;
    metadata_ = metadata;
    mode_ = mode;
    nu_ = nu;
    ny_ = ny;
    include_timing_ = include_timing;
    n_timing_ = include_timing_ ? kTimingColumns : 0;
    row_size_ = 2 + nu_ + ny_ + n_timing_; // timestep, t_cycle_start, signals, checkpoints

    fs::path log_dir = log_directory.empty()
                           ? fs::current_path() / "log" / "io_log"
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
        if (dt <= 0.0)
            throw std::runtime_error("IOLogger::init: dt must be positive to size the batch buffer");
        size_t capacity = static_cast<size_t>(std::ceil(max_duration_s / dt)) + 1;
        buffer_.assign(capacity * row_size_, 0.0);
        head_ = 0;
        overrun_ = false;
    }

    std::cout << "Logging to file: " << filename_
              << " [" << (mode_ == LoggingMode::Batch ? "Batch" : "LineByLine") << "]"
              << ", nu=" << nu_ << ", ny=" << ny_
              << ", timing=" << (include_timing_ ? "on" : "off")
              << std::endl;
}

IOLogger::~IOLogger()
{
    if (enabled_ && mode_ == LoggingMode::Batch && head_ > 0)
        flush();
    if (file_.is_open())
        file_.close();
}

void IOLogger::enable(bool enable)
{
    enabled_ = enable;
}

// CLOCK_MONOTONIC, for the reasons set out at the top of ctrl_logger.cpp:
// the loops are paced on it, and it cannot be stepped backwards mid-run.
double IOLogger::now_sec()
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}

void IOLogger::log_cycle_start()
{
    if (!enabled_)
        return;
    t_cycle_start_sec_ = now_sec();
}

/*
The five below are the optional half: with include_timing off they cost a
branch instead of a clock read, which is the point of making it optional.
*/
void IOLogger::log_read_control_end()
{
    if (!enabled_ || !include_timing_)
        return;
    t_read_control_end_sec_ = now_sec();
}

void IOLogger::log_io_prep_end()
{
    if (!enabled_ || !include_timing_)
        return;
    t_io_prep_end_sec_ = now_sec();
}

void IOLogger::log_write_control_end()
{
    if (!enabled_ || !include_timing_)
        return;
    t_write_control_end_sec_ = now_sec();
}

void IOLogger::log_read_measurement_end()
{
    if (!enabled_ || !include_timing_)
        return;
    t_read_measurement_end_sec_ = now_sec();
}

void IOLogger::log_write_measurement_end()
{
    if (!enabled_ || !include_timing_)
        return;
    t_write_measurement_end_sec_ = now_sec();
}

void IOLogger::fill_row(double *row, int timestep,
                        const std::vector<double> &u, const std::vector<double> &y)
{
    size_t col = 0;
    row[col++] = static_cast<double>(timestep);
    row[col++] = t_cycle_start_sec_;

    // A vector shorter than the logger was sized for means the logger and the
    // IO disagree about the signal widths. Zero-fill so the file stays
    // rectangular, and say so once rather than once per cycle.
    if ((u.size() < nu_ || y.size() < ny_) && !size_mismatch_reported_)
    {
        size_mismatch_reported_ = true;
        std::cerr << "IOLogger warning: initialised for nu=" << nu_ << ", ny=" << ny_
                  << " but given u.size()=" << u.size() << ", y.size()=" << y.size()
                  << "; missing channels logged as zero." << std::endl;
    }

    const size_t n_u = std::min(nu_, u.size());
    for (size_t i = 0; i < n_u; ++i)
        row[col++] = u[i];
    col += nu_ - n_u;

    const size_t n_y = std::min(ny_, y.size());
    for (size_t i = 0; i < n_y; ++i)
        row[col++] = y[i];
    col += ny_ - n_y;

    if (include_timing_)
    {
        row[col++] = t_read_control_end_sec_;
        row[col++] = t_io_prep_end_sec_;
        row[col++] = t_write_control_end_sec_;
        row[col++] = t_read_measurement_end_sec_;
        row[col++] = t_write_measurement_end_sec_;
    }
}

void IOLogger::append_row(int timestep, const std::vector<double> &u, const std::vector<double> &y)
{
    if (!enabled_)
        return;

    if (mode_ == LoggingMode::LineByLine)
    {
        if (!file_.is_open())
            return;
        std::vector<double> row(row_size_, 0.0);
        fill_row(row.data(), timestep, u, y);
        ++total_rows_;
        file_ << static_cast<int>(row[0]);
        for (size_t c = 1; c < row_size_; ++c)
        {
            // Times need the absolute-epoch digits; signals do not.
            const bool is_time = (c == 1) || (c >= 2 + nu_ + ny_);
            if (is_time)
                file_ << std::fixed << std::setprecision(9) << "," << row[c];
            else
                file_ << std::defaultfloat << std::setprecision(10) << "," << row[c];
        }
        file_ << "\n";
    }
    else // Batch
    {
        if (head_ * row_size_ + row_size_ > buffer_.size())
        {
            overrun_ = true;
            return;
        }
        fill_row(buffer_.data() + head_ * row_size_, timestep, u, y);
        ++head_;
        ++total_rows_;
    }
}

/*
In LineByLine mode the rows are already written, but only as far as the
stream's buffer; flush() is the caller asking for them on disk, so push them
out rather than waiting for the destructor to close the file.
*/
void IOLogger::flush()
{
    if (!enabled_)
        return;

    if (mode_ == LoggingMode::LineByLine)
    {
        if (file_.is_open())
            file_.flush();
        return;
    }

    if (head_ == 0)
        return;

    std::ofstream f(filename_, std::ios::out);
    if (!f.is_open())
        throw std::runtime_error("Cannot open file for flush: " + filename_);

    write_header(f);

    for (size_t r = 0; r < head_; ++r)
    {
        const double *row = buffer_.data() + r * row_size_;
        f << static_cast<int>(row[0]); // timestep
        for (size_t c = 1; c < row_size_; ++c)
        {
            const bool is_time = (c == 1) || (c >= 2 + nu_ + ny_);
            if (is_time)
                f << std::fixed << std::setprecision(9) << "," << row[c];
            else
                f << std::defaultfloat << std::setprecision(10) << "," << row[c];
        }
        f << "\n";
    }

    if (overrun_)
        std::cerr << "IOLogger warning: batch buffer overrun, some rows dropped.\n";

    head_ = 0;
    overrun_ = false;
}

std::string IOLogger::filename() const
{
    return filename_;
}

std::string IOLogger::current_timestamp() const
{
    std::time_t now_time = std::time(nullptr);
    std::tm local_tm = *std::localtime(&now_time);

    std::ostringstream oss;
    oss << std::put_time(&local_tm, "%Y-%m-%d_%H-%M-%S");
    return oss.str();
}

void IOLogger::write_header(std::ofstream &f) const
{
    f << "# dt=" << dt_
      << ",nu=" << nu_
      << ",ny=" << ny_
      << ",timing=" << (include_timing_ ? 1 : 0)
      << ",t=CLOCK_MONOTONIC_seconds";
    for (const auto &[key, value] : metadata_)
        f << "," << key << "=" << value;
    f << "\n";

    f << "timestep,t_cycle_start";
    for (size_t i = 0; i < nu_; ++i)
        f << ",u_" << i;
    for (size_t i = 0; i < ny_; ++i)
        f << ",y_" << i;
    if (include_timing_)
    {
        f << ",t_read_control_end"
          << ",t_io_prep_end"
          << ",t_write_control_end"
          << ",t_read_measurement_end"
          << ",t_write_measurement_end";
    }
    f << "\n";
}
