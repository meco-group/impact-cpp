#include "io_logger.hpp"
#include <iostream>
#include <sstream>
#include <iomanip>
#include <stdexcept>
#include <filesystem>
#include <cmath>

namespace fs = std::filesystem;

void IOLogger::init(
    const std::string &base_name,
    double dt,
    const std::map<std::string, std::string> &metadata,
    LoggingMode mode,
    double max_duration_s)
{
    if (!enabled_)
        return;

    dt_ = dt;
    metadata_ = metadata;
    mode_ = mode;

    fs::path log_dir = fs::current_path() / "log" / "io_log";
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
        size_t capacity = static_cast<size_t>(std::ceil(max_duration_s / dt)) + 1;
        buffer_.assign(capacity * kRowSize, 0.0);
        head_ = 0;
        overrun_ = false;
    }

    std::cout << "Logging to file: " << filename_
              << " [" << (mode_ == LoggingMode::Batch ? "Batch" : "LineByLine") << "]"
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

double IOLogger::now_sec()
{
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}

void IOLogger::log_cycle_start()
{
    if (!enabled_)
        return;
    t_cycle_start_sec_ = now_sec();
}

void IOLogger::log_read_control_end()
{
    if (!enabled_)
        return;
    t_read_control_end_sec_ = now_sec();
}

void IOLogger::log_ec_send_end()
{
    if (!enabled_)
        return;
    t_ec_send_end_sec_ = now_sec();
}

void IOLogger::log_ec_exchange_end()
{
    if (!enabled_)
        return;
    t_ec_exchange_end_sec_ = now_sec();
}

void IOLogger::log_io_prep_end()
{
    if (!enabled_)
        return;
    t_io_prep_end_sec_ = now_sec();
}

void IOLogger::log_write_control_end()
{
    if (!enabled_)
        return;
    t_write_control_end_sec_ = now_sec();
}

void IOLogger::log_read_measurement_end()
{
    if (!enabled_)
        return;
    t_read_measurement_end_sec_ = now_sec();
}

void IOLogger::log_write_measurement_end()
{
    if (!enabled_)
        return;
    t_write_measurement_end_sec_ = now_sec();
}

void IOLogger::append_row(int timestep)
{
    if (!enabled_)
        return;

    double checkpoints[kNumCheckpoints] = {
        t_cycle_start_sec_,
        t_read_control_end_sec_,
        t_ec_send_end_sec_,
        t_ec_exchange_end_sec_,
        t_io_prep_end_sec_,
        t_write_control_end_sec_,
        t_read_measurement_end_sec_,
        t_write_measurement_end_sec_};

    if (mode_ == LoggingMode::LineByLine)
    {
        if (!file_.is_open())
            return;
        file_ << timestep;
        file_ << std::fixed << std::setprecision(9);
        for (double v : checkpoints)
            file_ << "," << v;
        file_ << "\n";
    }
    else // Batch
    {
        if (head_ * kRowSize + kRowSize > buffer_.size())
        {
            overrun_ = true;
            return;
        }
        double *row = buffer_.data() + head_ * kRowSize;
        size_t col = 0;
        row[col++] = static_cast<double>(timestep);
        for (double v : checkpoints)
            row[col++] = v;
        ++head_;
    }
}

void IOLogger::flush()
{
    if (!enabled_ || mode_ != LoggingMode::Batch || head_ == 0)
        return;

    std::ofstream f(filename_, std::ios::out);
    if (!f.is_open())
        throw std::runtime_error("Cannot open file for flush: " + filename_);

    write_header(f);

    for (size_t r = 0; r < head_; ++r)
    {
        const double *row = buffer_.data() + r * kRowSize;
        size_t col = 0;
        f << static_cast<int>(row[col++]); // timestep
        f << std::fixed << std::setprecision(9);
        for (size_t i = 0; i < kNumCheckpoints; ++i)
            f << "," << row[col++];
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
    f << "# dt=" << dt_;
    for (const auto &[key, value] : metadata_)
        f << "," << key << "=" << value;
    f << "\n";

    f << "timestep"
      << ",t_cycle_start"
      << ",t_read_control_end"
      << ",t_ec_send_end"
      << ",t_ec_exchange_end"
      << ",t_io_prep_end"
      << ",t_write_control_end"
      << ",t_read_measurement_end"
      << ",t_write_measurement_end"
      << "\n";
}
