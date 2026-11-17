#include "mpc_logger.hpp"
#include <iostream>
#include <sstream>
#include <iomanip>
#include <chrono>
#include <stdexcept>
#include <filesystem>

namespace fs = std::filesystem;

void MPCLogger::init(
    const std::string &base_name,
    size_t nx_current,
    size_t ny_current,
    size_t nu_current,
    size_t nx_opt,
    size_t nu_opt,
    double dt)
{
    if (!enabled_)
        return;

    nx_current_ = nx_current;
    ny_current_ = ny_current;
    nu_current_ = nu_current;
    nx_opt_ = nx_opt;
    nu_opt_ = nu_opt;

    fs::path log_dir = fs::current_path() / "log";
    if (!fs::exists(log_dir))
    {
        fs::create_directories(log_dir);
    }

    filename_ = log_dir / (base_name + "_" + current_timestamp() + ".csv");

    file_.open(filename_, std::ios::out);
    if (!file_.is_open())
    {
        throw std::runtime_error("Cannot open file: " + filename_);
    }

    file_ << "# nx_current=" << nx_current_
          << ",ny_current=" << ny_current_
          << ",nu_current=" << nu_current_
          << ",nx_opt=" << nx_opt_
          << ",nu_opt=" << nu_opt_
          << ",dt=" << dt << "\n";

    file_ << "timestep";
    file_ << ",t_cycle_start";
    file_ << ",t_compute_end";
    file_ << ",ctrl_enabled";
    for (int i = 0; i < nx_current_; ++i)
        file_ << ",x_current_" << i;
    for (int i = 0; i < ny_current_; ++i)
        file_ << ",y_current_" << i;
    for (int i = 0; i < nu_current_; ++i)
        file_ << ",u_current_" << i;
    for (int i = 0; i < nx_opt_; ++i)
        file_ << ",x_opt_" << i;
    for (int i = 0; i < nu_opt_; ++i)
        file_ << ",u_opt_" << i;
    file_ << "\n";

    std::cout << "Logging to file: " << filename_ << std::endl;
}

MPCLogger::~MPCLogger()
{
    if (file_.is_open())
    {
        file_.close();
    }
}

void MPCLogger::enable(bool enable)
{
    enabled_ = enable;
}

void MPCLogger::log_cycle_start()
{
    if (!enabled_)
        return;
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    t_cycle_start_sec_ = static_cast<double>(ts.tv_sec) +
                         static_cast<double>(ts.tv_nsec) * 1e-9;
}

void MPCLogger::log_compute_end()
{
    if (!enabled_)
        return;
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    t_compute_end_sec_ = static_cast<double>(ts.tv_sec) +
                         static_cast<double>(ts.tv_nsec) * 1e-9;
}

void MPCLogger::append_row(
    int timestep,
    bool ctrl_enabled,
    const std::vector<double> &x_current,
    const std::vector<double> &y_current,
    const std::vector<double> &u_current,
    const std::vector<double> &x_opt,
    const std::vector<double> &u_opt)
{
    if (!enabled_ || !file_.is_open())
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
    for (double v : x_opt)
        file_ << "," << v;
    for (double v : u_opt)
        file_ << "," << v;
    file_ << "\n";
}

std::string MPCLogger::filename() const
{
    return filename_;
}

std::string MPCLogger::current_timestamp() const
{
    using namespace std::chrono;
    auto now = system_clock::now();
    std::time_t now_time = system_clock::to_time_t(now);
    std::tm local_tm = *std::localtime(&now_time);

    std::ostringstream oss;
    oss << std::put_time(&local_tm, "%Y-%m-%d_%H-%M-%S");
    return oss.str();
}
