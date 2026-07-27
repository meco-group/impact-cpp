#include "ctrl_logger.hpp"
#include <iostream>
#include <sstream>
#include <iomanip>
#include <stdexcept>
#include <filesystem>
#include <map>

namespace fs = std::filesystem;

void CtrlLogger::init(
    const std::string &base_name,
    size_t nx, size_t ny, size_t nu,
    double dt,
    const std::map<std::string, std::string> &metadata,
    size_t nu_ff)
{
    if (!enabled_)
        return;

    nx_current_ = nx;
    ny_current_ = ny;
    nu_current_ = nu;
    nuff_current_ = nu_ff;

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

    start_time_ = {};
    clock_gettime(CLOCK_MONOTONIC, &start_time_);

    // Write system dimensions
    file_ << "# nx_current=" << nx_current_
          << ",ny_current=" << ny_current_
          << ",nu_current=" << nu_current_
          << ",dt=" << dt;

    // Write any extra metadata passed in
    for (const auto &[key, value] : metadata)
    {
        file_ << "," << key << "=" << value;
    }
    file_ << "\n";

    // Write column headers
    file_ << "timestep";
    file_ << ",timestamp";
    file_ << ",ctrl_enabled";
    for (int i = 0; i < nx_current_; ++i)
        file_ << ",x_current_" << i;
    for (int i = 0; i < ny_current_; ++i)
        file_ << ",y_current_" << i;
    for (int i = 0; i < nu_current_; ++i)
        file_ << ",u_current_" << i;
    for (int i = 0; i < nuff_current_; ++i)
        file_ << ",u_ff_" << i;
    for (int i = 0; i < nx_current_; ++i)
        file_ << ",x_ref_" << i;
    for (int i = 0; i < ny_current_; ++i)
        file_ << ",y_ref_" << i;
    file_ << "\n";

    std::cout << "Logging to file: " << filename_ << std::endl;
}

CtrlLogger::~CtrlLogger()
{
    if (file_.is_open())
    {
        file_.close();
    }
}

void CtrlLogger::enable(bool enable)
{
    enabled_ = enable;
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
    if (!enabled_ || !file_.is_open())
        return;

    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    double elapsed = (now.tv_sec - start_time_.tv_sec) +
                     (now.tv_nsec - start_time_.tv_nsec) * 1e-9;

    file_ << timestep;
    file_ << "," << elapsed;
    file_ << "," << (ctrl_enabled ? 1 : 0);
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
