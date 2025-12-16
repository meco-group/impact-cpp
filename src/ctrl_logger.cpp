#include "ctrl_logger.hpp"
#include <iostream>
#include <sstream>
#include <iomanip>
#include <chrono>
#include <stdexcept>
#include <filesystem>

namespace fs = std::filesystem;

void CtrlLogger::init(
    const std::string &base_name,
    size_t nx_current,
    size_t ny_current,
    size_t nu_current,
    double dt)
{
    if (!enabled_)
        return;

    nx_current_ = nx_current;
    ny_current_ = ny_current;
    nu_current_ = nu_current;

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
          << ",dt=" << dt << "\n";

    file_ << "timestep";
    for (int i = 0; i < nx_current_; ++i)
        file_ << ",x_current_" << i;
    for (int i = 0; i < ny_current_; ++i)
        file_ << ",y_current_" << i;
    for (int i = 0; i < nu_current_; ++i)
        file_ << ",u_current_" << i;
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
                            const std::vector<double> &x_current,
                            const std::vector<double> &y_current,
                            const std::vector<double> &u_current)
{
    if (!enabled_ || !file_.is_open())
        return;

    std::cout << "append u_ = " << x_current[0] << std::endl;

    file_ << timestep;
    // std::cout << " -- " << x_current[0] << "," << y_current[0] << "," << u_current[0] << "--" << std::endl;
    for (double v : x_current)
    {
        // std::cout << v;
        file_ << "," << v;
    }
    for (double v : y_current)
    {
        // std::cout << v;
        file_ << "," << v;
    }
    for (double v : u_current)
    {
        // std::cout << v;
        file_ << "," << v;
    }
    file_ << "\n";
    // std::cout << std::endl;
}

std::string CtrlLogger::filename() const
{
    return filename_;
}

std::string CtrlLogger::current_timestamp() const
{
    using namespace std::chrono;
    auto now = system_clock::now();
    std::time_t now_time = system_clock::to_time_t(now);
    std::tm local_tm = *std::localtime(&now_time);

    std::ostringstream oss;
    oss << std::put_time(&local_tm, "%Y-%m-%d_%H-%M-%S");
    return oss.str();
}
