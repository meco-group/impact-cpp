#pragma once
#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <map>

class CtrlLogger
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
        const std::string &log_directory = "");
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

    std::string filename() const;

private:
    bool enabled_ = false;
    std::ofstream file_;
    std::string filename_;
    size_t nx_current_, ny_current_, nu_current_, nuff_current_;

    std::string current_timestamp() const;
};
