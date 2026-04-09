#pragma once
#include <vector>
#include <string>
#include <fstream>

class CtrlLogger
{
public:
    CtrlLogger() {}
    ~CtrlLogger();
    void enable(bool enable);
    bool enabled() const { return enabled_; }
    void init(const std::string &base_name,
              size_t ny_current,
              size_t nu_current,
              double dt);
    void init(const std::string &base_name,
              size_t nx_current,
              size_t ny_current,
              size_t nu_current,
              double dt);
    void init(const std::string &base_name,
              size_t nx_current,
              size_t ny_current,
              size_t nu_current,
              double dt,
              const std::vector<double> &K);
    void append_row(int timestep,
                    bool ctrl_enabled,
                    const std::vector<double> &y_current,
                    const std::vector<double> &u_current);
    void append_row_ref(int timestep,
                        bool ctrl_enabled,
                        const std::vector<double> &y_current,
                        const std::vector<double> &u_current,
                        const std::vector<double> &y_ref);
    void append_row_state(int timestep,
                          bool ctrl_enabled,
                          const std::vector<double> &x_current,
                          const std::vector<double> &y_current,
                          const std::vector<double> &u_current);
    void append_row_state_ref(int timestep,
                              bool ctrl_enabled,
                              const std::vector<double> &x_current,
                              const std::vector<double> &y_current,
                              const std::vector<double> &u_current,
                              const std::vector<double> &x_ref);

    std::string filename() const;

private:
    bool enabled_ = false;
    std::ofstream file_;
    std::string filename_;
    size_t nx_current_, ny_current_, nu_current_;

    std::string current_timestamp() const;
};
