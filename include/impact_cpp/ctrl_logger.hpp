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
    void init(const std::string &base_name,
              int nx_current,
              int nu_current,
              double dt);
    void append_row(int timestep,
                    const std::vector<double> &x_current,
                    const std::vector<double> &u_current);

    std::string filename() const;

private:
    bool enabled_ = false;
    std::ofstream file_;
    std::string filename_;
    int nx_current_, nu_current_;

    std::string current_timestamp() const;
};
