#pragma once
#include <vector>
#include <string>
#include <fstream>

class MPCLogger
{
public:
    MPCLogger() {}
    ~MPCLogger();
    void enable(bool enable);
    void init(const std::string &base_name,
              int nx_current,
              int nu_current,
              int nx_opt,
              int nu_opt,
              double dt);
    void append_row(int timestep,
                    const std::vector<double> &x_current,
                    const std::vector<double> &u_current,
                    const std::vector<double> &x_opt,
                    const std::vector<double> &u_opt);

    std::string filename() const;

private:
    bool enabled_ = false;
    std::ofstream file_;
    std::string filename_;
    int nx_current_, nu_current_, nx_opt_, nu_opt_;

    std::string current_timestamp() const;
};
