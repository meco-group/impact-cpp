#ifndef LOGGING_UTILS_HPP
#define LOGGING_UTILS_HPP

#include <vector>
#include <string>

int c_print(const char *msg);
void print_trajectories(const std::vector<double> &x_opt,
                        const std::vector<double> &u_opt,
                        int nx_row, int nx_col,
                        int nu_row, int nu_col);

#endif // LOGGING_UTILS_HPP