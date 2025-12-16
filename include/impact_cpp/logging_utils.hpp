#ifndef LOGGING_UTILS_HPP
#define LOGGING_UTILS_HPP

#include <vector>
#include <string>

int c_print(const char *msg);
void print_trajectories(const std::vector<double> &x_opt,
                        const std::vector<double> &u_opt,
                        size_t nx_row, size_t nx_col,
                        size_t nu_row, size_t nu_col);

#endif // LOGGING_UTILS_HPP