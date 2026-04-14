#ifndef LOGGING_UTILS_HPP
#define LOGGING_UTILS_HPP

#include <vector>
#include <string>
#include <Eigen/Dense>

int c_print(const char *msg);
void print_trajectories(const std::vector<double> &x_opt,
                        const std::vector<double> &u_opt,
                        size_t nx_row, size_t nx_col,
                        size_t nu_row, size_t nu_col);
std::string vector_to_string(const std::vector<double> &vec);
std::string matrix_to_string(const Eigen::MatrixXd &mat);
#endif // LOGGING_UTILS_HPP