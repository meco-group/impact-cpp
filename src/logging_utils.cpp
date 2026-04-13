#include "logging_utils.hpp"
#include <cstdio>
#include <fstream>
#include <string>
#include <iostream>
#include <iomanip>
#include <Eigen/Dense>

int c_print(const char *msg)
{
    return printf("%s", msg);
}

void print_trajectories(const std::vector<double> &x_opt,
                        const std::vector<double> &u_opt,
                        size_t nx_row, size_t nx_col,
                        size_t nu_row, size_t nu_col)
{
    std::cout << "\n=== MPC Trajectories ===\n";
    std::cout << std::fixed << std::setprecision(6);

    // --- State trajectory ---
    std::cout << "\nState trajectory (x_opt):\n";
    for (int col = 0; col < nx_col; ++col)
    {
        std::cout << "Step " << std::setw(2) << col << ": ";
        for (int row = 0; row < nx_row; ++row)
        {
            std::cout << std::setw(10) << x_opt[col * nx_row + row] << " ";
        }
        std::cout << "\n";
    }

    // --- Control trajectory ---
    std::cout << "\nControl trajectory (u_opt):\n";
    for (int col = 0; col < nu_col; ++col)
    {
        std::cout << "Step " << std::setw(2) << col << ": ";
        for (int row = 0; row < nu_row; ++row)
        {
            std::cout << std::setw(10) << u_opt[col * nu_row + row] << " ";
        }
        std::cout << "\n";
    }

    std::cout << "=========================\n";
}

std::string vector_to_string(const std::vector<double> &vec)
{
    std::stringstream ss;
    ss << "[";
    for (size_t i = 0; i < vec.size(); ++i)
    {
        ss << vec[i] << (i == vec.size() - 1 ? "" : " ");
    }
    ss << "]";
    return ss.str();
}

std::string matrix_to_string(const Eigen::MatrixXd &mat)
{
    std::stringstream ss;
    ss << "[";
    for (int i = 0; i < mat.rows(); ++i)
    {
        for (int j = 0; j < mat.cols(); ++j)
        {
            ss << mat(i, j) << (j == mat.cols() - 1 ? "" : " ");
        }
        ss << (i == mat.rows() - 1 ? "" : "; ");
    }
    ss << "]";
    return ss.str();
}