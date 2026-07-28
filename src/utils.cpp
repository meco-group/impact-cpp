#include "utils.hpp"
#include <signal.h>
#include <vector>

volatile sig_atomic_t g_stop = 0;

void handle_sigint(int sig)
{
    g_stop = 1;
}

std::vector<double> matrix_vector_product(const std::vector<double> &matrix, const std::vector<double> &vector, int rows, int cols)
{
    std::vector<double> result(rows, 0.0);
    matrix_vector_product(matrix, vector, rows, cols, result);
    return result;
}

void matrix_vector_product(const std::vector<double> &matrix, const std::vector<double> &vec, int rows, int cols, std::vector<double> &result)
{
    for (int i = 0; i < rows; ++i)
    {
        result[i] = 0.0;
        for (int j = 0; j < cols; ++j)
        {
            result[i] += matrix[i * cols + j] * vec[j];
        }
    }
}