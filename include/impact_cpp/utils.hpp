#ifndef UTILS_HPP
#define UTILS_HPP

#include <signal.h>
#include <vector>

#define NSEC_PER_SEC 1000000000
extern volatile sig_atomic_t g_stop;
void handle_sigint(int sig);
std::vector<double> matrix_vector_product(const std::vector<double> &matrix, const std::vector<double> &vector, int rows, int cols);
void matrix_vector_product(const std::vector<double> &matrix, const std::vector<double> &vec, int rows, int cols, std::vector<double> &result);

enum ConditionMode
{
    ANY,
    ALL
};

#endif // UTILS_HPP