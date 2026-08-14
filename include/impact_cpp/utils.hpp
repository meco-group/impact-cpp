#ifndef UTILS_HPP
#define UTILS_HPP

#include <signal.h>
#include <string>
#include <vector>

#define NSEC_PER_SEC 1000000000
extern volatile sig_atomic_t g_stop;
void handle_sigint(int sig);
std::vector<double> matrix_vector_product(const std::vector<double> &matrix, const std::vector<double> &vector, int rows, int cols);
void matrix_vector_product(const std::vector<double> &matrix, const std::vector<double> &vec, int rows, int cols, std::vector<double> &result);

/// Parse command-line arguments for a boolean --enable-rt flag.
/// Returns true if --enable-rt was found among argv[1..argc-1].
/// Prints a usage message and exits if --help is found.
/// Removes consumed flags from argv/argc so the caller can process remaining args.
bool parse_rt_enable(int &argc, char **argv, const std::string &usage_extra = "");

enum ConditionMode
{
    ANY,
    ALL
};

#endif // UTILS_HPP