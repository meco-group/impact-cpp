#include "utils.hpp"
#include <cstring>
#include <iostream>
#include <signal.h>
#include <vector>
#include <stdexcept>
#include <sys/mman.h>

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

bool parse_rt_enable(int &argc, char **argv, const std::string &usage_extra)
{
    bool rt_enable = false;
    int write_idx = 1;

    for (int i = 1; i < argc; ++i)
    {
        if (std::strcmp(argv[i], "--enable-rt") == 0)
        {
            rt_enable = true;
        }
        else if (std::strcmp(argv[i], "--help") == 0)
        {
            std::cout << "Usage: " << argv[0] << " [--enable-rt] [--help] " << usage_extra << "\n";
            std::cout << "  --enable-rt    Use SCHED_FIFO realtime scheduling (requires root)\n";
            std::cout << "  --help         Show this help message\n";
            std::exit(0);
        }
        else
        {
            if (std::strncmp(argv[i], "--", 2) == 0)
                std::cerr << "Warning: unrecognized option '" << argv[i] << "'. Use --help to see available options.\n";
            argv[write_idx++] = argv[i];
        }
    }

    // Null-terminate remaining slots and update argc
    while (write_idx < argc)
        argv[write_idx++] = nullptr;
    argc = write_idx;

    return rt_enable;
}

void print_memory_footprint()
{
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line))
    {
        if (line.rfind("VmSize", 0) == 0 || line.rfind("VmRSS", 0) == 0)
            std::cerr << line << "\n";
    }
}

 void lock_memory() {
   int ret = mlockall(MCL_CURRENT | MCL_FUTURE);
   if (ret) {
     std::cerr << "Warning: mlockall failed (" << std::strerror(errno)
               << "). Memory will not be locked. "
               << "Increase RLIMIT_MEMLOCK (ulimit -l) for real-time operation."
               << std::endl;
   }
 }
