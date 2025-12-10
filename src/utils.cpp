#include "utils.hpp"
#include <signal.h>

volatile sig_atomic_t g_stop = 0;

void handle_sigint(int sig)
{
    g_stop = 1;
}
