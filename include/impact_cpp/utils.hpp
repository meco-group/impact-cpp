#ifndef UTILS_HPP
#define UTILS_HPP

#include <signal.h>

#define NSEC_PER_SEC 1000000000
extern volatile sig_atomic_t g_stop;
void handle_sigint(int sig);

#endif // UTILS_HPP