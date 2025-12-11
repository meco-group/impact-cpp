#include "io_base.hpp"

#include <iostream>

void IOBase::run_IO_thread(bool rt_enable)
{
    std::cout << "IO - Starting IO thread." << std::endl;

    bool ok = rt_loop_.start(
        [this](int, double)
        {
            read_control();
            write_control();
            read_state();
            write_state();
        },
        80, rt_enable);

    if (!ok)
        std::cerr << "IO - Failed to start realtime loop!" << std::endl;
}

void IOBase::stop()
{
    std::cout << "IO - Stopping IO thread." << std::endl;
    rt_loop_.stop();
}
