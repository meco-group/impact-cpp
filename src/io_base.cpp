#include "io_base.hpp"

#include <iostream>

#include "shared_vector.hpp"
#include "realtime_loop.hpp"

void IOBase::run_IO_thread(bool rt_enable)
{
    std::cout << "IO - Starting IO thread." << std::endl;

    bool ok = rt_loop_.start(
        [this](int, double)
        {
            IO_prep();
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
    finish();
    std::cout << "IO - Stopping IO thread." << std::endl;
    rt_loop_.stop();
}
