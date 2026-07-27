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
            read_control();
            IO_prep();
            write_control();
            read_measurement();
            write_measurement();
        },
        80, rt_enable, RealtimeLoop::pick_rt_cpu());

    if (!ok)
        std::cerr << "IO - Failed to start realtime loop!" << std::endl;
}

void IOBase::read_control()
{
    control_sv_.read_into(u_);
}

void IOBase::write_measurement()
{
    measurement_sv_.write(y_);
}

void IOBase::stop()
{
    std::cout << "IO - Stopping IO thread." << std::endl;
    rt_loop_.stop();
    finish();
}
