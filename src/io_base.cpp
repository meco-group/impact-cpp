#include "io_base.hpp"

#include <iostream>

#include "shared_vector.hpp"
#include "realtime_loop.hpp"
#include "io_logger.hpp"

void IOBase::run_IO_thread(bool rt_enable, size_t stack_size, size_t prefault_bytes)
{
    std::cout << "IO - Starting IO thread." << std::endl;

    bool ok = rt_loop_.start(
        [this](int i, double)
        {
            if (io_logger_)
                io_logger_->log_cycle_start();
            read_control();
            if (io_logger_)
                io_logger_->log_read_control_end();
            IO_prep();
            if (io_logger_)
                io_logger_->log_io_prep_end();
            write_control();
            if (io_logger_)
                io_logger_->log_write_control_end();
            read_measurement();
            if (io_logger_)
                io_logger_->log_read_measurement_end();
            write_measurement();
            if (io_logger_)
            {
                io_logger_->log_write_measurement_end();
                io_logger_->append_row(i);
            }
        },
        80, rt_enable, RealtimeLoop::pick_rt_cpu(),
        stack_size, prefault_bytes);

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
