// include/impact_cpp/io_base.hpp
#pragma once
#include <vector>
#include <iostream>

#include "shared_vector.hpp"
#include "realtime_loop.hpp"

class IOBase
{
public:
    IOBase(SharedVector &state_sv, SharedVector &control_sv, int cycle_ns = 100000)
        : state_sv_(state_sv), control_sv_(control_sv),
          x_(state_sv.size(), 0.0), u_(control_sv.size(), 0.0),
          rt_loop_(cycle_ns) {}
    // Generic IO thread runner
    void run_IO_thread(bool rt_enable = false);
    void stop();

    // **Must be implemented and called by the user**
    virtual void initialize() = 0;

protected:
    SharedVector &control_sv_;
    SharedVector &state_sv_;
    std::vector<double> u_;
    std::vector<double> x_;
    RealtimeLoop rt_loop_;

    // **Must be implemented by the user**
    // Called in IO thread
    virtual void IO_prep() = 0;
    virtual void read_control() = 0;
    virtual void write_control() = 0;
    virtual void read_state() = 0;
    virtual void write_state() = 0;
    // Called once when stopping IO thread
    virtual void finish() = 0;
};
