// include/impact_cpp/io_base.hpp
#pragma once
#include <vector>
#include <iostream>

#include "shared_vector.hpp"
#include "realtime_loop.hpp"

class IOLogger;

inline SharedVector io_dummy_sv;

class IOBase
{
public:
    IOBase(SharedVector &measurement_sv, SharedVector &control_sv, int cycle_ns = 100000)
        : measurement_sv_(measurement_sv), control_sv_(control_sv),
          y_(measurement_sv.size(), 0.0), u_(control_sv.size(), 0.0),
          rt_loop_(cycle_ns, "IO loop") {}
    IOBase(int cycle_ns = 100000)
        : measurement_sv_(io_dummy_sv), control_sv_(io_dummy_sv),
          y_(0.0), u_(0.0),
          rt_loop_(cycle_ns, "IO loop") {}

    // Generic IO thread runner
    void run_IO_thread(bool rt_enable = false,
                       size_t stack_size = 0,
                       size_t prefault_bytes = 0);
    void stop();

    // **Must be implemented and called by the user**
    virtual void initialize() = 0;

protected:
    SharedVector &control_sv_;
    SharedVector &measurement_sv_;
    std::vector<double> u_;
    std::vector<double> y_;
    RealtimeLoop rt_loop_;

    /// Optional pointer to an IOLogger for cycle timing (set by subclasses).
    IOLogger *io_logger_ = nullptr;

    // **Must be implemented by the user**
    // Called in IO thread
    virtual void IO_prep() = 0;
    virtual void read_control();
    virtual void write_measurement();
    virtual void write_control() = 0;
    virtual void read_measurement() = 0;
    // Called once when stopping IO thread
    virtual void finish() = 0;
};
