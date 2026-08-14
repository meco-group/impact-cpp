#pragma once

// Common timing interface shared by CtrlLogger and MPCLogger so Controller
// can record cycle timing regardless of which logger type a subclass uses.
class CycleLogger
{
public:
    virtual ~CycleLogger() = default;
    virtual void log_cycle_start() = 0;
    virtual void log_compute_end() = 0;
};
