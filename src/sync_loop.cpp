#include "sync_loop.hpp"

#include <chrono>
#include <cmath>
#include <iostream>
#include <thread>

#include "simulator.hpp"
#include "utils.hpp"

namespace
{

/// Adapters that let the existing IO and simulator classes play the
/// SyncPlant role without either of them having to know SyncLoop exists.
class IOPlant : public SyncPlant
{
public:
    explicit IOPlant(IOBase &io) : io_(io) {}

    void acquire(int k) override { io_.io_acquire(k); }
    void dispatch(int k) override { io_.io_dispatch(k); }
    void shutdown() override { io_.io_finish(); }

private:
    IOBase &io_;
};

class SimulatorPlant : public SyncPlant
{
public:
    explicit SimulatorPlant(Simulator &sim) : sim_(sim) {}

    void acquire(int k) override { sim_.sim_acquire(k); }
    void dispatch(int k) override { sim_.sim_dispatch(k); }

private:
    Simulator &sim_;
};

} // namespace

SyncLoop::SyncLoop(double sampling_time_ns, const std::string &name)
    : name_(name),
      cycle_ns_(static_cast<long>(sampling_time_ns)),
      rt_loop_(static_cast<long>(sampling_time_ns), name)
{
}

SyncLoop::~SyncLoop()
{
    stop();
}

SyncLoop &SyncLoop::add(IOBase &io)
{
    io.set_loop_attached(true);
    owned_plants_.push_back(std::make_unique<IOPlant>(io));
    plants_.push_back(owned_plants_.back().get());
    return *this;
}

SyncLoop &SyncLoop::add(Simulator &simulator)
{
    simulator.set_loop_attached(true);
    owned_plants_.push_back(std::make_unique<SimulatorPlant>(simulator));
    plants_.push_back(owned_plants_.back().get());
    return *this;
}

SyncLoop &SyncLoop::add(SyncPlant &plant)
{
    plants_.push_back(&plant);
    return *this;
}

SyncLoop &SyncLoop::add(Controller &controller, int every, int offset)
{
    controller.set_loop_attached(true);
    Participant p;
    p.controller = &controller;
    p.every = every < 1 ? 1 : every;
    p.offset = offset;
    participants_.push_back(p);
    return *this;
}

SyncLoop &SyncLoop::add(SyncTask &task, int every, int offset)
{
    Participant p;
    p.task = &task;
    p.every = every < 1 ? 1 : every;
    p.offset = offset;
    participants_.push_back(p);
    return *this;
}

/*
A controller's sampling time is baked into its discretisation and into its
log metadata, so a loop that ticks it at a different rate would silently
invalidate both. Catch it at start() rather than let the experiment run.
*/
bool SyncLoop::check_sampling_times() const
{
    bool ok = true;
    for (const Participant &p : participants_)
    {
        if (!p.controller)
            continue;

        const double expected = dt() * p.every;
        if (std::fabs(p.controller->dt() - expected) > 1e-9 * expected)
        {
            std::cerr << name_ << ": controller sampling time " << p.controller->dt()
                      << " s does not match the loop period " << dt() << " s";
            if (p.every != 1)
                std::cerr << " x " << p.every;
            std::cerr << " (= " << expected << " s)." << std::endl;
            ok = false;
        }
    }
    return ok;
}

void SyncLoop::tick_once(int k)
{
    tick_ = k;

    for (SyncPlant *plant : plants_)
        plant->acquire(k);

    for (Participant &p : participants_)
    {
        if (!p.due(k))
            continue;
        if (p.controller)
            p.controller->ctrl_sense(k);
        else
            p.task->sense(k);
    }

    for (Participant &p : participants_)
    {
        if (!p.due(k))
            continue;
        if (p.controller)
            p.controller->ctrl_compute(k);
        else
            p.task->compute(k);
    }

    for (Participant &p : participants_)
    {
        if (!p.due(k))
            continue;
        if (p.controller)
            p.controller->ctrl_actuate(k);
        else
            p.task->actuate(k);
    }

    for (SyncPlant *plant : plants_)
        plant->dispatch(k);
}

bool SyncLoop::start(bool rt_enable, int priority, size_t stack_size, size_t prefault_bytes)
{
    if (started_)
    {
        std::cerr << name_ << ": already running." << std::endl;
        return false;
    }
    if (plants_.empty() && participants_.empty())
    {
        std::cerr << name_ << ": nothing registered; not starting." << std::endl;
        return false;
    }
    if (!check_sampling_times())
        return false;

    std::cout << name_ << ": starting " << plants_.size() << " plant(s) and "
              << participants_.size() << " participant(s) on one thread." << std::endl;

    stop_requested_ = false;
    tick_ = 0;

    const bool ok = rt_loop_.start(
        [this](int k, double) { tick_once(k); },
        priority, rt_enable, RealtimeLoop::pick_rt_cpu(), stack_size, prefault_bytes);

    if (!ok)
    {
        std::cerr << name_ << ": failed to start realtime loop!" << std::endl;
        return false;
    }
    started_ = true;
    return true;
}

void SyncLoop::wait()
{
    while (!g_stop && !stop_requested_)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
}

void SyncLoop::run_for(double seconds, bool rt_enable, int priority, size_t stack_size,
                       size_t prefault_bytes)
{
    if (!start(rt_enable, priority, stack_size, prefault_bytes))
        return;

    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
    while (!g_stop && !stop_requested_ && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));

    stop();
}

/*
Shutting down is one thing the asynchronous setup cannot do: there, the
controllers stop while the IO thread keeps re-writing whatever control was
left in the SharedVector, until it is stopped in turn. Owning the whole cycle
means we can zero the controls and then actually clock them out to the
hardware before releasing it.
*/
void SyncLoop::stop()
{
    if (!started_)
        return;
    started_ = false;

    rt_loop_.stop();

    for (Participant &p : participants_)
    {
        if (!p.controller)
            continue;
        p.controller->disable();
        p.controller->zero_control();
    }

    const int k = tick_;
    for (int i = 1; i <= shutdown_ticks_; ++i)
    {
        for (SyncPlant *plant : plants_)
            plant->dispatch(k + i);
        for (SyncPlant *plant : plants_)
            plant->acquire(k + i);
        std::this_thread::sleep_for(std::chrono::nanoseconds(cycle_ns_));
    }

    for (SyncPlant *plant : plants_)
        plant->shutdown();

    std::cout << name_ << ": stopped after " << k + 1 << " ticks." << std::endl;
}
