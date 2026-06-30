#include "realtime_loop.hpp"
#include <iostream>
#include <string>

using namespace std;

// ---------------- Constructor / Destructor ----------------
RealtimeLoop::RealtimeLoop() {}
RealtimeLoop::RealtimeLoop(long cycle_ns, const std::string name)
    : cycle_ns_(cycle_ns), running_(false), thread_created_(false), name_(name) {}

RealtimeLoop::~RealtimeLoop()
{
    stop();
}

// ---------------- Public Methods ----------------

bool RealtimeLoop::start(LoopFunc loop_func, int priority, bool rt_enable)
{
    loop_func_ = loop_func;
    running_ = true;

    pthread_attr_t attr;
    pthread_attr_init(&attr);

    if (pthread_attr_setschedpolicy(&attr, rt_enable ? SCHED_FIFO : SCHED_OTHER) != 0)
    {
        perror("pthread_attr_setschedpolicy");
        return false;
    }

    struct sched_param param{};
    param.sched_priority = priority;
    pthread_attr_setschedparam(&attr, &param);
    pthread_attr_setinheritsched(&attr, PTHREAD_EXPLICIT_SCHED);

    if (pthread_create(&thread_, &attr, &RealtimeLoop::thread_trampoline, this) != 0)
    {
        perror("pthread_create");
        return false;
    }

    pthread_attr_destroy(&attr);
    thread_created_ = true;

    return true;
}

void RealtimeLoop::stop()
{
    running_ = false;
    if (thread_created_)
    {
        pthread_join(thread_, nullptr);
        thread_created_ = false;
    }
}

double RealtimeLoop::cycle_sec() const
{
    return static_cast<double>(cycle_ns_) * 1e-9;
}

// ---------------- Private Methods ----------------

void *RealtimeLoop::thread_trampoline(void *arg)
{
    return static_cast<RealtimeLoop *>(arg)->loop();
}

void *RealtimeLoop::loop()
{
    if (!loop_func_)
        return nullptr;

    struct timespec ts, now, prev;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    prev = ts;
    add_timespec(&ts, cycle_ns_);

    int i = 0;
    while (running_)
    {
        clock_gettime(CLOCK_MONOTONIC, &now);
        if (timespec_to_sec(now) > timespec_to_sec(ts))
        {
            // Drop cycles, reset 'ts' to 'now' to avoid catching up
            ts = now;
            std::cerr << name_ << ": Cycle overrun at iteration " << i << std::endl;
        }

        // TO DO: expose dt to enable monitoring. Issue #1
        double dt = timespec_to_sec(now) - timespec_to_sec(prev);
        prev = now;

        loop_func_(i, dt);
        ++i;

        clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr);
        add_timespec(&ts, cycle_ns_);
    }
    return nullptr;
}

void RealtimeLoop::add_timespec(struct timespec *ts, long add_ns)
{
    ts->tv_nsec += add_ns;
    while (ts->tv_nsec >= 1000000000L)
    {
        ts->tv_nsec -= 1000000000L;
        ts->tv_sec++;
    }
}

double RealtimeLoop::timespec_to_sec(const struct timespec &t)
{
    return t.tv_sec + t.tv_nsec * 1e-9;
}
