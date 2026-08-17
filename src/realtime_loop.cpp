#include "realtime_loop.hpp"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <cstring>
#include <unistd.h>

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

bool RealtimeLoop::start(LoopFunc loop_func, int priority, bool rt_enable, int cpu_affinity,
                          size_t stack_size, size_t prefault_bytes)
{
    loop_func_ = loop_func;
    running_ = true;
    prefault_bytes_ = prefault_bytes; // stashed; consumed inside the new thread in loop()

    pthread_attr_t attr;
    pthread_attr_init(&attr);

    std::cout << name_ << ": Starting realtime loop with cycle time " << cycle_ns_ * 1e-6 << " ms, priority " << priority
              << ", rt_enable=" << (rt_enable ? "true" : "false")
              << ", cpu_affinity=" << cpu_affinity
              << std::endl;

    if (stack_size > 0)
    {
        if (pthread_attr_setstacksize(&attr, stack_size) != 0)
        {
            perror("pthread_attr_setstacksize");
            return false;
        }
        std::cout << name_ << ": explicit stack size = " << stack_size << " bytes\n";
    }

    if (pthread_attr_setschedpolicy(&attr, rt_enable ? SCHED_FIFO : SCHED_OTHER) != 0)
    {
        perror("pthread_attr_setschedpolicy");
        return false;
    }

    struct sched_param param{};
    param.sched_priority = priority;
    pthread_attr_setschedparam(&attr, &param);
    pthread_attr_setinheritsched(&attr, PTHREAD_EXPLICIT_SCHED);

    int rc = pthread_create(&thread_, &attr, &RealtimeLoop::thread_trampoline, this);
    if (rc != 0)
    {
        std::cerr << "pthread_create failed: " << strerror(rc) << std::endl;
        return false;
    }

    if (cpu_affinity >= 0)
    {
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        CPU_SET(cpu_affinity, &cpuset);
        if (pthread_setaffinity_np(thread_, sizeof(cpuset), &cpuset) != 0)
            perror("pthread_setaffinity_np");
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

void RealtimeLoop::prefault_stack(size_t bytes)
{
    pthread_attr_t attr;
    void *stack_addr = nullptr;
    size_t stack_size = 0;

    if (pthread_getattr_np(pthread_self(), &attr) != 0)
    {
        perror("pthread_getattr_np");
        return;
    }
    if (pthread_attr_getstack(&attr, &stack_addr, &stack_size) != 0)
    {
        perror("pthread_attr_getstack");
        pthread_attr_destroy(&attr);
        return;
    }
    pthread_attr_destroy(&attr);

    // bytes == 0 means "prefault the whole reserved stack" (the default).
    size_t to_touch = (bytes == 0 || bytes > stack_size) ? stack_size : bytes;

    // Leave a small margin near the top of the region (the high address,
    // closest to where this function's own frame lives) so we don't
    // clobber our own live locals while writing the pattern.
    constexpr size_t kGuardMargin = 4096;
    if (to_touch > kGuardMargin)
        to_touch -= kGuardMargin;

    // Stack grows downward from stack_addr + stack_size; stack_addr itself
    // is the lowest address of the region (furthest from current execution),
    // so touching upward from there is safe.
    volatile unsigned char *base = static_cast<volatile unsigned char *>(stack_addr);
    const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    for (size_t i = 0; i < to_touch; i += page)
        base[i] = 0;

    std::cout << "prefault_stack: touched " << to_touch << " of " << stack_size
              << " reserved bytes\n";
}

void *RealtimeLoop::loop()
{
    if (!loop_func_)
        return nullptr;

    prefault_stack(prefault_bytes_);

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

int RealtimeLoop::pick_rt_cpu()
{
    // Parse isolated CPUs once and cache.
    static std::vector<int> isolated = []()
    {
        std::vector<int> cpus;
        std::ifstream iso("/sys/devices/system/cpu/isolated");
        if (!iso.is_open())
            return cpus;
        std::string line;
        std::getline(iso, line);
        if (line.empty())
            return cpus;
        std::istringstream ss(line);
        std::string token;
        while (std::getline(ss, token, ','))
        {
            auto dash = token.find('-');
            if (dash != std::string::npos)
            {
                int lo = std::stoi(token.substr(0, dash));
                int hi = std::stoi(token.substr(dash + 1));
                for (int i = lo; i <= hi; ++i)
                    cpus.push_back(i);
            }
            else
            {
                cpus.push_back(std::stoi(token));
            }
        }
        return cpus;
    }();

    static std::atomic<int> next{0};
    int idx = next.fetch_add(1);

    if (!isolated.empty())
    {
        int cpu = isolated[idx % (int)isolated.size()];
        std::cout << "RealtimeLoop: pinning to isolated CPU " << cpu << "\n";
        return cpu;
    }

    // Fall back: distribute across the last online CPUs.
    int ncpus = (int)sysconf(_SC_NPROCESSORS_ONLN);
    int cpu = std::max(0, ncpus - 1 - idx);
    std::cout << "RealtimeLoop: no isolated CPUs, pinning to CPU " << cpu << "\n";
    return cpu;
}