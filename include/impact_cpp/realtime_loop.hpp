#pragma once
#include <pthread.h>
#include <sched.h>
#include <atomic>
#include <functional>
#include <ctime>
#include <iostream>
#include <string>

class RealtimeLoop
{
public:
    using LoopFunc = std::function<void(int iteration, double dt)>;

    RealtimeLoop();
    explicit RealtimeLoop(long cycle_ns, const std::string name = "RealtimeLoop");
    ~RealtimeLoop();

    bool start(LoopFunc loop_func, int priority = 80, bool rt_enable = false, int cpu_affinity = -1);
    void stop();
    double cycle_sec() const;

    static int pick_rt_cpu();

private:
    std::string name_;
    pthread_t thread_;
    bool thread_created_;
    long cycle_ns_;
    std::atomic<bool> running_;
    LoopFunc loop_func_;

    static void *thread_trampoline(void *arg);
    void *loop();

    static void add_timespec(struct timespec *ts, long add_ns);
    static double timespec_to_sec(const struct timespec &t);
};