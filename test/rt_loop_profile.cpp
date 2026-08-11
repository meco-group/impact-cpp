#include "realtime_loop.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

struct ProfileResult
{
    double mean_ms;
    double stddev_ms;
    double min_ms;
    double max_ms;
    int overruns;
    int n;
};

static ProfileResult run_profile(long cycle_ns, int n_iters, bool rt_enable, int cpu_affinity)
{
    const int warmup = 10;
    const double nominal_ms = cycle_ns * 1e-6;
    const double overrun_thresh = nominal_ms * 1.5;

    std::vector<double> samples;
    samples.reserve(n_iters);
    std::atomic<bool> done{false};

    RealtimeLoop loop(cycle_ns);
    loop.start(
        [&](int i, double dt)
        {
            if (i >= warmup)
                samples.push_back(dt * 1e3);
            if ((int)samples.size() >= n_iters)
                done = true;
        },
        80, rt_enable, cpu_affinity);

    while (!done)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    loop.stop();

    double sum = 0.0;
    for (double v : samples)
        sum += v;
    double mean = sum / samples.size();

    double sq = 0.0;
    int overruns = 0;
    double mn = samples[0], mx = samples[0];
    for (double v : samples)
    {
        sq += (v - mean) * (v - mean);
        if (v > overrun_thresh)
            ++overruns;
        mn = std::min(mn, v);
        mx = std::max(mx, v);
    }

    return {mean, std::sqrt(sq / samples.size()), mn, mx, overruns, (int)samples.size()};
}

static void print_result(const std::string &label, double nominal_ms, const ProfileResult &r)
{
    std::cout << label << "\n";
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "  mean dt:  " << std::setw(7) << r.mean_ms << " ms"
              << "  (nominal: " << nominal_ms << " ms)\n";
    std::cout << "  jitter:   " << std::setw(7) << r.stddev_ms << " ms  (std dev)\n";
    std::cout << "  min dt:   " << std::setw(7) << r.min_ms << " ms\n";
    std::cout << "  max dt:   " << std::setw(7) << r.max_ms << " ms\n";
    std::cout << std::setprecision(2);
    std::cout << "  overruns: " << r.overruns
              << "  (" << 100.0 * r.overruns / r.n << "%)\n";
    std::cout << "\n";
}

int main(int argc, char **argv)
{
    long freq_hz = 1000;
    int n_iters = 2000;
    bool rt_enable = false;

    for (int i = 1; i < argc; ++i)
    {
        if (std::strcmp(argv[i], "--freq") == 0 && i + 1 < argc)
            freq_hz = std::stol(argv[++i]);
        else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc)
            n_iters = std::stoi(argv[++i]);
        else if (std::strcmp(argv[i], "--rt") == 0)
            rt_enable = true;
        else
        {
            std::cerr << "Usage: " << argv[0] << " [--freq HZ] [--iters N] [--rt]\n";
            return 1;
        }
    }

    long cycle_ns = 1'000'000'000L / freq_hz;
    double nominal_ms = cycle_ns * 1e-6;
    int rt_cpu = RealtimeLoop::pick_rt_cpu();

    std::cout << "RT loop profiler\n";
    std::cout << "  freq:    " << freq_hz << " Hz  (nominal dt: " << nominal_ms << " ms)\n";
    std::cout << "  iters:   " << n_iters << "\n";
    std::cout << "  rt sched:" << (rt_enable ? " yes (SCHED_FIFO)" : " no (SCHED_OTHER)") << "\n";
    std::cout << "  rt cpu:  " << rt_cpu << "\n\n";

    if (rt_enable)
        std::cout << "Note: SCHED_FIFO requires root.\n\n";

    auto r_no_pin = run_profile(cycle_ns, n_iters, rt_enable, -1);
    print_result("Without CPU pinning:", nominal_ms, r_no_pin);

    auto r_pinned = run_profile(cycle_ns, n_iters, rt_enable, rt_cpu);
    print_result("With CPU pinning (CPU " + std::to_string(rt_cpu) + "):", nominal_ms, r_pinned);

    std::cout << "Jitter improvement: "
              << std::fixed << std::setprecision(1)
              << (r_no_pin.stddev_ms / r_pinned.stddev_ms) << "x\n";

    return 0;
}
