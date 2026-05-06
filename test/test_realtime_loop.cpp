#include <gtest/gtest.h>
#include <atomic>
#include <chrono>
#include <thread>
#include "realtime_loop.hpp"

TEST(RealtimeLoop, CycleSecReturnsCorrectValue)
{
    RealtimeLoop loop(10000000); // 10 ms
    EXPECT_DOUBLE_EQ(loop.cycle_sec(), 0.01);
}

TEST(RealtimeLoop, CycleSecOneMs)
{
    RealtimeLoop loop(1000000); // 1 ms
    EXPECT_DOUBLE_EQ(loop.cycle_sec(), 0.001);
}

TEST(RealtimeLoop, StartAndStopDoesNotHang)
{
    RealtimeLoop loop(10000000);
    loop.start([](int, double) {}, 80, false);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    loop.stop(); // must return without hanging
}

TEST(RealtimeLoop, LoopFunctionIsInvoked)
{
    std::atomic<int> counter{0};
    RealtimeLoop loop(10000000); // 10 ms period

    loop.start([&](int, double)
               { counter++; }, 80, false);
    std::this_thread::sleep_for(std::chrono::milliseconds(120));
    loop.stop();

    // Expect roughly 12 iterations; allow wide margin for scheduling jitter
    EXPECT_GE(counter.load(), 5);
    EXPECT_LE(counter.load(), 25);
}

TEST(RealtimeLoop, IterationCounterIncreases)
{
    std::atomic<int> last_iter{-1};
    RealtimeLoop loop(10000000);

    loop.start([&](int i, double)
               { last_iter = i; }, 80, false);
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
    loop.stop();

    EXPECT_GT(last_iter.load(), 0);
}

TEST(RealtimeLoop, DtArgIsApproximatelyCycleSec)
{
    double recorded_dt = -1.0;
    RealtimeLoop loop(10000000);

    loop.start([&](int i, double dt)
               {
        if (i == 2) recorded_dt = dt; }, 80, false);
    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    loop.stop();

    // dt passed to the loop function should be close to the nominal period
    ASSERT_GT(recorded_dt, 0.0);
    EXPECT_NEAR(recorded_dt, 0.01, 0.005);
}
