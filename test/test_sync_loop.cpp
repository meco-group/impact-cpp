#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <string>
#include <thread>
#include <vector>

#include "io_base.hpp"
#include "output_feedback_controller.hpp"
#include "shared_vector.hpp"
#include "sync_loop.hpp"

// ---------------------------------------------------------------------
// Test doubles
// ---------------------------------------------------------------------

/// Records the global order in which every phase of every participant ran,
/// so the tests can assert the lockstep rather than just the end result.
struct PhaseTrace
{
    std::vector<std::string> events;
    void record(const std::string &who, const std::string &phase)
    {
        events.push_back(who + ":" + phase);
    }
};

/// Minimal IOBase: measurement is whatever was last pushed in, control is
/// whatever the controllers last wrote. Stands in for an EtherCAT bus.
class FakeIO : public IOBase
{
public:
    FakeIO(SharedVector &measurement_sv, SharedVector &control_sv, PhaseTrace &trace)
        : IOBase(measurement_sv, control_sv, 1000000), trace_(trace)
    {
    }

    void initialize() override {}

    double plant_output = 0.0;    ///< what the "hardware" currently measures
    double last_control = 0.0;    ///< last control the "hardware" received
    int acquires = 0;
    int dispatches = 0;
    bool finished = false;

protected:
    void IO_prep() override {}
    void read_measurement() override
    {
        y_[0] = plant_output;
        ++acquires;
        trace_.record("io", "acquire");
    }
    void write_control() override
    {
        last_control = u_[0];
        ++dispatches;
        trace_.record("io", "dispatch");
    }
    void finish() override { finished = true; }

private:
    PhaseTrace &trace_;
};

/// A controller that just copies the measurement to the control, and logs
/// which measurement value each phase saw.
class TracingController : public Controller
{
public:
    TracingController(const std::string &name, SharedVector &measurement_sv,
                      SharedVector &control_sv, double dt_ns, PhaseTrace &trace)
        : Controller(measurement_sv, control_sv, 1, dt_ns), name_(name), trace_(trace)
    {
    }

    void ctrl_sense(int k) override
    {
        Controller::ctrl_sense(k);
        trace_.record(name_, "sense");
        sensed.push_back(y_[0]);
    }
    void ctrl_compute(int k) override
    {
        Controller::ctrl_compute(k);
        trace_.record(name_, "compute");
    }
    void ctrl_actuate(int k) override
    {
        Controller::ctrl_actuate(k);
        trace_.record(name_, "actuate");
    }

    std::vector<double> sensed;

protected:
    bool compute_control() override
    {
        u_[0] = y_[0] * 2.0;
        return true;
    }

private:
    std::string name_;
    PhaseTrace &trace_;
};

class CountingTask : public SyncTask
{
public:
    void sense(int k) override { sense_ticks.push_back(k); }
    void compute(int k) override { compute_ticks.push_back(k); }
    void actuate(int k) override { actuate_ticks.push_back(k); }

    std::vector<int> sense_ticks, compute_ticks, actuate_ticks;
};

// ---------------------------------------------------------------------
// Phase ordering
// ---------------------------------------------------------------------

TEST(SyncLoop, AllControllersSenseBeforeAnyComputes)
{
    PhaseTrace trace;
    SharedVector m_a{0.0}, m_b{0.0}, u_a{0.0}, u_b{0.0};
    FakeIO io(m_a, u_a, trace);
    TracingController ca("a", m_a, u_a, 1e6, trace);
    TracingController cb("b", m_b, u_b, 1e6, trace);

    SyncLoop loop(1e6);
    loop.add(io).add(ca).add(cb);
    loop.tick_once(0);

    const std::vector<std::string> expected{
        "io:acquire",
        "a:sense", "b:sense",
        "a:compute", "b:compute",
        "a:actuate", "b:actuate",
        "io:dispatch"};
    EXPECT_EQ(trace.events, expected);
}

TEST(SyncLoop, ControlIsComputedFromTheSameTicksMeasurement)
{
    PhaseTrace trace;
    SharedVector measurement{0.0}, control{0.0};
    FakeIO io(measurement, control, trace);
    TracingController c("c", measurement, control, 1e6, trace);

    SyncLoop loop(1e6);
    loop.add(io).add(c);

    io.plant_output = 3.0;
    loop.tick_once(0);
    EXPECT_DOUBLE_EQ(c.sensed.at(0), 3.0);
    EXPECT_DOUBLE_EQ(io.last_control, 6.0); // no stale-measurement lag

    io.plant_output = 5.0;
    loop.tick_once(1);
    EXPECT_DOUBLE_EQ(c.sensed.at(1), 5.0);
    EXPECT_DOUBLE_EQ(io.last_control, 10.0);
}

TEST(SyncLoop, TaskOrderingLetsItSeedReferencesAndReadBackControls)
{
    PhaseTrace trace;
    SharedVector measurement{0.0}, control{0.0};
    FakeIO io(measurement, control, trace);
    CountingTask before, after;
    TracingController c("c", measurement, control, 1e6, trace);

    SyncLoop loop(1e6);
    loop.add(io).add(before).add(c).add(after);
    loop.tick_once(7);

    EXPECT_EQ(before.compute_ticks, std::vector<int>{7});
    EXPECT_EQ(after.actuate_ticks, std::vector<int>{7});
    // "before" runs its phase ahead of the controller, "after" behind it.
    const auto pos = [&](const std::string &e)
    { return std::find(trace.events.begin(), trace.events.end(), e) - trace.events.begin(); };
    EXPECT_LT(pos("c:sense"), pos("c:compute"));
    EXPECT_LT(pos("c:actuate"), pos("io:dispatch"));
}

// ---------------------------------------------------------------------
// Decimation
// ---------------------------------------------------------------------

TEST(SyncLoop, DecimatedParticipantRunsOnEveryNthTickFromOffset)
{
    CountingTask task;
    SyncLoop loop(1e6);
    loop.add(task, 3, 1);

    for (int k = 0; k < 10; ++k)
        loop.tick_once(k);

    const std::vector<int> expected{1, 4, 7};
    EXPECT_EQ(task.compute_ticks, expected);
}

TEST(SyncLoop, PlantRunsEveryTickEvenWhenControllerIsDecimated)
{
    PhaseTrace trace;
    SharedVector measurement{0.0}, control{0.0};
    FakeIO io(measurement, control, trace);
    TracingController c("c", measurement, control, 4e6, trace); // 4x the loop period

    SyncLoop loop(1e6);
    loop.add(io).add(c, 4);

    for (int k = 0; k < 8; ++k)
        loop.tick_once(k);

    EXPECT_EQ(io.acquires, 8);
    EXPECT_EQ(io.dispatches, 8);
    EXPECT_EQ(c.sensed.size(), 2u); // ticks 0 and 4
}

// ---------------------------------------------------------------------
// Guards
// ---------------------------------------------------------------------

TEST(SyncLoop, RejectsControllerWithMismatchedSamplingTime)
{
    SharedVector measurement{0.0}, control{0.0};
    StateSpaceMatrices ss{Eigen::MatrixXd::Zero(1, 1), Eigen::MatrixXd::Zero(1, 1),
                          Eigen::MatrixXd::Zero(1, 1), Eigen::MatrixXd::Identity(1, 1)};
    SharedVector yref{0.0};
    OutputFeedbackController c(ss, measurement, control, yref, 1, 2e6); // 2 ms

    SyncLoop loop(1e6); // 1 ms
    loop.add(c);
    EXPECT_FALSE(loop.start());
}

TEST(SyncLoop, AcceptsDecimatedControllerWithMatchingSamplingTime)
{
    SharedVector measurement{0.0}, control{0.0};
    StateSpaceMatrices ss{Eigen::MatrixXd::Zero(1, 1), Eigen::MatrixXd::Zero(1, 1),
                          Eigen::MatrixXd::Zero(1, 1), Eigen::MatrixXd::Identity(1, 1)};
    SharedVector yref{0.0};
    OutputFeedbackController c(ss, measurement, control, yref, 1, 2e6);

    SyncLoop loop(1e6);
    loop.add(c, 2); // 1 ms x 2 == the controller's 2 ms
    ASSERT_TRUE(loop.start());
    loop.stop();
}

TEST(SyncLoop, RefusesToStartWithNothingRegistered)
{
    SyncLoop loop(1e6);
    EXPECT_FALSE(loop.start());
}

TEST(SyncLoop, AttachedControllerRefusesToRunItsOwnThread)
{
    SharedVector measurement{0.0}, control{0.0};
    PhaseTrace trace;
    TracingController c("c", measurement, control, 1e6, trace);

    SyncLoop loop(1e6);
    loop.add(c);
    EXPECT_TRUE(c.loop_attached());

    c.run_ctrl_thread(); // must be ignored, not silently double-driven
    EXPECT_TRUE(c.sensed.empty());
}

// ---------------------------------------------------------------------
// Shutdown
// ---------------------------------------------------------------------

TEST(SyncLoop, StopZeroesControlsClocksThemOutAndShutsThePlantDown)
{
    PhaseTrace trace;
    SharedVector measurement{0.0}, control{0.0};
    FakeIO io(measurement, control, trace);
    TracingController c("c", measurement, control, 1e6, trace);

    SyncLoop loop(1e6);
    loop.add(io).add(c);

    io.plant_output = 4.0;
    ASSERT_TRUE(loop.start());
    while (loop.tick() < 3)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    loop.stop();

    // The asynchronous setup leaves the last non-zero control applied until
    // the IO thread is stopped in turn; owning the cycle lets us flush zeros.
    EXPECT_DOUBLE_EQ(io.last_control, 0.0);
    EXPECT_TRUE(io.finished);
}
