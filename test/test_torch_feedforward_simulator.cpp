#include <gtest/gtest.h>
#include <thread>
#include <chrono>
#include "torch_feedforward_simulator.hpp"

// The .pt fixtures are generated at build time by
// test/make_test_feedforward_model.py (see test/CMakeLists.txt) -- CMake
// hands us their paths as these two macros rather than us hardcoding a
// path that would break the moment the build directory moves.
#ifndef FEEDFORWARD_TEST_MODEL_F64_PATH
#error "FEEDFORWARD_TEST_MODEL_F64_PATH must be defined by CMake (see test/CMakeLists.txt)"
#endif
#ifndef FEEDFORWARD_TEST_MODEL_F32_PATH
#error "FEEDFORWARD_TEST_MODEL_F32_PATH must be defined by CMake (see test/CMakeLists.txt)"
#endif

namespace
{
    // Must match the --nu/--ny/--dt/--dtype the fixtures were generated
    // with in test/CMakeLists.txt: y = kGain * u (see
    // make_test_feedforward_model.py), applied fresh every cycle since the
    // model has no internal state.
    constexpr double kGainF64 = 0.1; // FEEDFORWARD_TEST_MODEL_F64_PATH: nu=ny=1
    constexpr double kGainF32 = 0.5; // FEEDFORWARD_TEST_MODEL_F32_PATH: nu=ny=2
}

// ---------------------------------------------------------------------
// float64, single-SharedVector-per-signal constructor overload
// ---------------------------------------------------------------------

TEST(TorchFeedforwardSimulator, ControlIsReadable)
{
    SharedVector meas(1), ctrl(1);
    TorchFeedforwardSimulator sim(FEEDFORWARD_TEST_MODEL_F64_PATH, meas, ctrl, 1, 1);

    ctrl.write({42.0});
    sim.run_sim_thread(false);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    sim.stop();

    EXPECT_DOUBLE_EQ(sim.u()[0], 42.0);
}

TEST(TorchFeedforwardSimulator, ForwardAppliesLinearGain)
{
    SharedVector meas(1), ctrl(1);
    TorchFeedforwardSimulator sim(FEEDFORWARD_TEST_MODEL_F64_PATH, meas, ctrl, 1, 1);

    ctrl.write({2.0});
    sim.run_sim_thread(false);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    sim.stop();

    // Exercises the base class's default simulate_dynamics():
    // y = forward(u), i.e. exactly the fixture's linear gain.
    EXPECT_NEAR(meas.read()[0], kGainF64 * 2.0, 1e-9);
}

TEST(TorchFeedforwardSimulator, StatelessOutputTracksLatestControl)
{
    SharedVector meas(1), ctrl(1);
    TorchFeedforwardSimulator sim(FEEDFORWARD_TEST_MODEL_F64_PATH, meas, ctrl, 1, 1);

    ctrl.write({1.0});
    sim.run_sim_thread(false);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));

    ctrl.write({5.0});
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    sim.stop();

    // Unlike TorchNLLFRSimulator, a plain feedforward model carries no
    // state between cycles: y should track whatever u is *right now*,
    // not accumulate or lag behind it.
    EXPECT_NEAR(meas.read()[0], kGainF64 * 5.0, 1e-9);
}

// ---------------------------------------------------------------------
// float32, multi-SharedVector constructor overload (nu=ny=2, split
// across two length-1 SharedVectors each -- see DualMotorDrivetrainIO-
// style wiring described in torch_nn_simulator_base.hpp)
// ---------------------------------------------------------------------

TEST(TorchFeedforwardSimulator, Float32MultiSharedVectorConcatenatesAndSplits)
{
    SharedVector meas_a(1), meas_b(1), ctrl_a(1), ctrl_b(1);
    std::vector<SharedVector *> meas_svs{&meas_a, &meas_b};
    std::vector<SharedVector *> ctrl_svs{&ctrl_a, &ctrl_b};

    TorchFeedforwardSimulator sim(FEEDFORWARD_TEST_MODEL_F32_PATH,
                                  meas_svs, ctrl_svs,
                                  2, 2,
                                  CYCLE_NS_SIM, torch::kFloat32);

    ctrl_a.write({1.0});
    ctrl_b.write({3.0});
    sim.run_sim_thread(false);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    sim.stop();

    // Control is concatenated in order [ctrl_a, ctrl_b] -> u = [1, 3];
    // the diagonal-gain fixture gives y = kGainF32 * u, split back out
    // in the same order.
    EXPECT_NEAR(meas_a.read()[0], kGainF32 * 1.0, 1e-6);
    EXPECT_NEAR(meas_b.read()[0], kGainF32 * 3.0, 1e-6);
}