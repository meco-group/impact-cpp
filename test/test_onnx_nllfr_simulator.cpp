#include <gtest/gtest.h>
#include <algorithm>
#include <stdexcept>
#include "onnx_nllfr_simulator.hpp"
#include "shared_vector.hpp"

// The fixtures (test/make_test_nllfr_model_onnx.py) implement a scalar
// integrator: x_next = x + u [+ d], y = x_next, exported at dt=0.01s ==
// CYCLE_NS_SIM, matching the default sampling_time_ns so
// OnnxNLLFRSimulator::validate_model() doesn't reject them.
#ifndef NLLFR_TEST_MODEL_ONNX_PATH
#error "NLLFR_TEST_MODEL_ONNX_PATH must be defined by CMake (see test/CMakeLists.txt)"
#endif
#ifndef NLLFR_DISTURBANCE_TEST_MODEL_ONNX_PATH
#error "NLLFR_DISTURBANCE_TEST_MODEL_ONNX_PATH must be defined by CMake (see test/CMakeLists.txt)"
#endif

// Exposes simulate_dynamics() and the protected u_/y_ vectors so a single
// step can be driven directly, without depending on realtime-loop timing.
class TestOnnxNLLFR : public OnnxNLLFRSimulator
{
public:
    using OnnxNLLFRSimulator::OnnxNLLFRSimulator;

    void set_u(const std::vector<double> &u) { u_ = u; }
    void do_step() { simulate_dynamics(); }
    std::vector<double> get_y() const { return y_; }
};

TEST(OnnxNLLFRSimulator, StateStartsAtZero)
{
    SharedVector meas(1), ctrl(1);
    TestOnnxNLLFR sim(NLLFR_TEST_MODEL_ONNX_PATH, meas, ctrl, 1, 1, 1);

    EXPECT_DOUBLE_EQ(sim.x()[0], 0.0);
}

TEST(OnnxNLLFRSimulator, SingleStep_IntegratesControl)
{
    SharedVector meas(1), ctrl(1);
    TestOnnxNLLFR sim(NLLFR_TEST_MODEL_ONNX_PATH, meas, ctrl, 1, 1, 1);

    sim.set_u({2.0});
    sim.do_step();

    EXPECT_NEAR(sim.x()[0], 2.0, 1e-9);
    EXPECT_NEAR(sim.get_y()[0], 2.0, 1e-9);
}

TEST(OnnxNLLFRSimulator, StateAccumulatesAcrossSteps)
{
    SharedVector meas(1), ctrl(1);
    TestOnnxNLLFR sim(NLLFR_TEST_MODEL_ONNX_PATH, meas, ctrl, 1, 1, 1);

    sim.set_u({1.0});
    sim.do_step();
    sim.do_step();
    sim.do_step();

    EXPECT_NEAR(sim.x()[0], 3.0, 1e-9);
}

TEST(OnnxNLLFRSimulator, SetX0_OverridesState)
{
    SharedVector meas(1), ctrl(1);
    TestOnnxNLLFR sim(NLLFR_TEST_MODEL_ONNX_PATH, meas, ctrl, 1, 1, 1);

    std::vector<double> x0{5.0};
    sim.set_x0(x0);
    sim.set_u({2.0});
    sim.do_step();

    EXPECT_NEAR(sim.x()[0], 7.0, 1e-9);
}

TEST(OnnxNLLFRSimulator, SetX0_WrongSizeThrows)
{
    SharedVector meas(1), ctrl(1);
    TestOnnxNLLFR sim(NLLFR_TEST_MODEL_ONNX_PATH, meas, ctrl, 1, 1, 1);

    std::vector<double> bad_x0{1.0, 2.0};
    EXPECT_THROW(sim.set_x0(bad_x0), std::invalid_argument);
}

TEST(OnnxNLLFRSimulator, DisturbanceAddsToState)
{
    SharedVector meas(1), ctrl(1), dist(1);
    TestOnnxNLLFR sim(NLLFR_DISTURBANCE_TEST_MODEL_ONNX_PATH, meas, ctrl, dist, 1, 1, 1, 1);

    dist.write({4.0});
    sim.set_u({1.0});
    sim.do_step();

    // x_next = x(0) + u(1) + d(4) = 5
    EXPECT_NEAR(sim.x()[0], 5.0, 1e-9);
    EXPECT_NEAR(sim.get_y()[0], 5.0, 1e-9);
}
