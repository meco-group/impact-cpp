#include <gtest/gtest.h>
#include "onnx_nn_controller.hpp"
#include "shared_vector.hpp"

// The fixture (test/make_test_nn_controller_model_onnx.py) implements
//   e = yref - y; u = kp*e + x; x_next = x + ki*e
// with kp = ki = 1, so expected values are easy to hand-compute.
#ifndef NN_CONTROLLER_TEST_MODEL_ONNX_PATH
#error "NN_CONTROLLER_TEST_MODEL_ONNX_PATH must be defined by CMake (see test/CMakeLists.txt)"
#endif

// Expose compute_control()/read_measurement()/apply_zero_control() (all
// protected in Controller/OnnxNnController) and the internal state x_.
class TestOnnxNnController : public OnnxNnController
{
public:
    using OnnxNnController::OnnxNnController;

    bool do_compute() { return compute_control(); }
    void do_read_measurement() { read_measurement(); }
    void do_apply_zero_control() { apply_zero_control(); }
    std::vector<double> get_x() const { return x_; }
};

TEST(OnnxNnController, StateAndControlStartAtZeroAfterConstruction)
{
    SharedVector meas{0.0}, ctrl{0.0}, yref{5.0};
    TestOnnxNnController c(NN_CONTROLLER_TEST_MODEL_ONNX_PATH, meas, ctrl, yref, 1, 1, 1000000.0);

    // The constructor's warm-up compute_control() call is unconditionally
    // followed by resetting u_/x_ back to zero.
    EXPECT_DOUBLE_EQ(c.get_x()[0], 0.0);
    EXPECT_DOUBLE_EQ(c.u()[0], 0.0);
}

TEST(OnnxNnController, FirstCycle_UsesInitialZeroState)
{
    SharedVector meas{0.0}, ctrl{0.0}, yref{5.0};
    TestOnnxNnController c(NN_CONTROLLER_TEST_MODEL_ONNX_PATH, meas, ctrl, yref, 1, 1, 1000000.0);

    c.do_read_measurement();
    ASSERT_TRUE(c.do_compute());

    // e = 5 - 0 = 5; u = kp*e + x(=0) = 5; x_next = x(=0) + ki*e = 5
    EXPECT_DOUBLE_EQ(c.u()[0], 5.0);
    EXPECT_DOUBLE_EQ(c.get_x()[0], 5.0);
}

TEST(OnnxNnController, StateCarriesOverBetweenCycles)
{
    SharedVector meas{0.0}, ctrl{0.0}, yref{5.0};
    TestOnnxNnController c(NN_CONTROLLER_TEST_MODEL_ONNX_PATH, meas, ctrl, yref, 1, 1, 1000000.0);

    c.do_read_measurement();
    c.do_compute(); // x -> 5, u -> 5
    c.do_compute(); // e = 5 again; u = 5 + x(=5) = 10; x_next = 5 + 5 = 10

    EXPECT_DOUBLE_EQ(c.u()[0], 10.0);
    EXPECT_DOUBLE_EQ(c.get_x()[0], 10.0);
}

TEST(OnnxNnController, MeasurementFeedsBackIntoError)
{
    SharedVector meas{2.0}, ctrl{0.0}, yref{5.0};
    TestOnnxNnController c(NN_CONTROLLER_TEST_MODEL_ONNX_PATH, meas, ctrl, yref, 1, 1, 1000000.0);

    c.do_read_measurement();
    ASSERT_TRUE(c.do_compute());

    // e = 5 - 2 = 3; u = 3 + x(=0) = 3; x_next = 0 + 3 = 3
    EXPECT_DOUBLE_EQ(c.u()[0], 3.0);
    EXPECT_DOUBLE_EQ(c.get_x()[0], 3.0);
}

TEST(OnnxNnController, ApplyZeroControl_ResetsUAndState)
{
    SharedVector meas{0.0}, ctrl{0.0}, yref{5.0};
    TestOnnxNnController c(NN_CONTROLLER_TEST_MODEL_ONNX_PATH, meas, ctrl, yref, 1, 1, 1000000.0);

    c.do_read_measurement();
    c.do_compute();
    ASSERT_NE(c.u()[0], 0.0);
    ASSERT_NE(c.get_x()[0], 0.0);

    c.do_apply_zero_control();
    EXPECT_DOUBLE_EQ(c.u()[0], 0.0);
    EXPECT_DOUBLE_EQ(c.get_x()[0], 0.0);
}
