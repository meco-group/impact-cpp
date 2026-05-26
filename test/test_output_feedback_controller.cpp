#include <gtest/gtest.h>
#include <Eigen/Dense>
#include "output_feedback_controller.hpp"
#include "shared_vector.hpp"

// Expose compute_control, and the internal state vector x_
class TestOFB : public OutputFeedbackController
{
public:
    using OutputFeedbackController::OutputFeedbackController;

    bool do_compute() { return compute_control(); }

    // x_ is protected in OutputFeedbackController; expose it
    std::vector<double> get_state() const { return x_; }
};

// -------------------------------------------------------
// Helpers to build state-space matrices
// -------------------------------------------------------
static StateSpaceMatrices make_direct_ss()
{
    // A=0, B=0, C=0, D=I  →  u = yref - y  (pure direct feedthrough, states don't evolve)
    return {Eigen::MatrixXd::Zero(1, 1),
            Eigen::MatrixXd::Zero(1, 1),
            Eigen::MatrixXd::Zero(1, 1),
            Eigen::MatrixXd::Identity(1, 1)};
}

static StateSpaceMatrices make_integrator_ss()
{
    // A=I, B=I, C=0, D=0  →  x[k+1] = x[k] + (yref - y); u = 0
    return {Eigen::MatrixXd::Identity(1, 1),
            Eigen::MatrixXd::Identity(1, 1),
            Eigen::MatrixXd::Zero(1, 1),
            Eigen::MatrixXd::Zero(1, 1)};
}

// -------------------------------------------------------
// Direct feedthrough: u = D*(yref - y) = yref - y
// y_ is zero-initialised in Controller, so first call uses y_=0
// -------------------------------------------------------
TEST(OutputFeedbackController, DirectFeedthrough_ZeroY_UEqualsYref)
{
    SharedVector meas{0.0}, ctrl{0.0}, yref{2.0};
    TestOFB c(make_direct_ss(), meas, ctrl, yref, 1, 1000000.0);

    c.do_compute();
    // u = Dd*(yref - y_) = 1*(2 - 0) = 2
    EXPECT_DOUBLE_EQ(c.u()[0], 2.0);
}

TEST(OutputFeedbackController, DirectFeedthrough_ZeroError_ZeroControl)
{
    SharedVector meas{0.0}, ctrl{0.0}, yref{0.0};
    TestOFB c(make_direct_ss(), meas, ctrl, yref, 1, 1000000.0);

    c.do_compute();
    EXPECT_DOUBLE_EQ(c.u()[0], 0.0);
}

TEST(OutputFeedbackController, DirectFeedthrough_NegativeRef_NegativeControl)
{
    SharedVector meas{0.0}, ctrl{0.0}, yref{-3.0};
    TestOFB c(make_direct_ss(), meas, ctrl, yref, 1, 1000000.0);

    c.do_compute();
    EXPECT_DOUBLE_EQ(c.u()[0], -3.0);
}

// -------------------------------------------------------
// Integrator controller: x accumulates error, u = 0
// -------------------------------------------------------
TEST(OutputFeedbackController, Integrator_StateAccumulates)
{
    SharedVector meas{0.0}, ctrl{0.0}, yref{1.0};
    TestOFB c(make_integrator_ss(), meas, ctrl, yref, 1, 1000000.0);

    EXPECT_DOUBLE_EQ(c.get_state()[0], 0.0);

    c.do_compute(); // x[1] = I*x[0] + I*(yref - y_) = 0 + (1-0) = 1
    EXPECT_DOUBLE_EQ(c.get_state()[0], 1.0);

    c.do_compute(); // x[2] = I*x[1] + I*(1 - 0) = 1 + 1 = 2
    EXPECT_DOUBLE_EQ(c.get_state()[0], 2.0);
}

// -------------------------------------------------------
// Returns true (success)
// -------------------------------------------------------
TEST(OutputFeedbackController, ComputeControlReturnsTrue)
{
    SharedVector meas{0.0}, ctrl{0.0}, yref{0.0};
    TestOFB c(make_direct_ss(), meas, ctrl, yref, 1, 1000000.0);
    EXPECT_TRUE(c.do_compute());
}

// -------------------------------------------------------
// Proportional + derivative (PI-like) with 2D state
// -------------------------------------------------------
TEST(OutputFeedbackController, TwoDimensionalState)
{
    // Ad = I_2, Bd = I_2, Cd = [1 1], Dd = [1]
    // ny=1, nu=1, nx=2
    StateSpaceMatrices ss;
    ss.Ad = Eigen::MatrixXd::Identity(2, 2);
    ss.Bd = Eigen::MatrixXd::Ones(2, 1);
    ss.Cd = Eigen::MatrixXd::Ones(1, 2); // sum of states → output
    ss.Dd = Eigen::MatrixXd::Zero(1, 1);

    SharedVector meas{0.0}, ctrl{0.0}, yref{1.0};
    TestOFB c(ss, meas, ctrl, yref, 1, 1000000.0);

    // Step 1: x=[0,0], u = Cd*x + Dd*e = 1*[0+0] = 0
    c.do_compute();
    EXPECT_DOUBLE_EQ(c.u()[0], 0.0);
    // x[1] = I*[0,0] + I*(1-0) = [1, 1]
    EXPECT_DOUBLE_EQ(c.get_state()[0], 1.0);
    EXPECT_DOUBLE_EQ(c.get_state()[1], 1.0);

    // Step 2: u = Cd*[1,1] + 0 = 2
    c.do_compute();
    EXPECT_DOUBLE_EQ(c.u()[0], 2.0);
}
