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

    // read_measurement() is protected in Controller; expose it so tests can
    // pull the current SharedVector contents into y_ before compute_control().
    void do_read_measurement() { read_measurement(); }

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

// -------------------------------------------------------
// Measurement vector larger than the controller consumes: only the leading
// ny_ctrl_ (= Dd_.cols()) channels of y_ should feed the control law; extra
// channels (e.g. torque, volt_q, volt_t) are carried along for logging only.
// -------------------------------------------------------
TEST(OutputFeedbackController, MeasurementLargerThanControllerInputs_ExtraChannelsIgnored)
{
    // Dd_.cols() == 2 (position, velocity); measurement vector has 5 channels.
    StateSpaceMatrices ss;
    ss.Ad = Eigen::MatrixXd::Zero(1, 1);
    ss.Bd = Eigen::MatrixXd::Zero(1, 2);
    ss.Cd = Eigen::MatrixXd::Zero(1, 1);
    ss.Dd = (Eigen::MatrixXd(1, 2) << 1.0, 1.0).finished();

    SharedVector meas{1.0, 2.0, 100.0, 200.0, 300.0}; // pos, vel, torque, volt_q, volt_t
    SharedVector ctrl{0.0};
    SharedVector yref{0.0, 0.0};
    TestOFB c(ss, meas, ctrl, yref, 1, 1000000.0);

    c.do_read_measurement();
    c.do_compute();
    // u = Dd*(yref - y) = 1*(0-1) + 1*(0-2) = -3, unaffected by the trailing channels
    EXPECT_DOUBLE_EQ(c.u()[0], -3.0);
}

// -------------------------------------------------------
// request_reset(): the state goes back to zero before the next computation,
// so that a controller which outlives a run does not carry what it
// accumulated into the next one.
// -------------------------------------------------------
TEST(OutputFeedbackController, RequestReset_ClearsState)
{
    SharedVector meas{0.0}, ctrl{0.0}, yref{1.0};
    TestOFB c(make_integrator_ss(), meas, ctrl, yref, 1, 1000000.0);

    for (int k = 0; k < 5; ++k)
        c.do_compute();
    EXPECT_DOUBLE_EQ(c.get_state()[0], 5.0);

    c.request_reset();
    c.do_compute();
    // The reset lands before the computation, which then integrates one step.
    EXPECT_DOUBLE_EQ(c.get_state()[0], 1.0);
}

TEST(OutputFeedbackController, RequestReset_ControlMatchesAFreshController)
{
    // A = I with C != 0: the integrated state shows up directly in u, so a
    // controller that was not reset answers differently from a fresh one.
    StateSpaceMatrices ss;
    ss.Ad = Eigen::MatrixXd::Identity(1, 1);
    ss.Bd = Eigen::MatrixXd::Identity(1, 1);
    ss.Cd = (Eigen::MatrixXd(1, 1) << 0.5).finished();
    ss.Dd = (Eigen::MatrixXd(1, 1) << 2.0).finished();

    SharedVector meas{0.0}, ctrl_a{0.0}, ctrl_b{0.0}, yref{1.0};
    TestOFB wound_up(ss, meas, ctrl_a, yref, 1, 1000000.0);
    TestOFB fresh(ss, meas, ctrl_b, yref, 1, 1000000.0);

    for (int k = 0; k < 10; ++k)
        wound_up.do_compute();
    const double wound_u = wound_up.u()[0];

    wound_up.request_reset();
    wound_up.do_compute();
    fresh.do_compute();

    EXPECT_NE(wound_u, fresh.u()[0]); // the wind-up had an effect to begin with
    EXPECT_DOUBLE_EQ(wound_up.u()[0], fresh.u()[0]);
}

TEST(OutputFeedbackController, RequestReset_IsOneShot)
{
    SharedVector meas{0.0}, ctrl{0.0}, yref{1.0};
    TestOFB c(make_integrator_ss(), meas, ctrl, yref, 1, 1000000.0);

    c.request_reset();
    c.do_compute();
    c.do_compute();
    c.do_compute();
    // Reset once, then three integration steps -- not a reset before each.
    EXPECT_DOUBLE_EQ(c.get_state()[0], 3.0);
}

TEST(OutputFeedbackController, NoResetRequested_StateKeepsIntegrating)
{
    SharedVector meas{0.0}, ctrl{0.0}, yref{1.0};
    TestOFB c(make_integrator_ss(), meas, ctrl, yref, 1, 1000000.0);

    for (int k = 0; k < 4; ++k)
        c.do_compute();
    EXPECT_DOUBLE_EQ(c.get_state()[0], 4.0);
}
