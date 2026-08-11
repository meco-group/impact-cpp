#include <gtest/gtest.h>
#include <cmath>
#include <Eigen/Dense>
#include "output_feedback_controller.hpp"
#include "output_feedback_controller_modal.hpp"
#include "shared_vector.hpp"

// Expose compute_control, and the reconstructed state x_
class TestOFBModal : public OutputFeedbackControllerModal
{
public:
    using OutputFeedbackControllerModal::OutputFeedbackControllerModal;

    bool do_compute() { return compute_control(); }
};

class TestOFB : public OutputFeedbackController
{
public:
    using OutputFeedbackController::OutputFeedbackController;

    bool do_compute() { return compute_control(); }
};

// -------------------------------------------------------
// Helpers to build state-space matrices
// -------------------------------------------------------
static StateSpaceMatrices make_direct_ss()
{
    // A=0, B=0, C=0, D=I  ->  u = yref - y  (pure direct feedthrough, states don't evolve)
    return {Eigen::MatrixXd::Zero(1, 1),
            Eigen::MatrixXd::Zero(1, 1),
            Eigen::MatrixXd::Zero(1, 1),
            Eigen::MatrixXd::Identity(1, 1)};
}

static StateSpaceMatrices make_integrator_ss()
{
    // A=I, B=I, C=0, D=0  ->  x[k+1] = x[k] + (yref - y); u = 0
    return {Eigen::MatrixXd::Identity(1, 1),
            Eigen::MatrixXd::Identity(1, 1),
            Eigen::MatrixXd::Zero(1, 1),
            Eigen::MatrixXd::Zero(1, 1)};
}

// A PI+lead-like second order system with complex-conjugate poles.
static StateSpaceMatrices make_complex_pole_ss()
{
    double theta = 0.3, r = 0.9;
    StateSpaceMatrices ss;
    ss.Ad = (Eigen::MatrixXd(2, 2) << r * std::cos(theta), -r * std::sin(theta),
             r * std::sin(theta), r * std::cos(theta))
                .finished();
    ss.Bd = (Eigen::MatrixXd(2, 1) << 1.0, 0.5).finished();
    ss.Cd = (Eigen::MatrixXd(1, 2) << 1.0, -1.0).finished();
    ss.Dd = (Eigen::MatrixXd(1, 1) << 0.3).finished();
    return ss;
}

// -------------------------------------------------------
// Direct feedthrough: u = D*(yref - y) = yref - y
// -------------------------------------------------------
TEST(OutputFeedbackControllerModal, DirectFeedthrough_ZeroY_UEqualsYref)
{
    SharedVector meas{0.0}, ctrl{0.0}, yref{2.0};
    TestOFBModal c(make_direct_ss(), meas, ctrl, yref, 1, 1000000.0);

    c.do_compute();
    EXPECT_DOUBLE_EQ(c.u()[0], 2.0);
}

TEST(OutputFeedbackControllerModal, DirectFeedthrough_NegativeRef_NegativeControl)
{
    SharedVector meas{0.0}, ctrl{0.0}, yref{-3.0};
    TestOFBModal c(make_direct_ss(), meas, ctrl, yref, 1, 1000000.0);

    c.do_compute();
    EXPECT_DOUBLE_EQ(c.u()[0], -3.0);
}

// -------------------------------------------------------
// Integrator controller: real single pole at 1, u = 0
// -------------------------------------------------------
TEST(OutputFeedbackControllerModal, Integrator_MatchesDenseController)
{
    SharedVector meas1{0.0}, ctrl1{0.0}, yref1{1.0};
    SharedVector meas2{0.0}, ctrl2{0.0}, yref2{1.0};
    TestOFB dense(make_integrator_ss(), meas1, ctrl1, yref1, 1, 1000000.0);
    TestOFBModal modal(make_integrator_ss(), meas2, ctrl2, yref2, 1, 1000000.0);

    for (int i = 0; i < 5; ++i)
    {
        dense.do_compute();
        modal.do_compute();
        EXPECT_NEAR(dense.u()[0], modal.u()[0], 1e-9);
    }
}

TEST(OutputFeedbackControllerModal, ComputeControlReturnsTrue)
{
    SharedVector meas{0.0}, ctrl{0.0}, yref{0.0};
    TestOFBModal c(make_direct_ss(), meas, ctrl, yref, 1, 1000000.0);
    EXPECT_TRUE(c.do_compute());
}

// -------------------------------------------------------
// Equivalence with the dense (matrix-based) OutputFeedbackController,
// for both a real-pole and a complex-conjugate-pole system, over many steps.
// -------------------------------------------------------
TEST(OutputFeedbackControllerModal, TwoDimensionalRealPoles_MatchesDenseController)
{
    StateSpaceMatrices ss;
    ss.Ad = Eigen::MatrixXd::Identity(2, 2);
    ss.Bd = Eigen::MatrixXd::Ones(2, 1);
    ss.Cd = Eigen::MatrixXd::Ones(1, 2);
    ss.Dd = Eigen::MatrixXd::Zero(1, 1);

    SharedVector meas1{0.0}, ctrl1{0.0}, yref1{1.0};
    SharedVector meas2{0.0}, ctrl2{0.0}, yref2{1.0};
    TestOFB dense(ss, meas1, ctrl1, yref1, 1, 1000000.0);
    TestOFBModal modal(ss, meas2, ctrl2, yref2, 1, 1000000.0);

    for (int i = 0; i < 5; ++i)
    {
        dense.do_compute();
        modal.do_compute();
        EXPECT_NEAR(dense.u()[0], modal.u()[0], 1e-9);
    }
}

TEST(OutputFeedbackControllerModal, ComplexConjugatePoles_MatchesDenseController)
{
    StateSpaceMatrices ss = make_complex_pole_ss();

    SharedVector meas1{0.0}, ctrl1{0.0}, yref1{1.0};
    SharedVector meas2{0.0}, ctrl2{0.0}, yref2{1.0};
    TestOFB dense(ss, meas1, ctrl1, yref1, 1, 1000000.0);
    TestOFBModal modal(ss, meas2, ctrl2, yref2, 1, 1000000.0);

    for (int i = 0; i < 50; ++i)
    {
        // Vary the reference to exercise both modes' state evolution.
        double r = (i % 10 == 0) ? -1.0 : 1.0;
        yref1.write({r});
        yref2.write({r});

        dense.do_compute();
        modal.do_compute();
        EXPECT_NEAR(dense.u()[0], modal.u()[0], 1e-9);
    }
}
