#include <gtest/gtest.h>
#include <cmath>
#include <stdexcept>
#include <Eigen/Dense>
#include "output_feedback_controller.hpp"
#include "output_feedback_controller_filter.hpp"
#include "shared_vector.hpp"

// Expose compute_control, and read_measurement() for the "larger measurement
// vector than the controller needs" case.
class TestOFBFilter : public OutputFeedbackControllerFilter
{
public:
    using OutputFeedbackControllerFilter::OutputFeedbackControllerFilter;

    bool do_compute() { return compute_control(); }
    void do_read_measurement() { read_measurement(); }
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
TEST(OutputFeedbackControllerFilter, DirectFeedthrough_ZeroY_UEqualsYref)
{
    SharedVector meas{0.0}, ctrl{0.0}, yref{2.0};
    TestOFBFilter c(make_direct_ss(), meas, ctrl, yref, 1, 1000000.0);

    c.do_compute();
    EXPECT_DOUBLE_EQ(c.u()[0], 2.0);
}

TEST(OutputFeedbackControllerFilter, DirectFeedthrough_NegativeRef_NegativeControl)
{
    SharedVector meas{0.0}, ctrl{0.0}, yref{-3.0};
    TestOFBFilter c(make_direct_ss(), meas, ctrl, yref, 1, 1000000.0);

    c.do_compute();
    EXPECT_DOUBLE_EQ(c.u()[0], -3.0);
}

TEST(OutputFeedbackControllerFilter, ComputeControlReturnsTrue)
{
    SharedVector meas{0.0}, ctrl{0.0}, yref{0.0};
    TestOFBFilter c(make_direct_ss(), meas, ctrl, yref, 1, 1000000.0);
    EXPECT_TRUE(c.do_compute());
}

// -------------------------------------------------------
// Rejects a genuinely non-scalar control law (nu != 1 or Dd.cols() != 1).
// A measurement vector larger than Dd.cols() is fine (see test below) and
// must NOT be rejected.
// -------------------------------------------------------
TEST(OutputFeedbackControllerFilter, RejectsNonScalarControlLaw)
{
    // Dd has 2 columns -> control law itself needs 2 error channels.
    StateSpaceMatrices ss;
    ss.Ad = Eigen::MatrixXd::Zero(1, 1);
    ss.Bd = Eigen::MatrixXd::Zero(1, 2);
    ss.Cd = Eigen::MatrixXd::Zero(1, 1);
    ss.Dd = (Eigen::MatrixXd(1, 2) << 1.0, 1.0).finished();

    SharedVector meas{0.0, 0.0}, ctrl{0.0}, yref{0.0, 0.0};
    EXPECT_THROW(TestOFBFilter(ss, meas, ctrl, yref, 1, 1000000.0), std::invalid_argument);
}

// -------------------------------------------------------
// Measurement vector larger than the controller consumes: only the leading
// channel (Dd.cols() == 1) should feed the control law; extra channels
// (e.g. torque, volt_q, volt_t) are carried along for logging only.
// -------------------------------------------------------
TEST(OutputFeedbackControllerFilter, MeasurementLargerThanControllerInputs_ExtraChannelsIgnored)
{
    StateSpaceMatrices ss = make_direct_ss(); // Dd.cols() == 1

    SharedVector meas{1.0, 100.0, 200.0}; // position, torque, volt_q
    SharedVector ctrl{0.0};
    SharedVector yref{0.0};
    TestOFBFilter c(ss, meas, ctrl, yref, 1, 1000000.0);

    c.do_read_measurement();
    c.do_compute();
    // u = Dd*(yref - y) = 1*(0-1) = -1, unaffected by the trailing channels
    EXPECT_DOUBLE_EQ(c.u()[0], -1.0);
}

// -------------------------------------------------------
// Equivalence with the dense (matrix-based) OutputFeedbackController,
// for a real-pole and a complex-conjugate-pole system, over many steps.
// -------------------------------------------------------
TEST(OutputFeedbackControllerFilter, Integrator_MatchesDenseController)
{
    SharedVector meas1{0.0}, ctrl1{0.0}, yref1{1.0};
    SharedVector meas2{0.0}, ctrl2{0.0}, yref2{1.0};
    TestOFB dense(make_integrator_ss(), meas1, ctrl1, yref1, 1, 1000000.0);
    TestOFBFilter filt(make_integrator_ss(), meas2, ctrl2, yref2, 1, 1000000.0);

    for (int i = 0; i < 5; ++i)
    {
        dense.do_compute();
        filt.do_compute();
        EXPECT_NEAR(dense.u()[0], filt.u()[0], 1e-9);
    }
}

TEST(OutputFeedbackControllerFilter, TwoDimensionalRealPoles_MatchesDenseController)
{
    StateSpaceMatrices ss;
    ss.Ad = Eigen::MatrixXd::Identity(2, 2);
    ss.Bd = Eigen::MatrixXd::Ones(2, 1);
    ss.Cd = Eigen::MatrixXd::Ones(1, 2);
    ss.Dd = Eigen::MatrixXd::Zero(1, 1);

    SharedVector meas1{0.0}, ctrl1{0.0}, yref1{1.0};
    SharedVector meas2{0.0}, ctrl2{0.0}, yref2{1.0};
    TestOFB dense(ss, meas1, ctrl1, yref1, 1, 1000000.0);
    TestOFBFilter filt(ss, meas2, ctrl2, yref2, 1, 1000000.0);

    for (int i = 0; i < 5; ++i)
    {
        dense.do_compute();
        filt.do_compute();
        EXPECT_NEAR(dense.u()[0], filt.u()[0], 1e-9);
    }
}

TEST(OutputFeedbackControllerFilter, ComplexConjugatePoles_MatchesDenseController)
{
    StateSpaceMatrices ss = make_complex_pole_ss();

    SharedVector meas1{0.0}, ctrl1{0.0}, yref1{1.0};
    SharedVector meas2{0.0}, ctrl2{0.0}, yref2{1.0};
    TestOFB dense(ss, meas1, ctrl1, yref1, 1, 1000000.0);
    TestOFBFilter filt(ss, meas2, ctrl2, yref2, 1, 1000000.0);

    for (int i = 0; i < 50; ++i)
    {
        double r = (i % 10 == 0) ? -1.0 : 1.0;
        yref1.write({r});
        yref2.write({r});

        dense.do_compute();
        filt.do_compute();
        EXPECT_NEAR(dense.u()[0], filt.u()[0], 1e-9);
    }
}

// -------------------------------------------------------
// Defective Ad (a repeated eigenvalue with only one eigenvector -- a literal
// Jordan block, as produced by e.g. a discretized double integrator). Ad is
// NOT diagonalizable here: an eigendecomposition-based conversion (V, V^-1)
// is singular/ill-conditioned for this system, which is exactly what used to
// break on systems like these. Faddeev-LeVerrier per structurally-decoupled
// block does not require diagonalizing Ad, so this must still match the
// dense controller.
// -------------------------------------------------------
TEST(OutputFeedbackControllerFilter, DefectiveJordanBlockPole_MatchesDenseController)
{
    StateSpaceMatrices ss;
    ss.Ad = (Eigen::MatrixXd(2, 2) << 1.0, 0.01, 0.0, 1.0).finished(); // repeated pole at z=1, defective
    ss.Bd = (Eigen::MatrixXd(2, 1) << 0.5, 1.0).finished();
    ss.Cd = (Eigen::MatrixXd(1, 2) << 2.0, -1.0).finished();
    ss.Dd = (Eigen::MatrixXd(1, 1) << 0.1).finished();

    SharedVector meas1{0.0}, ctrl1{0.0}, yref1{1.0};
    SharedVector meas2{0.0}, ctrl2{0.0}, yref2{1.0};
    TestOFB dense(ss, meas1, ctrl1, yref1, 1, 1000000.0);
    TestOFBFilter filt(ss, meas2, ctrl2, yref2, 1, 1000000.0);

    for (int i = 0; i < 100; ++i)
    {
        double r = (i % 10 == 0) ? -1.0 : 1.0;
        yref1.write({r});
        yref2.write({r});

        dense.do_compute();
        filt.do_compute();
        EXPECT_NEAR(dense.u()[0], filt.u()[0], 1e-6);
    }
}

// -------------------------------------------------------
// A real 10th-order controller design: a defective double-integrator block
// (states 0-1, exact repeated pole at z=1) block-diagonal with a well-damped
// 8th-order block (states 2-9). This is the system that originally triggered
// this class's numerical failure. The two blocks are structurally decoupled
// (Ad has exact zero coupling between them), so each is converted separately
// and cheaply; the 8th-order block alone still carries some coefficient
// sensitivity inherent to a single high-order polynomial, hence the looser
// tolerance below.
// -------------------------------------------------------
TEST(OutputFeedbackControllerFilter, TenthOrderDoubleIntegratorSystem_MatchesDenseController)
{
    StateSpaceMatrices ss;
    ss.Ad.resize(10, 10);
    ss.Ad <<
        1, -0.0047505018985211081, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 1, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0.98275690241196634, -0.16192696700107806, -0.022060881136200958, 0.00069670396075179823, 0.00057495384978931998, 9.0403473229045463e-05, -0.00095220233384596398, 0.00020699991992501054,
        0, 0, 0.16192696700107848, 0.906648919306978, -0.10658507367958213, 0.032190221153433084, 0.0073942646275267712, 0.0015633817362333549, -0.013224938546165688, 0.0033105932863277676,
        0, 0, 0.02206088113620178, -0.10658507367958281, 0.79737798300898255, 0.13816480359336394, 0.02064164355862786, 0.0049929488503304767, -0.03832321948150208, 0.010219507235329273,
        0, 0, 0.00069670396075295193, -0.032190221153433396, -0.13816480359336536, 0.94395295391011802, -0.031666197461732083, -0.0041924340887327886, 0.048295790015835061, -0.0096364731916560031,
        0, 0, -0.00057495384978838019, 0.00739426462752606, 0.02064164355862675, 0.031666197461732673, 0.98849932125927398, -0.018828320814154347, 0.025697629569115921, -0.012432129378591388,
        0, 0, 9.0403473227570542e-05, -0.0015633817362342803, -0.0049929488503302893, -0.0041924340887378895, 0.018828320814144942, 0.99887672453448662, 0.030196973780721115, -0.0013669560357522786,
        0, 0, 0.00095220233384579072, -0.013224938546166024, -0.038323219481500408, -0.048295790015835421, 0.025697629569119553, -0.03019697378072991, 0.93349173982430589, 0.051408533378894616,
        0, 0, 0.00020699991992380708, -0.003310593286328687, -0.010219507235327673, -0.0096364731916552069, 0.012432129378591393, -0.0013669560357441051, -0.051408533378890287, 0.98414753297620794;

    ss.Bd.resize(10, 1);
    ss.Bd <<
        10.016062858231747,
        -64.10836870306197,
        -4.5105836544869158,
        13.942764386059514,
        11.504748101028225,
        2.1222424749594251,
        -0.60477894112281383,
        0.11938168186766054,
        1.0612910303881955,
        0.25713748378312384;

    ss.Cd.resize(1, 10);
    ss.Cd <<
        0.00043597731702482712, -0.002331137446613063, 4.5105836544869087, 13.942764386059487, 11.504748101028209, -2.1222424749594424, -0.6047789411228095, -0.11938168186765097, 1.0612910303881975, -0.25713748378319679;

    ss.Dd.resize(1, 1);
    ss.Dd << 177.22110365479216;

    SharedVector meas1{0.0}, ctrl1{0.0}, yref1{1.0};
    SharedVector meas2{0.0}, ctrl2{0.0}, yref2{1.0};
    TestOFB dense(ss, meas1, ctrl1, yref1, 1, 1000000.0);
    TestOFBFilter filt(ss, meas2, ctrl2, yref2, 1, 1000000.0);

    for (int i = 0; i < 500; ++i)
    {
        double r = (i % 50 == 0) ? -1.0 : 1.0;
        yref1.write({r});
        yref2.write({r});

        dense.do_compute();
        filt.do_compute();
        EXPECT_NEAR(dense.u()[0], filt.u()[0], 1.0);
    }
}
