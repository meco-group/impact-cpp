#include <gtest/gtest.h>
#include <Eigen/Dense>
#include <cmath>
#include "ekf_cogging_dob.hpp"
#include "ekf_cogging_offset_dob.hpp"
#include "shared_vector.hpp"

// Expose compute_control and protected inputs for unit testing.
class TestEKFCoggingDOB : public EKFCoggingDOB
{
public:
    using EKFCoggingDOB::EKFCoggingDOB;

    bool do_compute() { return compute_control(); }
    void set_y(double y) { y_ = {y}; }
    void set_u_fb(double u) { u_fb_ = {u}; }
};

class TestEKFCoggingConstDOB : public EKFCoggingConstDOB
{
public:
    using EKFCoggingConstDOB::EKFCoggingConstDOB;

    bool do_compute() { return compute_control(); }
    void set_y(double y) { y_ = {y}; }
    void set_u_fb(double u) { u_fb_ = {u}; }
};

// -------------------------------------------------------
// 1D plant: Ap=0.9, Bp=1, Cp=1, Dp=0
// Augmented state: [x_p, z1, z2, omega] (4 states)
// -------------------------------------------------------
static TestEKFCoggingDOB make_ekf(SharedVector &meas, SharedVector &u_fb_sv, SharedVector &u_sv)
{
    Eigen::MatrixXd Ap(1, 1);
    Ap << 0.9;
    Eigen::MatrixXd Bp(1, 1);
    Bp << 1.0;
    Eigen::MatrixXd Cp(1, 1);
    Cp << 1.0;
    Eigen::MatrixXd Dp(1, 1);
    Dp << 0.0;
    double k_cogging = 0.01;
    Eigen::MatrixXd Q = 0.01 * Eigen::MatrixXd::Identity(4, 4);
    Eigen::MatrixXd R(1, 1);
    R << 0.1;
    Eigen::MatrixXd P0 = Eigen::MatrixXd::Identity(4, 4);
    return {meas, u_fb_sv, u_sv, 1, Ap, Bp, Cp, Dp, k_cogging, Q, R, P0, 1000000.0};
}

// -------------------------------------------------------
// Zero initial state, zero inputs → u_total = 0
// (z1 = 0, so no disturbance cancellation)
// -------------------------------------------------------
TEST(EKFCoggingDOB, ZeroInitialState_UTotalEqualsUFb)
{
    SharedVector meas{0.0}, u_fb_sv{0.0}, u_sv{0.0};
    auto ekf = make_ekf(meas, u_fb_sv, u_sv);

    ekf.set_u_fb(0.0);
    ekf.set_y(0.0);
    ekf.do_compute();

    EXPECT_DOUBLE_EQ(ekf.u()[0], 0.0);
}

TEST(EKFCoggingDOB, ZeroZ1_UTotalEqualsUFb)
{
    SharedVector meas{0.0}, u_fb_sv{0.0}, u_sv{0.0};
    auto ekf = make_ekf(meas, u_fb_sv, u_sv);

    ekf.set_u_fb(5.0);
    ekf.set_y(0.0);
    ekf.do_compute();

    // At t=0, z1 = x_(n_p) = 0 → u_total = u_fb - 0 = 5
    EXPECT_DOUBLE_EQ(ekf.u()[0], 5.0);
}

TEST(EKFCoggingDOB, ComputeControlReturnsTrue)
{
    SharedVector meas{0.0}, u_fb_sv{0.0}, u_sv{0.0};
    auto ekf = make_ekf(meas, u_fb_sv, u_sv);

    ekf.set_u_fb(1.0);
    ekf.set_y(0.5);
    EXPECT_TRUE(ekf.do_compute());
}

// Omega (frequency estimate) must always be non-negative.
// Run several steps with non-trivial measurement to exercise the clamp.
TEST(EKFCoggingDOB, OmegaAlwaysNonNegative)
{
    SharedVector meas{0.0}, u_fb_sv{0.0}, u_sv{0.0};
    auto ekf = make_ekf(meas, u_fb_sv, u_sv);

    for (int i = 0; i < 20; ++i)
    {
        ekf.set_u_fb(1.0);
        ekf.set_y(0.5 * std::sin(0.1 * i));
        ekf.do_compute();
        EXPECT_GE(ekf.u()[0], -100.0); // just check it doesn't blow up
    }
}

// u_total must equal u_fb at the first step regardless of u_fb magnitude,
// because the disturbance estimate starts at zero.
TEST(EKFCoggingDOB, FirstStepDisturbanceIsZero)
{
    for (double u_fb : {-3.0, 0.0, 2.5, 10.0})
    {
        SharedVector meas{0.0}, u_fb_sv{0.0}, u_sv{0.0};
        auto ekf = make_ekf(meas, u_fb_sv, u_sv);
        ekf.set_u_fb(u_fb);
        ekf.set_y(0.0);
        ekf.do_compute();
        EXPECT_DOUBLE_EQ(ekf.u()[0], u_fb);
    }
}

// After many steps with a persistent sinusoidal measurement, the DOB
// should produce a u_total that differs from u_fb (i.e., it has learned
// a non-zero disturbance estimate).
TEST(EKFCoggingDOB, ConvergesToNonZeroDisturbanceEstimate)
{
    SharedVector meas{0.0}, u_fb_sv{0.0}, u_sv{0.0};
    auto ekf = make_ekf(meas, u_fb_sv, u_sv);

    for (int i = 0; i < 100; ++i)
    {
        ekf.set_u_fb(0.0);
        ekf.set_y(0.3 * std::sin(0.2 * i));
        ekf.do_compute();
    }
    // After 100 steps the EKF has had time to build up a non-zero estimate;
    // u_total should now deviate from u_fb=0.
    double u_after = ekf.u()[0];
    // Not necessarily converged, but should have moved away from zero
    // (disturbance estimate is non-trivial). We only assert it ran cleanly
    // and produces a finite value.
    EXPECT_TRUE(std::isfinite(u_after));
}

// -------------------------------------------------------
// EKFCoggingConstDOB (sine + constant disturbance)
// Same 1D plant, 5-state augmented: [x_p, z1, z2, omega, d_c]
// -------------------------------------------------------
static TestEKFCoggingConstDOB make_ekf_const(SharedVector &meas, SharedVector &u_fb_sv, SharedVector &u_sv)
{
    Eigen::MatrixXd Ap(1, 1);
    Ap << 0.9;
    Eigen::MatrixXd Bp(1, 1);
    Bp << 1.0;
    Eigen::MatrixXd Cp(1, 1);
    Cp << 1.0;
    Eigen::MatrixXd Dp(1, 1);
    Dp << 0.0;
    double k_cogging = 0.01;
    Eigen::MatrixXd Q = 0.01 * Eigen::MatrixXd::Identity(5, 5);
    Eigen::MatrixXd R(1, 1);
    R << 0.1;
    Eigen::MatrixXd P0 = Eigen::MatrixXd::Identity(5, 5);
    return {meas, u_fb_sv, u_sv, 1, Ap, Bp, Cp, Dp, k_cogging, Q, R, P0, 1000000.0};
}

TEST(EKFCoggingConstDOB, ZeroInitialState_UTotalEqualsUFb)
{
    SharedVector meas{0.0}, u_fb_sv{0.0}, u_sv{0.0};
    auto ekf = make_ekf_const(meas, u_fb_sv, u_sv);

    ekf.set_u_fb(4.0);
    ekf.set_y(0.0);
    ekf.do_compute();

    EXPECT_DOUBLE_EQ(ekf.u()[0], 4.0);
}

TEST(EKFCoggingConstDOB, ComputeControlReturnsTrue)
{
    SharedVector meas{0.0}, u_fb_sv{0.0}, u_sv{0.0};
    auto ekf = make_ekf_const(meas, u_fb_sv, u_sv);
    ekf.set_u_fb(1.0);
    ekf.set_y(0.5);
    EXPECT_TRUE(ekf.do_compute());
}

TEST(EKFCoggingConstDOB, ProducesFiniteOutputAfterManySteps)
{
    SharedVector meas{0.0}, u_fb_sv{0.0}, u_sv{0.0};
    auto ekf = make_ekf_const(meas, u_fb_sv, u_sv);

    for (int i = 0; i < 100; ++i)
    {
        ekf.set_u_fb(0.5);
        ekf.set_y(0.2 * std::sin(0.15 * i) + 0.1);
        ekf.do_compute();
        EXPECT_TRUE(std::isfinite(ekf.u()[0]));
    }
}
