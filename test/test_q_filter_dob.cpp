#include <gtest/gtest.h>
#include <Eigen/Dense>
#include "q_filter_dob.hpp"
#include "output_feedback_controller.hpp" // StateSpaceMatrices
#include "shared_vector.hpp"

// Expose compute_control and protected inputs for unit testing.
class TestQFilterDOB : public QFilterDOB
{
public:
    using QFilterDOB::QFilterDOB;

    bool do_compute() { return compute_control(); }
    void set_y(std::vector<double> y) { y_ = std::move(y); }
    void set_u_fb(std::vector<double> u) { u_fb_ = std::move(u); }
};

// -------------------------------------------------------
// Helpers: stateless (A=0, B=0) pass-through or zero filter
// -------------------------------------------------------
static StateSpaceMatrices make_passthrough(int nu)
{
    // D = I_nu, A=B=C=0 → output = input, no state
    return {Eigen::MatrixXd::Zero(nu, nu),
            Eigen::MatrixXd::Zero(nu, nu),
            Eigen::MatrixXd::Zero(nu, nu),
            Eigen::MatrixXd::Identity(nu, nu)};
}

static StateSpaceMatrices make_zero_filter(int nu)
{
    return {Eigen::MatrixXd::Zero(nu, nu),
            Eigen::MatrixXd::Zero(nu, nu),
            Eigen::MatrixXd::Zero(nu, nu),
            Eigen::MatrixXd::Zero(nu, nu)};
}

// -------------------------------------------------------
// Fu = pass-through (D=I), Fy = zero → u_total = u_fb
// -------------------------------------------------------
TEST(QFilterDOB, InputPassthrough_OutputZero_UTotalEqualsUFb)
{
    SharedVector meas{0.0}, u_fb_sv{0.0}, u_sv{0.0};
    TestQFilterDOB dob{meas, u_fb_sv, u_sv, 1,
                       make_passthrough(1), make_zero_filter(1), 1000000.0};

    dob.set_u_fb({3.0});
    dob.set_y({1.0});
    dob.do_compute();
    EXPECT_DOUBLE_EQ(dob.u()[0], 3.0);
}

// -------------------------------------------------------
// Fu = zero, Fy = pass-through (D=I) → u_total = y
// -------------------------------------------------------
TEST(QFilterDOB, InputZero_OutputPassthrough_UTotalEqualsY)
{
    SharedVector meas{0.0}, u_fb_sv{0.0}, u_sv{0.0};
    TestQFilterDOB dob{meas, u_fb_sv, u_sv, 1,
                       make_zero_filter(1), make_passthrough(1), 1000000.0};

    dob.set_u_fb({5.0});
    dob.set_y({2.5});
    dob.do_compute();
    EXPECT_DOUBLE_EQ(dob.u()[0], 2.5);
}

// -------------------------------------------------------
// Both pass-through → u_total = u_fb + y
// -------------------------------------------------------
TEST(QFilterDOB, BothPassthrough_UTotalEqualsUFbPlusY)
{
    SharedVector meas{0.0}, u_fb_sv{0.0}, u_sv{0.0};
    TestQFilterDOB dob{meas, u_fb_sv, u_sv, 1,
                       make_passthrough(1), make_passthrough(1), 1000000.0};

    dob.set_u_fb({3.0});
    dob.set_y({2.0});
    dob.do_compute();
    EXPECT_DOUBLE_EQ(dob.u()[0], 5.0);
}

// -------------------------------------------------------
// Both zero → u_total = 0 regardless of inputs
// -------------------------------------------------------
TEST(QFilterDOB, BothZero_UTotalIsZero)
{
    SharedVector meas{0.0}, u_fb_sv{0.0}, u_sv{0.0};
    TestQFilterDOB dob{meas, u_fb_sv, u_sv, 1,
                       make_zero_filter(1), make_zero_filter(1), 1000000.0};

    dob.set_u_fb({10.0});
    dob.set_y({5.0});
    dob.do_compute();
    EXPECT_DOUBLE_EQ(dob.u()[0], 0.0);
}

TEST(QFilterDOB, ComputeControlReturnsTrue)
{
    SharedVector meas{0.0}, u_fb_sv{0.0}, u_sv{0.0};
    TestQFilterDOB dob{meas, u_fb_sv, u_sv, 1,
                       make_passthrough(1), make_zero_filter(1), 1000000.0};
    dob.set_u_fb({1.0});
    dob.set_y({0.5});
    EXPECT_TRUE(dob.do_compute());
}

// -------------------------------------------------------
// Stateful filter: Fu with A=I (integrator), B=I, C=I, D=0
// u_total accumulates u_fb over time (state integrates)
// Step k: Fu_out = C*xu_e = xu_e; xu_e[k+1] = A*xu_e[k] + B*u_fb = xu_e[k] + u_fb
//
// Step 1: xu_e=0 → Fu_out=0, xu_e_new=0+u_fb=1
// Step 2: xu_e=1 → Fu_out=1, xu_e_new=1+1=2
// Step 3: xu_e=2 → Fu_out=2, xu_e_new=3
// -------------------------------------------------------
TEST(QFilterDOB, StatefulInputFilter_StateAccumulates)
{
    SharedVector meas{0.0}, u_fb_sv{0.0}, u_sv{0.0};
    StateSpaceMatrices Fu_integrator{
        Eigen::MatrixXd::Identity(1, 1),
        Eigen::MatrixXd::Identity(1, 1),
        Eigen::MatrixXd::Identity(1, 1),
        Eigen::MatrixXd::Zero(1, 1)};
    TestQFilterDOB dob{meas, u_fb_sv, u_sv, 1,
                       Fu_integrator, make_zero_filter(1), 1000000.0};

    dob.set_u_fb({1.0});
    dob.set_y({0.0});
    dob.do_compute();
    EXPECT_DOUBLE_EQ(dob.u()[0], 0.0); // step 1: xu_e was 0 → Fu_out=0

    dob.set_u_fb({1.0});
    dob.set_y({0.0});
    dob.do_compute();
    EXPECT_DOUBLE_EQ(dob.u()[0], 1.0); // step 2: xu_e=1 → Fu_out=1

    dob.set_u_fb({1.0});
    dob.set_y({0.0});
    dob.do_compute();
    EXPECT_DOUBLE_EQ(dob.u()[0], 2.0); // step 3: xu_e=2 → Fu_out=2
}
