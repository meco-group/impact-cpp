#include <gtest/gtest.h>
#include <Eigen/Dense>
#include "luenberger_dob.hpp"
#include "shared_vector.hpp"

// Expose compute_control and protected inputs for unit testing.
class TestLuenbergerDOB : public LuenbergerDOB
{
public:
    using LuenbergerDOB::LuenbergerDOB;

    bool do_compute() { return compute_control(); }
    void set_y(std::vector<double> y) { y_ = std::move(y); }
    void set_u_fb(std::vector<double> u) { u_fb_ = std::move(u); }
};

// -------------------------------------------------------
// System: 1 plant state + 1 disturbance state (augmented)
//
// A_aug = [0.9  0 ]   B_aug = [1]   C_aug = [1  0]
//         [0    1 ]           [0]
//
// L = [0.3]   C_d = [0  1]
//     [0.2]
//
// u_total = u_fb - d_hat = u_fb - C_d * x_hat
// x_hat[k+1] = A_aug*x_hat[k] + B_aug*u_total[k] + L*innovation[k]
// innovation = y - C_aug*x_hat
// -------------------------------------------------------
static TestLuenbergerDOB make_dob(SharedVector &meas, SharedVector &u_fb_sv, SharedVector &u_sv)
{
    Eigen::MatrixXd A(2, 2);
    A << 0.9, 0.0, 0.0, 1.0;
    Eigen::MatrixXd B(2, 1);
    B << 1.0, 0.0;
    Eigen::MatrixXd C(1, 2);
    C << 1.0, 0.0;
    Eigen::MatrixXd L(2, 1);
    L << 0.3, 0.2;
    Eigen::MatrixXd Cd(1, 2);
    Cd << 0.0, 1.0;
    return {meas, u_fb_sv, u_sv, 1, A, B, C, L, Cd, 1000000.0};
}

// -------------------------------------------------------
// Zero initial state: no disturbance is estimated yet,
// so u_total must equal u_fb.
// -------------------------------------------------------
TEST(LuenbergerDOB, ZeroInitialState_UTotalEqualsUFb)
{
    SharedVector meas{0.0}, u_fb_sv{0.0}, u_sv{0.0};
    auto dob = make_dob(meas, u_fb_sv, u_sv);

    dob.set_u_fb({3.0});
    dob.set_y({0.0});
    dob.do_compute();

    EXPECT_DOUBLE_EQ(dob.u()[0], 3.0);
}

TEST(LuenbergerDOB, ComputeControlReturnsTrue)
{
    SharedVector meas{0.0}, u_fb_sv{0.0}, u_sv{0.0};
    auto dob = make_dob(meas, u_fb_sv, u_sv);

    dob.set_u_fb({0.0});
    dob.set_y({0.0});
    EXPECT_TRUE(dob.do_compute());
}

// -------------------------------------------------------
// Multi-step: verify u_total and state evolution
// against manually computed expected values.
//
// Step 1: x_hat=[0,0], y=1, u_fb=2
//   innovation = 1 - [1,0]*[0,0] = 1
//   d_hat      = [0,1]*[0,0] = 0
//   u_total    = 2 - 0 = 2
//   x_hat_new  = [0.9,0;0,1]*[0;0] + [1;0]*2 + [0.3;0.2]*1 = [2.3; 0.2]
//
// Step 2: x_hat=[2.3, 0.2], y=1, u_fb=2
//   innovation = 1 - 2.3 = -1.3
//   d_hat      = 0.2
//   u_total    = 2 - 0.2 = 1.8
//   x_hat_new  = [0.9*2.3;0.2] + [1.8;0] + [0.3*(-1.3); 0.2*(-1.3)]
//              = [2.07;0.2] + [1.8;0] + [-0.39;-0.26] = [3.48; -0.06]
// -------------------------------------------------------
TEST(LuenbergerDOB, TwoStepEvolution_CorrectOutput)
{
    SharedVector meas{0.0}, u_fb_sv{0.0}, u_sv{0.0};
    auto dob = make_dob(meas, u_fb_sv, u_sv);

    dob.set_u_fb({2.0});
    dob.set_y({1.0});
    dob.do_compute();
    EXPECT_DOUBLE_EQ(dob.u()[0], 2.0); // step 1: u_total = u_fb - 0

    dob.set_u_fb({2.0});
    dob.set_y({1.0});
    dob.do_compute();
    EXPECT_NEAR(dob.u()[0], 1.8, 1e-9); // step 2: d_hat = 0.2
}

TEST(LuenbergerDOB, TwoStepEvolution_ThirdStep)
{
    SharedVector meas{0.0}, u_fb_sv{0.0}, u_sv{0.0};
    auto dob = make_dob(meas, u_fb_sv, u_sv);

    dob.set_u_fb({2.0});
    dob.set_y({1.0});
    dob.do_compute();
    dob.set_u_fb({2.0});
    dob.set_y({1.0});
    dob.do_compute();

    // Step 3: x_hat=[3.48, -0.06], y=1, u_fb=2
    // innovation = 1 - 3.48 = -2.48
    // d_hat = -0.06
    // u_total = 2 - (-0.06) = 2.06
    dob.set_u_fb({2.0});
    dob.set_y({1.0});
    dob.do_compute();
    EXPECT_NEAR(dob.u()[0], 2.06, 1e-9);
}

// Zero innovation (y matches observer prediction): state propagates
// without correction, disturbance estimate drifts only via plant dynamics.
TEST(LuenbergerDOB, ZeroInnovation_DisturbanceHeldByRandomWalk)
{
    SharedVector meas{0.0}, u_fb_sv{0.0}, u_sv{0.0};

    // Use A_aug = [0, 0; 0, 1] (plant decays to zero, disturbance holds)
    Eigen::MatrixXd A(2, 2);
    A << 0.0, 0.0, 0.0, 1.0;
    Eigen::MatrixXd B(2, 1);
    B << 1.0, 0.0;
    Eigen::MatrixXd C(1, 2);
    C << 1.0, 0.0;
    Eigen::MatrixXd L(2, 1);
    L << 0.0, 0.0; // zero gain: no correction
    Eigen::MatrixXd Cd(1, 2);
    Cd << 0.0, 1.0;
    TestLuenbergerDOB dob{meas, u_fb_sv, u_sv, 1, A, B, C, L, Cd, 1000000.0};

    // Run once: x_hat=[0,0], u_fb=1 → u_total=1, x_hat=[1;0]
    dob.set_u_fb({1.0});
    dob.set_y({0.0});
    dob.do_compute();
    EXPECT_DOUBLE_EQ(dob.u()[0], 1.0);

    // Run again: x_hat=[1,0], y=1 (matches C*x_hat=[1,0]*[1;0]=1 → innov=0)
    // d_hat=0, u_total=2; x_hat_new=[0+2;0]=[2;0]
    dob.set_u_fb({2.0});
    dob.set_y({1.0});
    dob.do_compute();
    EXPECT_DOUBLE_EQ(dob.u()[0], 2.0); // still no disturbance estimate
}
