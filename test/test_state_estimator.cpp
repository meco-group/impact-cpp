#include <gtest/gtest.h>
#include "state_estimator.hpp"
#include "casadi_test_helpers.hpp"

TEST(StateEstimator, InitialisedToZero)
{
    auto model = make_zero_dynamics_model();
    StateEstimator est(model, {0.0}, 0.01);
    ASSERT_EQ(est.xhat().size(), 1u);
    EXPECT_DOUBLE_EQ(est.xhat()[0], 0.0);
}

TEST(StateEstimator, ZeroGainPredictDoesNotChangeState)
{
    // dx = 0 model, L = 0 → predict has no effect on a static model
    auto model = make_zero_dynamics_model();
    StateEstimator est(model, {0.0}, 0.01);
    est.set_estimate({3.0});

    est.update({0.0}, {3.0}); // y matches xhat => no correction either
    EXPECT_NEAR(est.xhat()[0], 3.0, 1e-9);
}

TEST(StateEstimator, CorrectMovesEstimateTowardMeasurement)
{
    // dx = 0, y = x, L = 1.0
    // xhat starts at 0, y = 1.0
    // predict: xhat stays 0 (dx=0)
    // correct: xhat += L*(y - h(xhat)) = 0 + 1*(1 - 0) = 1
    auto model = make_zero_dynamics_model();
    StateEstimator est(model, {1.0}, 0.01);

    est.update({0.0}, {1.0});
    EXPECT_NEAR(est.xhat()[0], 1.0, 1e-9);
}

TEST(StateEstimator, HighGainConvergesFaster)
{
    auto model = make_zero_dynamics_model();

    StateEstimator est_low(model, {0.1}, 0.01);
    StateEstimator est_high(model, {0.9}, 0.01);

    // Both start at 0, observe y = 1
    est_low.update({0.0}, {1.0});
    est_high.update({0.0}, {1.0});

    EXPECT_GT(est_high.xhat()[0], est_low.xhat()[0]);
}

TEST(StateEstimator, FirstOrderDecay_PredictReducesState)
{
    // dx = -x + u, y = x
    // xhat = 1, u = 0, L = 0 (no correction)
    // RK4 on dx = -x with dt=0.1 should decrease xhat below 1
    auto model = make_first_order_model();
    StateEstimator est(model, {0.0}, 0.1);
    est.set_estimate({1.0});

    est.update({0.0}, {1.0}); // L=0 means no correction, only predict
    EXPECT_LT(est.xhat()[0], 1.0);
    EXPECT_GT(est.xhat()[0], 0.0);
}

TEST(StateEstimator, SetEstimateOverridesThenUpdate)
{
    auto model = make_zero_dynamics_model();
    StateEstimator est(model, {1.0}, 0.01);

    est.set_estimate({5.0});
    EXPECT_DOUBLE_EQ(est.xhat()[0], 5.0);

    // After update with y=2, correction moves it: xhat = 5 + 1*(2 - 5) = 2
    // But predict first: dx=0 so xhat stays 5; then correct: 5 + 1*(2-5) = 2
    est.update({0.0}, {2.0});
    EXPECT_NEAR(est.xhat()[0], 2.0, 1e-9);
}
