#include <gtest/gtest.h>
#include "fullstatefeedback_estimator.hpp"

TEST(FullStateFeedbackEstimator, InitialisedToZero)
{
    FullStateFeedbackEstimator est(3);
    EXPECT_EQ(est.xhat(), (std::vector<double>{0.0, 0.0, 0.0}));
}

TEST(FullStateFeedbackEstimator, UpdateSetsXhatEqualToY)
{
    FullStateFeedbackEstimator est(3);
    std::vector<double> u{};
    std::vector<double> y{1.0, 2.0, 3.0};
    est.update(u, y);
    EXPECT_EQ(est.xhat(), y);
}

TEST(FullStateFeedbackEstimator, UpdateIgnoresU)
{
    FullStateFeedbackEstimator est(2);
    std::vector<double> u{99.0, 100.0};
    std::vector<double> y{5.0, 6.0};
    est.update(u, y);
    EXPECT_EQ(est.xhat(), y);
}

TEST(FullStateFeedbackEstimator, SetEstimateOverridesXhat)
{
    FullStateFeedbackEstimator est(2);
    est.set_estimate({-1.0, -2.0});
    EXPECT_EQ(est.xhat(), (std::vector<double>{-1.0, -2.0}));
}

TEST(FullStateFeedbackEstimator, UpdateAfterSetEstimateOverrides)
{
    FullStateFeedbackEstimator est(2);
    est.set_estimate({-1.0, -2.0});
    est.update({}, {7.0, 8.0});
    EXPECT_EQ(est.xhat(), (std::vector<double>{7.0, 8.0}));
}
