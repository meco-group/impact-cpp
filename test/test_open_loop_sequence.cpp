#include <gtest/gtest.h>
#include <stdexcept>
#include "open_loop_sequence.hpp"

TEST(OpenLoopSequence, SizeCorrect)
{
    OpenLoopSequence seq({1.0, 2.0, 3.0, 4.0}, 1);
    EXPECT_EQ(seq.size(), 4u);
}

TEST(OpenLoopSequence, SizeCorrectMultipleInputs)
{
    OpenLoopSequence seq({1.0, 2.0, 3.0, 4.0}, 2);
    EXPECT_EQ(seq.size(), 2u);
}

TEST(OpenLoopSequence, HasNextTrueAtStart)
{
    OpenLoopSequence seq({1.0}, 1);
    EXPECT_TRUE(seq.has_next());
}

TEST(OpenLoopSequence, HasNextFalseAfterExhaustion)
{
    OpenLoopSequence seq({1.0}, 1);
    seq.next();
    EXPECT_FALSE(seq.has_next());
}

TEST(OpenLoopSequence, NextValues)
{
    OpenLoopSequence seq({10.0, -10.0, 5.0}, 1);
    EXPECT_EQ(seq.next(), (std::vector<double>{10.0}));
    EXPECT_EQ(seq.next(), (std::vector<double>{-10.0}));
    EXPECT_EQ(seq.next(), (std::vector<double>{5.0}));
}

TEST(OpenLoopSequence, NextPastEndReturnsZeros)
{
    OpenLoopSequence seq({1.0}, 1);
    seq.next();
    EXPECT_EQ(seq.next(), (std::vector<double>{0.0}));
}

TEST(OpenLoopSequence, NextPastEndReturnsZerosMultipleInputs)
{
    OpenLoopSequence seq({1.0, 2.0}, 2);
    seq.next();
    EXPECT_EQ(seq.next(), (std::vector<double>{0.0, 0.0}));
}

TEST(OpenLoopSequence, KAdvances)
{
    OpenLoopSequence seq({1.0, 2.0, 3.0}, 1);
    EXPECT_EQ(seq.k(), 0u);
    seq.next();
    EXPECT_EQ(seq.k(), 1u);
    seq.next();
    EXPECT_EQ(seq.k(), 2u);
}

TEST(OpenLoopSequence, KAdvancesByNu)
{
    OpenLoopSequence seq({1.0, 2.0, 3.0, 4.0}, 2);
    EXPECT_EQ(seq.k(), 0u);
    seq.next();
    EXPECT_EQ(seq.k(), 2u);
}

TEST(OpenLoopSequence, ResetRestoresState)
{
    OpenLoopSequence seq({1.0, 2.0}, 1);
    seq.next();
    seq.next();
    EXPECT_FALSE(seq.has_next());

    seq.reset();
    EXPECT_TRUE(seq.has_next());
    EXPECT_EQ(seq.k(), 0u);
    EXPECT_EQ(seq.next(), (std::vector<double>{1.0}));
}

TEST(OpenLoopSequence, MultiInputNextReturnsSlice)
{
    OpenLoopSequence seq({1.0, 2.0, 3.0, 4.0}, 2);
    auto step0 = seq.next();
    EXPECT_EQ(step0, (std::vector<double>{1.0, 2.0}));
    auto step1 = seq.next();
    EXPECT_EQ(step1, (std::vector<double>{3.0, 4.0}));
}

TEST(OpenLoopSequence, ThrowsOnNonDivisibleSequence)
{
    EXPECT_THROW(OpenLoopSequence({1.0, 2.0, 3.0}, 2), std::runtime_error);
}
