#include <gtest/gtest.h>
#include <thread>
#include "shared_vector.hpp"

TEST(SharedVector, SizeConstructor)
{
    SharedVector sv(3);
    EXPECT_EQ(sv.size(), 3u);
}

TEST(SharedVector, InitializerListConstructor)
{
    SharedVector sv{1.0, 2.0, 3.0};
    EXPECT_EQ(sv.size(), 3u);
    auto v = sv.read();
    EXPECT_EQ(v, (std::vector<double>{1.0, 2.0, 3.0}));
}

TEST(SharedVector, WriteRead)
{
    SharedVector sv(2);
    sv.write({4.0, 5.0});
    auto v = sv.read();
    EXPECT_EQ(v, (std::vector<double>{4.0, 5.0}));
}

TEST(SharedVector, WriteOverwritesPreviousValue)
{
    SharedVector sv(2);
    sv.write({1.0, 2.0});
    sv.write({9.0, 8.0});
    auto v = sv.read();
    EXPECT_EQ(v, (std::vector<double>{9.0, 8.0}));
}

TEST(SharedVector, MultipleReadsReturnSameValue)
{
    SharedVector sv(2);
    sv.write({3.14, 2.72});
    EXPECT_EQ(sv.read(), sv.read());
}

TEST(SharedVector, ReadInto)
{
    SharedVector sv(3);
    sv.write({7.0, 8.0, 9.0});
    std::vector<double> out(3, 0.0);
    sv.read_into(out);
    EXPECT_EQ(out, (std::vector<double>{7.0, 8.0, 9.0}));
}

TEST(SharedVector, ConcurrentWriteRead)
{
    SharedVector sv(1);
    sv.write({0.0});

    std::atomic<bool> done{false};
    std::thread writer([&]()
                       {
        for (int i = 0; i < 1000; ++i)
            sv.write({static_cast<double>(i)});
        done = true; });

    while (!done)
    {
        // Just verifies no crash/data race under tsan
        auto v = sv.read();
        EXPECT_EQ(v.size(), 1u);
    }

    writer.join();
}

// ---------------------------------------------------------------------------
// NegatedSharedVector / unary minus
// ---------------------------------------------------------------------------

TEST(NegatedSharedVector, ReadsAreSignFlipped)
{
    SharedVector yref{-600.0};

    EXPECT_EQ((-yref).read(), (std::vector<double>{600.0}));
    EXPECT_EQ((-yref).size(), yref.size());

    std::vector<double> out(1);
    (-yref).read_into(out);
    EXPECT_EQ(out, (std::vector<double>{600.0}));
}

TEST(NegatedSharedVector, IsALiveViewNotACopy)
{
    SharedVector yref{-600.0};
    SharedVector &neg = -yref;

    // A write to the source must move the view with it; a copy would be
    // stuck at the value the source held when the view was made.
    yref.write({-250.0});
    EXPECT_EQ(neg.read(), (std::vector<double>{250.0}));

    yref.write({42.0});
    EXPECT_EQ(neg.read(), (std::vector<double>{-42.0}));
}

TEST(NegatedSharedVector, ViewIsOwnedBySourceAndReused)
{
    SharedVector yref{-600.0};

    // Repeated calls must hand back the same object, so that the reference a
    // controller stores stays valid and no allocation happens per use.
    EXPECT_EQ(&(-yref), &(-yref));
}

TEST(NegatedSharedVector, WritesAreSignFlipped)
{
    SharedVector yref{0.0};

    (-yref).write({100.0});
    EXPECT_EQ(yref.read(), (std::vector<double>{-100.0}));
}

TEST(NegatedSharedVector, DoubleNegationRestoresTheOriginal)
{
    SharedVector yref{-600.0};

    EXPECT_EQ((-(-yref)).read(), (std::vector<double>{-600.0}));
}

TEST(NegatedSharedVector, OffsetReadFlipsOnlyItsOwnSlice)
{
    SharedVector sv{1.0, -2.0, 3.0};

    std::vector<double> out(5, 99.0);
    (-sv).read_into(out, 2);
    EXPECT_EQ(out, (std::vector<double>{99.0, 99.0, -1.0, 2.0, -3.0}));
}

TEST(NegatedSharedVector, OffsetWriteTakesItsOwnSlice)
{
    SharedVector sv{0.0, 0.0, 0.0};

    (-sv).write({7.0, 8.0, 9.0, 10.0, 11.0}, 1);
    EXPECT_EQ(sv.read(), (std::vector<double>{-8.0, -9.0, -10.0}));
}

TEST(NegatedSharedVector, WorksThroughABaseReferenceParameter)
{
    // The way every controller consumes it: stored as SharedVector&.
    SharedVector yref{-600.0};

    auto read_first = [](SharedVector &sv)
    { return sv.read().at(0); };

    EXPECT_DOUBLE_EQ(read_first(yref), -600.0);
    EXPECT_DOUBLE_EQ(read_first(-yref), 600.0);
}
