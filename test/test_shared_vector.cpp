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
