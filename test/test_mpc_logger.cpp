#include <gtest/gtest.h>
#include <fstream>
#include <string>
#include "mpc_logger.hpp"

TEST(MPCLogger, DisabledInitIsNoOp)
{
    MPCLogger logger;
    logger.init("mpc_noop", 2, 1, 1, 6, 3, 0.01);
    EXPECT_TRUE(logger.filename().empty());
    EXPECT_FALSE(logger.enabled());
}

TEST(MPCLogger, EnabledInitCreatesFile)
{
    MPCLogger logger;
    logger.enable(true);
    logger.init("mpc_unit_test", 2, 1, 1, 6, 3, 0.01);

    EXPECT_FALSE(logger.filename().empty());
    std::ifstream f(logger.filename());
    EXPECT_TRUE(f.is_open());
}

TEST(MPCLogger, AppendRowWritesData)
{
    std::string fname;
    {
        MPCLogger logger;
        logger.enable(true);
        logger.init("mpc_rows_test", 1, 1, 1, 3, 2, 0.01);
        fname = logger.filename();

        logger.append_row(
            0, true,
            /*x_current=*/{1.0},
            /*y_current=*/{2.0},
            /*u_current=*/{3.0},
            /*x_opt=*/{4.0, 5.0, 6.0},
            /*u_opt=*/{7.0, 8.0});
    } // destructor closes file

    std::ifstream f(fname);
    ASSERT_TRUE(f.is_open());
    std::string content((std::istreambuf_iterator<char>(f)),
                        std::istreambuf_iterator<char>());

    EXPECT_NE(content.find("timestep"), std::string::npos);
    EXPECT_NE(content.find("1"), std::string::npos);
    EXPECT_NE(content.find("7"), std::string::npos);
}

TEST(MPCLogger, HeaderContainsDimensions)
{
    std::string fname;
    {
        MPCLogger logger;
        logger.enable(true);
        logger.init("mpc_header_test", 2, 1, 1, 6, 3, 0.05);
        fname = logger.filename();
    }

    std::ifstream f(fname);
    ASSERT_TRUE(f.is_open());
    std::string content((std::istreambuf_iterator<char>(f)),
                        std::istreambuf_iterator<char>());

    EXPECT_NE(content.find("nx_current=2"), std::string::npos);
    EXPECT_NE(content.find("nu_current=1"), std::string::npos);
}
