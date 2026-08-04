#include <gtest/gtest.h>
#include <filesystem>
#include <fstream>
#include <string>
#include "ctrl_logger.hpp"

namespace fs = std::filesystem;

TEST(CtrlLogger, DisabledInitIsNoOp)
{
    CtrlLogger logger;
    // Never call enable(true), so init should be a no-op
    logger.init("test_noop", 1, 1, 1, 0.01);
    EXPECT_TRUE(logger.filename().empty());
    EXPECT_FALSE(logger.enabled());
}

TEST(CtrlLogger, EnabledInitCreatesFile)
{
    CtrlLogger logger;
    logger.enable(true);
    logger.init("unit_test", 2, 1, 1, 0.01);

    EXPECT_FALSE(logger.filename().empty());
    EXPECT_EQ(fs::path(logger.filename()).parent_path(), fs::current_path() / "log");

    std::ifstream f(logger.filename());
    EXPECT_TRUE(f.is_open());
}

TEST(CtrlLogger, EnabledInitCreatesFileInCustomDirectory)
{
    const fs::path log_directory = fs::temp_directory_path() / "impact_cpp_ctrl_logger_test";
    fs::remove_all(log_directory);

    {
        CtrlLogger logger;
        logger.enable(true);
        logger.init("unit_test_custom_dir", 1, 1, 1, 0.01, {}, 0, log_directory.string());

        const fs::path filename = logger.filename();
        EXPECT_EQ(filename.parent_path(), log_directory);
        EXPECT_TRUE(fs::exists(filename));
    }

    fs::remove_all(log_directory);
}

TEST(CtrlLogger, AppendRowWritesData)
{
    CtrlLogger logger;
    logger.enable(true);
    logger.init("unit_test_rows", 1, 1, 1, 0.01);

    logger.append_row(0, true, {1.0}, {2.0}, {3.0}, {4.0}, {5.0});
    logger.append_row(1, false, {6.0}, {7.0}, {8.0}, {9.0}, {10.0});

    // Close happens in destructor; force it by letting logger go out of scope
    std::string fname = logger.filename();

    // Destructor closes the file; read after scope ends
    {
        CtrlLogger logger2;
        logger2.enable(true);
        logger2.init("unit_test_rows2", 1, 1, 1, 0.01);
        logger2.append_row(0, true, {42.0}, {43.0}, {44.0}, {45.0}, {46.0});
        fname = logger2.filename();
    }

    std::ifstream f(fname);
    ASSERT_TRUE(f.is_open());
    std::string content((std::istreambuf_iterator<char>(f)),
                        std::istreambuf_iterator<char>());
    EXPECT_NE(content.find("42"), std::string::npos);
    EXPECT_NE(content.find("timestep"), std::string::npos);
}

TEST(CtrlLogger, MetadataAppearsInFile)
{
    CtrlLogger logger;
    logger.enable(true);
    logger.init("unit_test_meta", 1, 1, 1, 0.01, {{"K", "1.5"}, {"system", "test_plant"}});

    std::string fname = logger.filename();

    {
        // Destructor flushes/closes — take a copy of the logger in inner scope
        CtrlLogger inner;
        inner.enable(true);
        inner.init("unit_test_meta2", 1, 1, 1, 0.01, {{"K", "1.5"}});
        fname = inner.filename();
    }

    std::ifstream f(fname);
    ASSERT_TRUE(f.is_open());
    std::string content((std::istreambuf_iterator<char>(f)),
                        std::istreambuf_iterator<char>());
    EXPECT_NE(content.find("K=1.5"), std::string::npos);
}
