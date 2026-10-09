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

// -------------------------------------------------------
// Batch mode tests
// -------------------------------------------------------

TEST(CtrlLogger, BatchMode_DisabledIsNoOp)
{
    CtrlLogger logger;
    logger.init("batch_noop", 1, 1, 1, 0.01, {}, 0, "", LoggingMode::Batch);
    EXPECT_TRUE(logger.filename().empty());
    EXPECT_EQ(logger.rows_logged(), 0u);
}

TEST(CtrlLogger, BatchMode_RowsLoggedCounts)
{
    CtrlLogger logger;
    logger.enable(true);
    logger.init("batch_count", 1, 1, 1, 0.01, {}, 0, "", LoggingMode::Batch, 1.0);

    logger.append_row(0, true, {1.0}, {2.0}, {3.0}, {4.0}, {5.0});
    logger.append_row(1, true, {1.0}, {2.0}, {3.0}, {4.0}, {5.0});
    EXPECT_EQ(logger.rows_logged(), 2u);
}

TEST(CtrlLogger, BatchMode_FlushWritesAllRows)
{
    std::string fname;
    {
        CtrlLogger logger;
        logger.enable(true);
        logger.init("batch_flush", 1, 1, 1, 0.01, {}, 0, "", LoggingMode::Batch, 1.0);
        fname = logger.filename();

        logger.append_row(0, true, {10.0}, {20.0}, {30.0}, {40.0}, {50.0});
        logger.append_row(1, false, {11.0}, {21.0}, {31.0}, {41.0}, {51.0});
        // destructor calls flush()
    }

    std::ifstream f(fname);
    ASSERT_TRUE(f.is_open());
    std::string content((std::istreambuf_iterator<char>(f)),
                        std::istreambuf_iterator<char>());
    EXPECT_NE(content.find("timestep"), std::string::npos);
    EXPECT_NE(content.find("10"), std::string::npos);
    EXPECT_NE(content.find("11"), std::string::npos);
}

TEST(CtrlLogger, BatchMode_FlushResetsRowCount)
{
    CtrlLogger logger;
    logger.enable(true);
    logger.init("batch_reset", 1, 1, 1, 0.01, {}, 0, "", LoggingMode::Batch, 1.0);

    logger.append_row(0, true, {1.0}, {2.0}, {3.0}, {4.0}, {5.0});
    EXPECT_EQ(logger.rows_logged(), 1u);
    logger.flush();
    EXPECT_EQ(logger.rows_logged(), 0u);
}

TEST(CtrlLogger, BatchMode_MetadataInFlushedFile)
{
    std::string fname;
    {
        CtrlLogger logger;
        logger.enable(true);
        logger.init("batch_meta", 1, 1, 1, 0.001, {{"controller", "dob"}}, 0, "",
                    LoggingMode::Batch, 0.1);
        fname = logger.filename();
        logger.append_row(0, true, {1.0}, {2.0}, {3.0}, {4.0}, {5.0});
    }

    std::ifstream f(fname);
    ASSERT_TRUE(f.is_open());
    std::string content((std::istreambuf_iterator<char>(f)),
                        std::istreambuf_iterator<char>());
    EXPECT_NE(content.find("controller=dob"), std::string::npos);
}
