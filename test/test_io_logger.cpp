#include <gtest/gtest.h>

#include <ctime>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "io_logger.hpp"

namespace fs = std::filesystem;

namespace
{

fs::path scratch_dir()
{
    const fs::path d = fs::temp_directory_path() / "impact_io_logger_test";
    fs::create_directories(d);
    return d;
}

std::vector<std::string> split(const std::string &line)
{
    std::vector<std::string> out;
    std::stringstream ss(line);
    std::string cell;
    while (std::getline(ss, cell, ','))
        out.push_back(cell);
    return out;
}

struct Csv
{
    std::string meta;
    std::vector<std::string> columns;
    std::vector<std::vector<std::string>> rows;
};

Csv read_csv(const std::string &path)
{
    Csv csv;
    std::ifstream f(path);
    EXPECT_TRUE(f.is_open()) << path;
    std::getline(f, csv.meta);
    std::string line;
    std::getline(f, line);
    csv.columns = split(line);
    while (std::getline(f, line))
        if (!line.empty())
            csv.rows.push_back(split(line));
    return csv;
}

/// One logged cycle, with the per-stage checkpoints called as IOBase calls them.
void log_cycle(IOLogger &logger, int k, const std::vector<double> &u, const std::vector<double> &y)
{
    logger.log_cycle_start();
    logger.log_read_control_end();
    logger.log_io_prep_end();
    logger.log_write_control_end();
    logger.log_read_measurement_end();
    logger.log_write_measurement_end();
    logger.append_row(k, u, y);
}

} // namespace

// Every row must have exactly as many fields as the header has columns. The
// timing-only logger this class grew out of declared 7 columns and wrote 9.
TEST(IOLogger, HeaderAndRowsAgreeOnColumnCount)
{
    for (bool timing : {true, false})
        for (size_t nu : {size_t{0}, size_t{3}})
        {
            IOLogger logger;
            logger.enable(true);
            logger.init("cols", 0.001, {}, LoggingMode::Batch, 1.0, nu, 2 * nu,
                        scratch_dir().string(), timing);
            for (int k = 0; k < 4; ++k)
                log_cycle(logger, k, std::vector<double>(nu, 1.0), std::vector<double>(2 * nu, 2.0));
            logger.flush();

            const Csv csv = read_csv(logger.filename());
            const size_t expected = 2 + nu + 2 * nu + (timing ? 5 : 0);
            EXPECT_EQ(csv.columns.size(), expected) << "timing=" << timing << " nu=" << nu;
            ASSERT_EQ(csv.rows.size(), 4u);
            for (const auto &row : csv.rows)
                EXPECT_EQ(row.size(), csv.columns.size()) << "timing=" << timing << " nu=" << nu;
        }
}

// nu = ny = 0 reproduces the timing-only logger, with the columns it always
// meant to have.
TEST(IOLogger, TimingOnlyKeepsTheOriginalColumns)
{
    IOLogger logger;
    logger.enable(true);
    logger.init("timing_only", 0.001, {}, LoggingMode::Batch, 1.0, 0, 0, scratch_dir().string(), true);
    log_cycle(logger, 0, {}, {});
    logger.flush();

    const Csv csv = read_csv(logger.filename());
    EXPECT_EQ(csv.columns, (std::vector<std::string>{
                               "timestep", "t_cycle_start", "t_read_control_end", "t_io_prep_end",
                               "t_write_control_end", "t_read_measurement_end", "t_write_measurement_end"}));
}

TEST(IOLogger, SignalColumnsNamedAndValuesRoundTrip)
{
    IOLogger logger;
    logger.enable(true);
    logger.init("signals", 0.001, {}, LoggingMode::Batch, 1.0, 2, 3, scratch_dir().string(), false);
    log_cycle(logger, 7, {1.5, -2.5}, {10.0, 20.0, 30.0});
    logger.flush();

    const Csv csv = read_csv(logger.filename());
    EXPECT_EQ(csv.columns, (std::vector<std::string>{"timestep", "t_cycle_start", "u_0", "u_1",
                                                     "y_0", "y_1", "y_2"}));
    ASSERT_EQ(csv.rows.size(), 1u);
    EXPECT_EQ(csv.rows[0][0], "7");
    EXPECT_DOUBLE_EQ(std::stod(csv.rows[0][2]), 1.5);
    EXPECT_DOUBLE_EQ(std::stod(csv.rows[0][3]), -2.5);
    EXPECT_DOUBLE_EQ(std::stod(csv.rows[0][4]), 10.0);
    EXPECT_DOUBLE_EQ(std::stod(csv.rows[0][6]), 30.0);
    // The cycle stamp must be a real reading of the clock, not a zero. It is
    // CLOCK_MONOTONIC, so it counts from an arbitrary origin -- seconds since
    // boot, in practice -- and the epoch-shaped bound this used to assert
    // would now be a test of how long the machine had been up.
    const double stamp = std::stod(csv.rows[0][1]);
    EXPECT_GT(stamp, 0.0);
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    const double mono_now =
        static_cast<double>(now.tv_sec) + static_cast<double>(now.tv_nsec) * 1e-9;
    EXPECT_LE(stamp, mono_now);
    EXPECT_GT(stamp, mono_now - 60.0);
}

// Turning the detailed timing off must leave the checkpoints unread, not just
// unwritten -- that is the cost the option exists to avoid.
TEST(IOLogger, TimingOffDropsTheCheckpointColumns)
{
    IOLogger logger;
    logger.enable(true);
    logger.init("no_timing", 0.001, {}, LoggingMode::Batch, 1.0, 1, 1, scratch_dir().string(), false);
    log_cycle(logger, 0, {1.0}, {2.0});
    logger.flush();

    const Csv csv = read_csv(logger.filename());
    for (const std::string &c : csv.columns)
    {
        EXPECT_EQ(c.find("t_read_control_end"), std::string::npos);
        EXPECT_EQ(c.find("t_io_prep_end"), std::string::npos);
    }
    EXPECT_NE(csv.meta.find("timing=0"), std::string::npos) << csv.meta;
}

TEST(IOLogger, DisabledWritesNothing)
{
    IOLogger logger; // never enabled
    logger.init("disabled", 0.001, {}, LoggingMode::Batch, 1.0, 2, 2, scratch_dir().string(), true);
    log_cycle(logger, 0, {1.0, 2.0}, {3.0, 4.0});
    logger.flush();

    EXPECT_EQ(logger.rows_logged(), 0u);
    EXPECT_TRUE(logger.filename().empty());
}

TEST(IOLogger, ShortSignalVectorsAreZeroFilledNotRagged)
{
    IOLogger logger;
    logger.enable(true);
    logger.init("short", 0.001, {}, LoggingMode::Batch, 1.0, 3, 3, scratch_dir().string(), false);
    log_cycle(logger, 0, {1.0}, {}); // an IO narrower than the logger was told
    logger.flush();

    const Csv csv = read_csv(logger.filename());
    ASSERT_EQ(csv.rows.size(), 1u);
    EXPECT_EQ(csv.rows[0].size(), csv.columns.size());
    EXPECT_DOUBLE_EQ(std::stod(csv.rows[0][2]), 1.0);
    EXPECT_DOUBLE_EQ(std::stod(csv.rows[0][3]), 0.0);
    EXPECT_DOUBLE_EQ(std::stod(csv.rows[0][7]), 0.0);
}

TEST(IOLogger, BatchOverrunStopsAtCapacityAndReports)
{
    IOLogger logger;
    logger.enable(true);
    logger.init("overrun", 0.001, {}, LoggingMode::Batch, 0.005, 1, 1, scratch_dir().string(), false);
    for (int k = 0; k < 50; ++k)
        log_cycle(logger, k, {1.0}, {2.0});

    EXPECT_TRUE(logger.overran());
    EXPECT_EQ(logger.rows_logged(), 6u); // ceil(0.005/0.001) + 1
}

TEST(IOLogger, LineByLineMatchesBatchColumns)
{
    IOLogger batch, line;
    batch.enable(true);
    line.enable(true);
    batch.init("mode_batch", 0.001, {}, LoggingMode::Batch, 1.0, 2, 2, scratch_dir().string(), true);
    line.init("mode_line", 0.001, {}, LoggingMode::LineByLine, 1.0, 2, 2, scratch_dir().string(), true);

    for (int k = 0; k < 3; ++k)
    {
        log_cycle(batch, k, {1.0, 2.0}, {3.0, 4.0});
        log_cycle(line, k, {1.0, 2.0}, {3.0, 4.0});
    }
    batch.flush();
    line.flush(); // LineByLine: already written, but not yet off the stream buffer

    const Csv b = read_csv(batch.filename());
    const Csv l = read_csv(line.filename());
    EXPECT_EQ(b.columns, l.columns);
    ASSERT_EQ(b.rows.size(), 3u);
    ASSERT_EQ(l.rows.size(), 3u);
    for (size_t r = 0; r < 3; ++r)
        EXPECT_EQ(b.rows[r].size(), l.rows[r].size());
}

TEST(IOLogger, MetadataReachesTheHeader)
{
    IOLogger logger;
    logger.enable(true);
    logger.init("meta", 0.001, {{"experiment", "plant_id"}, {"y_channels", "vel;tau"}},
                LoggingMode::Batch, 1.0, 1, 2, scratch_dir().string(), false);
    log_cycle(logger, 0, {1.0}, {2.0, 3.0});
    logger.flush();

    const Csv csv = read_csv(logger.filename());
    EXPECT_NE(csv.meta.find("experiment=plant_id"), std::string::npos) << csv.meta;
    EXPECT_NE(csv.meta.find("y_channels=vel;tau"), std::string::npos) << csv.meta;
    EXPECT_NE(csv.meta.find("nu=1"), std::string::npos) << csv.meta;
    EXPECT_NE(csv.meta.find("ny=2"), std::string::npos) << csv.meta;
}

// rows_logged() is the batch cursor and flush() resets it; the run total has
// to survive the flush, or every caller that reports a count after writing the
// file reports zero.
TEST(IOLogger, TotalRowsSurvivesFlush)
{
    IOLogger logger;
    logger.enable(true);
    logger.init("totals", 0.001, {}, LoggingMode::Batch, 1.0, 1, 1, scratch_dir().string(), false);
    for (int k = 0; k < 5; ++k)
        log_cycle(logger, k, {1.0}, {2.0});

    EXPECT_EQ(logger.rows_logged(), 5u);
    EXPECT_EQ(logger.total_rows_logged(), 5u);

    logger.flush();
    EXPECT_EQ(logger.rows_logged(), 0u);
    EXPECT_EQ(logger.total_rows_logged(), 5u);

    for (int k = 5; k < 8; ++k)
        log_cycle(logger, k, {1.0}, {2.0});
    EXPECT_EQ(logger.total_rows_logged(), 8u);
}
