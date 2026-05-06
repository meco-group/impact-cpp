#include <gtest/gtest.h>
#include <Eigen/Dense>
#include "logging_utils.hpp"

// -------------------------------------------------------
// vector_to_string
// -------------------------------------------------------
TEST(VectorToString, Empty)
{
    EXPECT_EQ(vector_to_string({}), "[]");
}

TEST(VectorToString, SingleElement)
{
    std::string s = vector_to_string({1.5});
    EXPECT_EQ(s, "[1.5]");
}

TEST(VectorToString, MultipleElements)
{
    std::string s = vector_to_string({1.0, 2.0, 3.0});
    EXPECT_EQ(s, "[1 2 3]");
}

TEST(VectorToString, NegativeValues)
{
    std::string s = vector_to_string({-1.0, 0.0});
    EXPECT_EQ(s, "[-1 0]");
}

// -------------------------------------------------------
// matrix_to_string
// -------------------------------------------------------
TEST(MatrixToString, Identity2x2)
{
    Eigen::MatrixXd m = Eigen::MatrixXd::Identity(2, 2);
    std::string s = matrix_to_string(m);
    // Expected: "[1 0; 0 1]"
    EXPECT_EQ(s, "[1 0; 0 1]");
}

TEST(MatrixToString, ZeroMatrix)
{
    Eigen::MatrixXd m = Eigen::MatrixXd::Zero(2, 2);
    std::string s = matrix_to_string(m);
    EXPECT_EQ(s, "[0 0; 0 0]");
}

TEST(MatrixToString, SingleElement)
{
    Eigen::MatrixXd m(1, 1);
    m(0, 0) = 3.14;
    std::string s = matrix_to_string(m);
    EXPECT_EQ(s, "[3.14]");
}

TEST(MatrixToString, RowVector)
{
    Eigen::MatrixXd m(1, 3);
    m << 1.0, 2.0, 3.0;
    std::string s = matrix_to_string(m);
    EXPECT_EQ(s, "[1 2 3]");
}

TEST(MatrixToString, ColumnVector)
{
    Eigen::MatrixXd m(3, 1);
    m << 1.0, 2.0, 3.0;
    std::string s = matrix_to_string(m);
    EXPECT_EQ(s, "[1; 2; 3]");
}

TEST(MatrixToString, ContainsRowSeparator)
{
    Eigen::MatrixXd m(2, 2);
    m << 1.0, 2.0, 3.0, 4.0;
    std::string s = matrix_to_string(m);
    EXPECT_NE(s.find(";"), std::string::npos);
}
