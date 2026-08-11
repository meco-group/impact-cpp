#include <gtest/gtest.h>
#include "utils.hpp"

// matrix is stored row-major: element (i,j) = matrix[i*cols + j]

TEST(MatrixVectorProduct, Identity2x2)
{
    std::vector<double> I = {1, 0,
                             0, 1};
    std::vector<double> v = {3.0, 7.0};
    auto result = matrix_vector_product(I, v, 2, 2);
    EXPECT_EQ(result, v);
}

TEST(MatrixVectorProduct, ZeroMatrix)
{
    std::vector<double> M = {0, 0,
                             0, 0};
    std::vector<double> v = {5.0, 6.0};
    auto result = matrix_vector_product(M, v, 2, 2);
    EXPECT_EQ(result, (std::vector<double>{0.0, 0.0}));
}

TEST(MatrixVectorProduct, ZeroVector)
{
    std::vector<double> M = {1, 2,
                             3, 4};
    std::vector<double> v = {0.0, 0.0};
    auto result = matrix_vector_product(M, v, 2, 2);
    EXPECT_EQ(result, (std::vector<double>{0.0, 0.0}));
}

TEST(MatrixVectorProduct, KnownProduct2x2)
{
    // [1 2] [5]   [1*5 + 2*6]   [17]
    // [3 4] [6] = [3*5 + 4*6] = [39]
    std::vector<double> M = {1, 2,
                             3, 4};
    std::vector<double> v = {5.0, 6.0};
    auto result = matrix_vector_product(M, v, 2, 2);
    EXPECT_DOUBLE_EQ(result[0], 17.0);
    EXPECT_DOUBLE_EQ(result[1], 39.0);
}

TEST(MatrixVectorProduct, RowVector1x3)
{
    // [2 3 4] * [1; 1; 1] = [9]
    std::vector<double> M = {2, 3, 4};
    std::vector<double> v = {1.0, 1.0, 1.0};
    auto result = matrix_vector_product(M, v, 1, 3);
    ASSERT_EQ(result.size(), 1u);
    EXPECT_DOUBLE_EQ(result[0], 9.0);
}

TEST(MatrixVectorProduct, ColumnVector3x1)
{
    // [2; 3; 4] * [5] = [10; 15; 20]
    std::vector<double> M = {2, 3, 4};
    std::vector<double> v = {5.0};
    auto result = matrix_vector_product(M, v, 3, 1);
    ASSERT_EQ(result.size(), 3u);
    EXPECT_DOUBLE_EQ(result[0], 10.0);
    EXPECT_DOUBLE_EQ(result[1], 15.0);
    EXPECT_DOUBLE_EQ(result[2], 20.0);
}

// -------------------------------------------------------
// In-place overload: writes into a pre-allocated result
// -------------------------------------------------------

TEST(MatrixVectorProductInPlace, Identity2x2)
{
    std::vector<double> I = {1, 0, 0, 1};
    std::vector<double> v = {3.0, 7.0};
    std::vector<double> result(2, 0.0);
    matrix_vector_product(I, v, 2, 2, result);
    EXPECT_EQ(result, v);
}

TEST(MatrixVectorProductInPlace, KnownProduct2x2)
{
    std::vector<double> M = {1, 2, 3, 4};
    std::vector<double> v = {5.0, 6.0};
    std::vector<double> result(2, 99.0); // pre-filled with non-zero to confirm overwrite
    matrix_vector_product(M, v, 2, 2, result);
    EXPECT_DOUBLE_EQ(result[0], 17.0);
    EXPECT_DOUBLE_EQ(result[1], 39.0);
}

TEST(MatrixVectorProductInPlace, MatchesReturningOverload)
{
    std::vector<double> M = {1, 2, 3,
                             4, 5, 6};
    std::vector<double> v = {2.0, 0.5, 1.0};
    auto expected = matrix_vector_product(M, v, 2, 3);
    std::vector<double> result(2, 0.0);
    matrix_vector_product(M, v, 2, 3, result);
    EXPECT_EQ(result, expected);
}

TEST(MatrixVectorProductInPlace, OverwritesPreviousContents)
{
    std::vector<double> M = {0, 0, 0, 0};
    std::vector<double> v = {1.0, 1.0};
    std::vector<double> result = {5.0, 5.0}; // non-zero initial
    matrix_vector_product(M, v, 2, 2, result);
    EXPECT_DOUBLE_EQ(result[0], 0.0);
    EXPECT_DOUBLE_EQ(result[1], 0.0);
}
