#include <gtest/gtest.h>
#include <cmath>
#include "multidim_array.cuh"

TEST(MatrixMultiply, RowByColumn_2x2_times_column)
{
    Matrix<float> A;
    A.init_sizes(2, 2);
    *A.get(0, 0) = 1.f;
    *A.get(1, 0) = 2.f;
    *A.get(0, 1) = 3.f;
    *A.get(1, 1) = 4.f;

    Matrix<float> v;
    v.init_sizes(1, 2);
    *v.get(0, 0) = 1.f;
    *v.get(0, 1) = 0.f;

    const Matrix<float> Av = A.multiply_row_by_column(v);

    EXPECT_NEAR(*Av.get(0, 0), 1.f, 1e-4f);
    EXPECT_NEAR(*Av.get(0, 1), 3.f, 1e-4f);
    EXPECT_EQ(Av.get_width(), 1u);
    EXPECT_EQ(Av.get_height(), 2u);
}

TEST(Attention, SingleQuery_weighted_V)
{
    const u64 dim_size = 2;
    const u64 num_tokens = 3;

    KVCache<float> kv;
    kv.K.init_sizes(dim_size, num_tokens); // d x T
    kv.V.init_sizes(dim_size, num_tokens); // d x T

    *kv.K.get(0, 0) = 1.f;
    *kv.K.get(1, 0) = 0.f;
    *kv.K.get(0, 1) = 0.f;
    *kv.K.get(1, 1) = 1.f;
    *kv.K.get(0, 2) = 1.f;
    *kv.K.get(1, 2) = 1.f;

    *kv.V.get(0, 0) = 1.f;
    *kv.V.get(1, 0) = 2.f;
    *kv.V.get(0, 1) = 3.f;
    *kv.V.get(1, 1) = 4.f;
    *kv.V.get(0, 2) = 5.f;
    *kv.V.get(1, 2) = 6.f;

    Matrix<float> Q;
    Q.init_sizes(dim_size, 1); // d x 1
    *Q.get(0, 0) = 1.f;
    *Q.get(1, 0) = 0.f;

    const Matrix<float> Q_before = Q;
    const Matrix<float> out = attention(kv, Q);

    EXPECT_EQ(Q.get_width(), Q_before.get_width());
    EXPECT_EQ(Q.get_height(), Q_before.get_height());

    EXPECT_NEAR(*out.get(0, 0), 3.f, 1e-4f);
    EXPECT_NEAR(*out.get(1, 0), 4.f, 1e-4f);
}