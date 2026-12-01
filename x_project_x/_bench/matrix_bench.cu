#include <benchmark/benchmark.h>
#include "multidim_array.cuh"

#include <sys/resource.h>

namespace
{

u64 rss_high_water_bytes()
{
    struct rusage usage {};
    if (getrusage(RUSAGE_SELF, &usage) != 0) return 0;
#if defined(__linux__)
    return static_cast<u64>(usage.ru_maxrss) * 1024u;
#else
    return static_cast<u64>(usage.ru_maxrss);
#endif
}

void set_mem_counters(benchmark::State& state, u64 peak_buffer_bytes)
{
    state.counters["peak_buf_B"] = benchmark::Counter(static_cast<double>(peak_buffer_bytes), benchmark::Counter::kIsIterationInvariant);
}

void set_rss_counter(benchmark::State& state)
{
    const u64 rss = rss_high_water_bytes();
    if (rss == 0) return;
    state.counters["rss_B"] = benchmark::Counter(static_cast<double>(rss), benchmark::Counter::kIsIterationInvariant);
}

void fill_matrix(Matrix<float>& m, float seed)
{
    for (u64 y = 0; y < m.get_height(); ++y)
        for (u64 x = 0; x < m.get_width(); ++x)
            *m.get(x, y) = seed + static_cast<float>(x) * 0.01f + static_cast<float>(y) * 0.02f;
}

void prepare_kv(KVCache<float>& kv, u64 n)
{
    kv.K.init_sizes(n, n); // N x N
    kv.V.init_sizes(n, n);
    fill_matrix(kv.K, 0.1f);
    fill_matrix(kv.V, 0.3f);
}

} // namespace

// A (N x N) · B (N x N)
static void BM_matrix_square_multiply(benchmark::State& state)
{
    const u64 n = static_cast<u64>(state.range(0));

    Matrix<float> A;
    A.init_sizes(n, n);
    Matrix<float> B;
    B.init_sizes(n, n);
    fill_matrix(A, 0.1f);
    fill_matrix(B, 0.2f);

    const u64 peak_buf = sizeof(float) * (3 * n * n);

    for (auto _ : state)
    {
        Matrix<float> out = A.multiply_row_by_column(B);
        benchmark::DoNotOptimize(out);
    }

    set_mem_counters(state, peak_buf);
    set_rss_counter(state);
    state.SetLabel("N x N · N x N");
}

// K (N x N) * Q (N x 1) -> N x 1  (po transpose Q: N x 1)
static void BM_matrix_multiply_row_by_column(benchmark::State& state)
{
    const u64 n = static_cast<u64>(state.range(0));

    Matrix<float> K;
    K.init_sizes(n, n);
    Matrix<float> Q;
    Q.init_sizes(n, 1);
    fill_matrix(K, 0.1f);
    fill_matrix(Q, 0.5f);
    Q.transpose();

    const u64 peak_buf = sizeof(float) * (2 * n * n + 2 * n);

    for (auto _ : state)
    {
        Matrix<float> out = K.multiply_row_by_column(Q);
        benchmark::DoNotOptimize(out);
    }

    set_mem_counters(state, peak_buf);
    set_rss_counter(state);
    state.SetLabel("K: N x N  ·  Q: N x 1");
}

// softmax( K*Q / sqrt(N) ) * V  — Q (N x 1), cache K/V: N x N
static void BM_attention(benchmark::State& state)
{
    const u64 n = static_cast<u64>(state.range(0));

    KVCache<float> kv;
    prepare_kv(kv, n);

    Matrix<float> Q;
    Q.init_sizes(n, 1);
    fill_matrix(Q, 0.5f);

    const u64 peak_buf = sizeof(float) * (2 * n * n + 4 * n);

    for (auto _ : state)
    {
        Matrix<float> out = attention(kv, Q);
        benchmark::DoNotOptimize(out);
    }

    set_mem_counters(state, peak_buf);
    set_rss_counter(state);
    state.SetLabel("attention: K/V N x N, Q N x 1");
}

#define REGISTER_MATRIX_BENCH(fn)                                                                                                                    \
    BENCHMARK(fn)                                                                                                                                      \
        ->ArgName("N")                                                                                                                                 \
        ->RangeMultiplier(2)                                                                                                                         \
        ->Range(128, 1 << 10)                                                                                                                        \
        ->Repetitions(10)                                                                                                                            \
        ->DisplayAggregatesOnly(true)                                                                                                                \
        ->MinTime(0.05)

REGISTER_MATRIX_BENCH(BM_matrix_square_multiply);
REGISTER_MATRIX_BENCH(BM_matrix_multiply_row_by_column);
REGISTER_MATRIX_BENCH(BM_attention);