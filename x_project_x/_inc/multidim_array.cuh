#pragma once

#include "__preprocessor__.h"
#include <algorithm>
#include <fstream>
#include <cmath>
#include <span>
#include <sstream>
#include <type_traits>

// #define BOUND_CHECKS_MATRIX(...) __VA_ARGS__
#define BOUND_CHECKS_MATRIX(...)

template <typename T>
class Matrix
{
    u64 WIDTH;
    u64 HEIGHT;
    u64 DEPTH;
    vector<T> buffer;

    bool bound_check(u64 x, u64 y, u64 z) const { return ((0 <= x && x < WIDTH) && (0 <= y && y < HEIGHT) && (0 <= z && z < DEPTH)) && bound_check(to_d1(x, y, z)); }
    bool bound_check(u64 x, u64 y) const { return ((0 <= x && x < WIDTH) && (0 <= y && y < HEIGHT)) && bound_check(to_d1(x, y)); }
    bool bound_check(u64 x) const { return (0 <= x && x < buffer.size()); }

    u64 to_d1(u64 x, u64 y, u64 z) const { return x + y * (WIDTH) + z * (WIDTH * HEIGHT); }
    u64 to_d1(u64 x, u64 y) const { return x + y * (WIDTH); }

public:

    Matrix() : WIDTH(0), HEIGHT(0), DEPTH(0) {}

    Matrix(const Matrix& other)
    {
        if(
            other.WIDTH == 0 ||
            other.HEIGHT == 0 ||
            other.DEPTH == 0
        ) FATAL_ERROR("copying uninitialized Matrix");

        this->WIDTH = other.WIDTH;
        this->HEIGHT = other.HEIGHT;
        this->DEPTH = other.DEPTH;

        this->buffer = other.buffer;
    }

    #if 1

        void fill(T value = T{})
        {
            std::fill(buffer.begin(), buffer.end(), value);
        }

        void init_sizes(i64 width, i64 height = 1, i64 depth = 1)
        {
            if (width <= 0) FATAL_ERROR("WIDTH set with incorrect value");
            if (height <= 0) FATAL_ERROR("HEIGHT set with incorrect value");
            if (depth <= 0) FATAL_ERROR("DEPTH set with incorrect value");

            WIDTH = width;
            HEIGHT = height;
            DEPTH = depth;

            buffer.resize(WIDTH * HEIGHT * DEPTH);
            fill();
        }

        u64 get_width() const { return WIDTH; }
        u64 get_columns() const { return WIDTH; }

        u64 get_height() const { return HEIGHT; }
        u64 get_rows() const { return HEIGHT; }

        u64 get_depth() const { return DEPTH; }
        u64 get_total_number() const { return buffer.size(); }

        const T* get(u64 x, u64 y, u64 z) const
        {
            BOUND_CHECKS_MATRIX(if (!bound_check(x, y, z)) FATAL_ERROR("accesing beyond vector bounds");)
            return &buffer[to_d1(x, y, z)];
        }

        T* get(u64 x, u64 y, u64 z)
        {
            return const_cast<T*>(static_cast<const Matrix*>(this)->get(x, y, z));
        }

        const T* get(u64 x, u64 y) const
        {
            BOUND_CHECKS_MATRIX(if (!bound_check(x, y)) FATAL_ERROR("accesing beyond vector bounds");)
            return &buffer[to_d1(x, y)];
        }

        T* get(u64 x, u64 y)
        {
            return const_cast<T*>(static_cast<const Matrix*>(this)->get(x, y));
        }

        const T* get(u64 x) const
        {
            BOUND_CHECKS_MATRIX(if (!(x < buffer.size())) FATAL_ERROR("accesing beyond vector bounds");)
            return &buffer[x];
        }

        T* get(u64 x)
        {
            return const_cast<T*>(static_cast<const Matrix*>(this)->get(x));
        }

        std::span<const T> get_span() { return std::span<const T>(buffer); }

        template <typename U>
        bool can_multiply_row_by_column(const Matrix<U>& other) const
        {
            return this->get_columns() == other.get_rows();
        }

        template <typename U>
        bool can_multiply_element_vise(const Matrix<U>& other) const
        {
            return (this->get_columns() == other.get_columns()) && (this->get_rows() == other.get_rows());
        }

        static int string_width(const T& value)
        {
            std::ostringstream oss;
            oss << value;
            return static_cast<int>(oss.str().size());
        }

        int display_field_width() const
        {
            int field_w = 1;
            for (u64 y = 0; y < HEIGHT; ++y)
                for (u64 x = 0; x < WIDTH; ++x)
                    field_w = std::max(field_w, string_width(*get(x, y)));

            const u64 max_axis = std::max(WIDTH, HEIGHT);
            const u64 last_index = max_axis > 0 ? max_axis - 1 : 0;
            field_w = std::max(field_w, static_cast<int>(std::to_string(last_index).size()));
            return field_w;
        }

        void show() const
        {
            nline;
            const int fw = display_field_width();

            auto print_horizontal_rule = [&]()
            {
                cout << string(fw, '-') << "-+-";
                for (u64 x = 0; x < WIDTH; ++x)
                {
                    cout << string(fw, '-');
                    if (x + 1 < WIDTH) cout << "-+-";
                }
                nline;
            };

            cout << setw(fw) << ' ' << " |";
            for (u64 x = 0; x < WIDTH; ++x)
            {
                cout << setw(fw) << right << x;
                if (x + 1 < WIDTH) cout << " |";
            }
            nline;

            print_horizontal_rule();

            for (u64 y = 0; y < HEIGHT; ++y)
            {
                cout << setw(fw) << right << y << " |";
                for (u64 x = 0; x < WIDTH; ++x)
                {
                    cout << setw(fw) << right << *get(x, y);
                    if (x + 1 < WIDTH) cout << " |";
                }
                nline;
            }

            print_horizontal_rule();
        }

    #endif

    #if 1

        void reasign_dimentions(i64 width, i64 height = 1, i64 depth = 1)
        {
            WIDTH = width;
            HEIGHT = height;
        }

        void swap(u64 x1, u64 y1, u64 x2, u64 y2)
        {
            auto tmp = *(this->get(x1, y1));
            *(this->get(x1, y1)) = *(this->get(x2, y2));
            *(this->get(x2, y2)) = tmp;
        }

        void swap(T& v1, T& v2)
        {
            auto tmp = v1;
            v1 = v2;
            v2 = tmp;
        }

        void transpose_square_matrix()
        {
            // change values //
            for (u64 y = 0; y < HEIGHT; ++y)
            {
                for (u64 x = y+1; x < WIDTH; ++x)
                {
                    swap(x, y, y, x);

                    // varr(x);
                    // varr(y);
                    // linee("   ")
                }
                // nline;
            }
            reasign_dimentions(HEIGHT, WIDTH); // change dimentions //
        }

        void transpose_with_new_matrix()
        {
            Matrix<T> old_copy(*this);
            reasign_dimentions(HEIGHT, WIDTH); // change dimentions //

            // change values //
            for (u64 y = 0; y < HEIGHT; ++y)
            {
                for (u64 x = 0; x < WIDTH; ++x)
                {
                    swap(*(this->get(x, y)), *(old_copy.get(y, x)));

                    // varr(x);
                    // varr(y);
                    // linee("   ")
                }
                // nline;
            }
        }

        void transpose()
        {
            if( (HEIGHT == 1) || (WIDTH == 1) )
            {
                reasign_dimentions(HEIGHT, WIDTH); // just change dimentions //
                return;
            }

            if( HEIGHT == WIDTH )
            {
                transpose_square_matrix();
                return;
            }

            transpose_with_new_matrix();
        }

    #endif

public:

    #define product_t std::common_type_t<T, U>

    template <typename U>
    Matrix<product_t> multiply_row_by_column(const Matrix<U>& other) const
    {
        if (!can_multiply_row_by_column(other)) FATAL_ERROR("multiply_row_by_column: this.columns != other.rows");

        const u64 out_cols = other.get_columns();
        const u64 out_rows = this->get_rows();
        const u64 common_size = this->get_columns();

        Matrix<product_t> output;
        output.init_sizes(out_cols, out_rows);

        // #pragma omp simd
        for (u64 y = 0; y < out_rows; ++y)
            for (u64 x = 0; x < out_cols; ++x)
                for (u64 i = 0; i < common_size; ++i)
                    *output.get(x, y) += static_cast<product_t>(*this->get(i, y) * *other.get(x, i));

        return output;
    }

    template <typename U>
    bool multiply_element_vise(const Matrix<U>& other)
    {
        if (!can_multiply_element_vise(other)) return false;

        return true;
    }

    void softmax_in_column()
    {
        // row //
        for (u64 x = 0; x < WIDTH; ++x)
        {
            // operate on it //

            // get MAX value //
            T max = *this->get(x, 0);
            for (u64 y = 1; y < HEIGHT; ++y)
            {
                auto& current = *this->get(x, y);

                if(current > max)
                    max = current;
            }

            // subtract MAX from every value //
            T exp_sum = T{};
            for (u64 y = 0; y < HEIGHT; ++y)
            {
                auto& current = *this->get(x, y);

                current -= max;
                current = std::exp(current);
                exp_sum += current;
            }

            if(exp_sum == 0)
                FATAL_ERROR("e");

            for (u64 y = 0; y < HEIGHT; ++y)
            {
                auto& current = *this->get(x, y);

                current /= exp_sum;
            }
        }
    }

    void softmax_in_row()
    {
        // column //
        for (u64 y = 0; y < HEIGHT; ++y)
        {
            // operate on it //

            // get MAX value //
            T max = *this->get(0, y);
            for (u64 x = 1; x < WIDTH; ++x)
            {
                auto& current = *this->get(x, y);

                if(current > max)
                    max = current;
            }

            // subtract MAX from every value //
            T exp_sum = T{};
            for (u64 x = 0; x < WIDTH; ++x)
            {
                auto& current = *this->get(x, y);

                current -= max;
                current = std::exp(current);
                exp_sum += current;
            }

            if(exp_sum == 0)
                FATAL_ERROR("e");

            for (u64 x = 0; x < WIDTH; ++x)
            {
                auto& current = *this->get(x, y);

                current /= exp_sum;
            }
        }
    }

    template <typename Fn>
    void apply_to_all(Fn&& fn)
    {
        for (u64 y = 0; y < HEIGHT; ++y)
            for (u64 x = 0; x < WIDTH; ++x)
                *this->get(x, y) = fn(*this->get(x, y));
    }

    // template <typename U>
    // bool multiply_element_vise(const Matrix<U>& other)
    // {
    //     if (!can_multiply_element_vise(other)) return false;

    //     return true;
    // }
};


template<typename T>
struct KVCache
{
    Matrix<T> K; // numPastToken x dim_size
    Matrix<T> V; // numPastToken x dim_size
};


// void get_QKV_projections(vector<int> X_input, Matrix Wq, Matrix Wk, Matrix Wv)
// returns Q, K, V   vectors

template<typename T>
Matrix<T> attention(const KVCache<T>& kv_cache, Matrix<T> Q)
{
    static_assert(std::is_floating_point_v<T>, "attention requires floating point type");
    const auto dim_size = Q.get_width();
    const T div_by_sqrt_dim_size = T(1) / std::sqrt(static_cast<T>(dim_size));

    Q.transpose();
    // 1 x d   ->   d x 1

    // KVCache already has values from CURRENT TOKEN //
    auto attention_vector = kv_cache.K.multiply_row_by_column(Q);
    //        T x 1                T x d                    d x 1

    // divide by sqrt(dim_size) //
    attention_vector.apply_to_all([div_by_sqrt_dim_size](T v){ return v * div_by_sqrt_dim_size; });

    // softmax on the attention_vector //
    attention_vector.softmax_in_column();

    // multiply whole V of PastToken by scaling factor -> vector with weighted sum of each dimention //
    attention_vector.transpose();
    // T x 1   ->   1 x T

    auto weighted_sum_vector = attention_vector.multiply_row_by_column(kv_cache.V);
    //         1 x d                 1 x T                                    T x d

    return weighted_sum_vector;
}

template<typename T>
Matrix<T> flash_attention(const KVCache<T>& kv_cache, Matrix<T> Q)
{
    static_assert(std::is_floating_point_v<T>, "attention requires floating point type");
    const auto dim_size = Q.get_width();
    const T div_by_sqrt_dim_size = T(1) / std::sqrt(static_cast<T>(dim_size));

    Q.transpose();
    // 1 x d   ->   d x 1





    // Q    d x 1
    // K    T x d
    // V    T x d


    // chopping K, V into blocks -> std::span
    // we devide whole T into smaller chunks


    // zajmujemy całe GPU - tym tilem, równolegle go przetwarzamy - potem następny
    //                                                            - czyli pętla po tilach

    for()
    {

        
    }















    // KVCache already has values from CURRENT TOKEN //
    auto attention_vector = kv_cache.K.multiply_row_by_column(Q);
    //        T x 1                T x d                    d x 1

    // divide by sqrt(dim_size) //
    attention_vector.apply_to_all([div_by_sqrt_dim_size](T v){ return v * div_by_sqrt_dim_size; });

    // softmax on the attention_vector //
    attention_vector.softmax_in_column();

    // multiply whole V of PastToken by scaling factor -> vector with weighted sum of each dimention //
    attention_vector.transpose();
    // T x 1   ->   1 x T

    auto weighted_sum_vector = attention_vector.multiply_row_by_column(kv_cache.V);
    //         1 x d                 1 x T                                    T x d

    return weighted_sum_vector;
}



