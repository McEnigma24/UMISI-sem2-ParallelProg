#pragma once

#include "__preprocessor__.h"
#include <span>
#include <optional>

// #define BOUND_CHECKS_Multi_Dimension_View_Array(...) __VA_ARGS__
#define BOUND_CHECKS_Multi_Dimension_View_Array(...)

template <typename T_ours, typename T_others>
class Matrix
{
    u64 WIDTH;
    u64 HEIGHT;
    u64 DEPTH;
    vector<T_ours> buffer;

    bool bound_check(u64 x, u64 y, u64 z) const { return ((0 <= x && x < WIDTH) && (0 <= y && y < HEIGHT) && (0 <= z && z < DEPTH)) && bound_check(to_d1(x, y, z)); }
    bool bound_check(u64 x, u64 y) const { return ((0 <= x && x < WIDTH) && (0 <= y && y < HEIGHT)) && bound_check(to_d1(x, y)); }
    bool bound_check(u64 x) const { return (0 <= x && x < buffer.size()); }

    u64 to_d1(u64 x, u64 y, u64 z) const { return x + y * (WIDTH) + z * (WIDTH * HEIGHT); }
    u64 to_d1(u64 x, u64 y) const { return x + y * (WIDTH); }

public:
    #if 1
        Matrix() : WIDTH(0), HEIGHT(0), DEPTH(0) {}

        void set_sizes(i64 width, i64 height = 1, i64 depth = 1)
        {
            if (width <= 0) FATAL_ERROR("WIDTH set with incorrect value");
            if (height <= 0) FATAL_ERROR("HEIGHT set with incorrect value");
            if (depth <= 0) FATAL_ERROR("DEPTH set with incorrect value");

            WIDTH = width;
            HEIGHT = height;
            DEPTH = depth;

            buffer.resize(WIDTH * HEIGHT * DEPTH);
        }

        u64 get_width() const { return WIDTH; }
        u64 get_columns() const { return WIDTH; }

        u64 get_height() const { return HEIGHT; }
        u64 get_rows() const { return HEIGHT; }

        u64 get_depth() const { return DEPTH; }
        u64 get_total_number() const { return buffer.size(); }

        T_ours* get(u64 x, u64 y, u64 z)
        {
            BOUND_CHECKS_Multi_Dimension_View_Array(if (!bound_check(x, y, z)) FATAL_ERROR("accesing beyond vector bounds");)
            return &buffer[to_d1(x, y, z)];
        }

        T_ours* get(u64 x, u64 y)
        {
            BOUND_CHECKS_Multi_Dimension_View_Array(if (!bound_check(x, y)) FATAL_ERROR("accesing beyond vector bounds");)
            return &buffer[to_d1(x, y)];
        }

        T_ours* get(u64 x)
        {
            BOUND_CHECKS_Multi_Dimension_View_Array(if (!(x < buffer.size())) FATAL_ERROR("accesing beyond vector bounds");)
            return &buffer[x];
        }

        std::span<const T_ours> get_span() { return std::span<const T_ours>(buffer); }

        bool can_multiply_row_by_column(const Matrix<T_others>& other)
        {
            return this->get_columns() == other.get_rows();
        }

        bool can_multiply_element_vise(const Matrix<T_others>& other)
        {
            return (this->get_columns() == other.get_columns()) && (this->get_rows() == other.get_rows());
        }
    #endif

public:

        std::optional<Matrix<T_others>> multiply_row_by_column(const Matrix<T_others>& other)
        {
            if(not can_multiply_row_by_column) return std::nullopt_t;


        }

        void multiply_element_vise()
        {

        }
};