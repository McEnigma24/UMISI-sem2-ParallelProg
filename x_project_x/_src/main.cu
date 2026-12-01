#include "initial_tests.cuh"











#include "multidim_array.cuh"


#ifdef BUILD_EXECUTABLE
int main(int argc, char* argv[])
{
    startup_stuff();

    // test_gpu();
    // test_omp();

    Matrix<float> arr;
    arr.set_dimensions(2, 3, 4);

    for (int i = 0; i < arr.get_width(); i++)
    {
        for (int j = 0; j < arr.get_height(); j++)
        {
            for (int k = 0; k < arr.get_depth(); k++)
            {
                arr.get(i, j, k) = float(i + j + k);
            }
        }
    }





    return 0;
}
#endif