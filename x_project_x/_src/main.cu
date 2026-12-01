#include "initial_tests.cuh"
#include "multidim_array.cuh"


#ifdef BUILD_EXECUTABLE
int main(int argc, char* argv[])
{
    startup_stuff();

    // test_gpu();
    // test_omp();


    Matrix<int> arr1;
    arr1.init_sizes(2, 2);

    *(arr1.get(0, 0)) = 1;     *(arr1.get(1, 0)) = 0;
    *(arr1.get(0, 1)) = 0;     *(arr1.get(1, 1)) = 1;



    Matrix<int> arr2;
    arr2.init_sizes(2, 2);

    *(arr2.get(0, 0)) = 1;     *(arr2.get(1, 0)) = 2;
    *(arr2.get(0, 1)) = 3;     *(arr2.get(1, 1)) = 4;



    time_stamp("Start");
    auto arrOut = arr2.multiply_row_by_column(arr1);
    time_stamp("Stop");

    arr1.show();
    arr2.show();
    (*arrOut).show();




    arr1.transpose();




    // KV cache //


    // potrzebuję 2 wektorów per token //
    // -> Q
    // -> V




    return 0;
}
#endif