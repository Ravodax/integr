#define _POSIX_C_SOURCE 1
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

double getrand(unsigned int *seed)
{
    return (double)rand_r(seed) / RAND_MAX;
}

double func(double x, double y)
{
    return x / (y * y);
}

int main(int argc, char **argv)
{
    const int n = 100000000;
    int threads_list[] = {1, 2, 4, 8};

    for (int t = 0; t < 4; t++)
    {
        int num_threads = threads_list[t];
        omp_set_num_threads(num_threads);

        int in = 0;
        double s = 0;

        double start = omp_get_wtime();

        #pragma omp parallel
        {
            double s_loc = 0;
            int in_loc = 0;
            unsigned int seed = omp_get_thread_num();

            #pragma omp for nowait
            for (int i = 0; i < n; i++) {

                double x = getrand(&seed);               // [0,1]
                double y = 2.0 + getrand(&seed) * 3.0;   // [2,5]

                in_loc++;
                s_loc += func(x, y);
            }

            #pragma omp atomic
            s += s_loc;

            #pragma omp atomic
            in += in_loc;
        }

        double end = omp_get_wtime();

        double v = 3.0 * in / n;
        double res = v * s / in;

        printf("Threads: %d | Time: %f sec | Result: %.10f\n",
               num_threads, end - start, res);
    }

    return 0;
}