#include <stdio.h>
#include <math.h>
#include <omp.h>

double func(double x) {
    return (1.0 - exp(0.7 / x)) / (2.0 + x);
}

double run(int threads)
{
    omp_set_num_threads(threads);

    double t = omp_get_wtime();

    const double eps = 1E-5;
    const double a = 1.0;
    const double b = 2.0;
    const int n0 = 100000000;

    double sq[2];

    #pragma omp parallel
    {
        int n = n0, k;
        double delta = 1;

        for (k = 0; delta > eps; n *= 2, k ^= 1)
        {
            double h = (b - a) / n;
            double s = 0.0;
            sq[k] = 0;

            #pragma omp barrier
            #pragma omp for nowait
            for (int i = 0; i < n; i++)
                s += func(a + h * (i + 0.5));

            #pragma omp atomic
            sq[k] += s * h;

            #pragma omp barrier

            if (n > n0)
                delta = fabs(sq[k] - sq[k ^ 1]) / 3.0;
        }
    }

    t = omp_get_wtime() - t;
    printf("Threads: %d | Result: %.10f | Time: %.4f sec\n",
           threads, sq[0] * sq[0], t);

    return t;
}

int main()
{
    printf("Numerical integration test\n");

    int threads_list[] = {1, 2, 4, 8};

    double t1 = 0;

    for (int i = 0; i < 4; i++)
    {
        double t = run(threads_list[i]);

        if (threads_list[i] == 1)
            t1 = t;
    }

    printf("\nSpeedup:\n");
    for (int i = 0; i < 4; i++)
    {
        double t = run(threads_list[i]);
        printf("%d threads: speedup = %.2f\n",
               threads_list[i], t1 / t);
    }

    return 0;
}