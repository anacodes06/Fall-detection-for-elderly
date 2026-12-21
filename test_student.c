/* Host-side check: runs the exported C model on test_vectors.h and compares with the PyTorch-side expected values.
 * Build:  gcc -O2 -std=c99 -Wall -o test_student test_student.c student_infer.c -lm
 * Run  :  ./test_student        (exit code 0 = pass)
 */
#include <stdio.h>
#include <math.h>
#include "student_infer.h"
#include "test_vectors.h"

int main(void)
{
    double max_err = 0.0, sum_err = 0.0;
    int flips = 0, i;
    for (i = 0; i < TV_N; i++) {
        float p = student_predict(TV_X[i]);
        double e = fabs((double)p - (double)TV_P[i]);
        if (e > max_err) max_err = e;
        sum_err += e;
        if ((p >= STU_THRESHOLD) != (TV_P[i] >= STU_THRESHOLD)) flips++;
    }
    printf("windows: %d | max |p_C - p_expected| = %.2e | mean = %.2e | decisions that differ at threshold %.4f: %d\n",
           TV_N, max_err, sum_err / TV_N, (double)STU_THRESHOLD, flips);
    printf("model: %d MACs per inference, window %d x %d channels\n", STU_MACS, STU_WIN, STU_IN_CH);
    if (max_err < 1e-4 && flips == 0) { printf("PASS\n"); return 0; }
    printf("FAIL\n");
    return 1;
}
