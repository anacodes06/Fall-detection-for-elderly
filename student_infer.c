#include <math.h>
#include "student_infer.h"

static float s_c1[STU_C1][STU_L1];   /* conv1 + PReLU            */
static float s_p1[STU_C1][STU_P1];   /* after max-pool           */
static float s_c2[STU_C2][STU_L2];   /* conv2 + PReLU            */
static float s_p2[STU_C2][STU_P2];   /* after max-pool, flattened channel-major for fc1 */

static inline float prelu(float v, float a) { return v >= 0.0f ? v : a * v; }

void student_logits(const float x[STU_WIN][STU_IN_CH], float out[2])
{
    int o, t, c, j, i;

    /* conv1 (valid) + PReLU, then max-pool by 2 */
    for (o = 0; o < STU_C1; o++) {
        for (t = 0; t < STU_L1; t++) {
            float acc = STU_B1[o];
            for (c = 0; c < STU_IN_CH; c++)
                for (j = 0; j < STU_K; j++)
                    acc += STU_W1[o][c][j] * x[t + j][c];
            s_c1[o][t] = prelu(acc, STU_A1);
        }
        for (i = 0; i < STU_P1; i++) {
            float a = s_c1[o][2 * i], b = s_c1[o][2 * i + 1];
            s_p1[o][i] = a > b ? a : b;
        }
    }

    /* conv2 (valid) + PReLU, then max-pool by 2 */
    for (o = 0; o < STU_C2; o++) {
        for (t = 0; t < STU_L2; t++) {
            float acc = STU_B2[o];
            for (c = 0; c < STU_C1; c++)
                for (j = 0; j < STU_K; j++)
                    acc += STU_W2[o][c][j] * s_p1[c][t + j];
            s_c2[o][t] = prelu(acc, STU_A2);
        }
        for (i = 0; i < STU_P2; i++) {
            float a = s_c2[o][2 * i], b = s_c2[o][2 * i + 1];
            s_p2[o][i] = a > b ? a : b;
        }
    }

    /* fc1 + PReLU, fc2 */
    {
        const float *flat = &s_p2[0][0];
        float h[STU_HIDDEN];
        for (j = 0; j < STU_HIDDEN; j++) {
            float acc = STU_FB1[j];
            for (i = 0; i < STU_C2 * STU_P2; i++) acc += STU_FW1[j][i] * flat[i];
            h[j] = prelu(acc, STU_A3);
        }
        for (o = 0; o < 2; o++) {
            float acc = STU_FB2[o];
            for (j = 0; j < STU_HIDDEN; j++) acc += STU_FW2[o][j] * h[j];
            out[o] = acc;
        }
    }
}

float student_predict(const float x[STU_WIN][STU_IN_CH])
{
    float z[2];
    student_logits(x, z);
    return 1.0f / (1.0f + expf(-(z[1] - z[0])));   /* softmax probability of class 1 */
}
