/* PreFallKD student (1D-CNN) inference in plain C - no dynamic memory, no libraries except <math.h>.
 *
 * Input : x[STU_WIN][STU_IN_CH]  one window, time-major, RAW physical units:
 *         columns = accX, accY, accZ (g), gyroX, gyroY, gyroZ (deg/s), at 100 Hz, STU_WIN = 50 samples (0.5 s).
 *         (If the export used --norm_from, normalization is already folded into the weights: still feed raw values.)
 * Output: probability of "pre-impact fall" in 0..1. Compare it with STU_THRESHOLD (or your own calibrated value).
 *
 * Not thread-safe: it uses static working buffers (about 25 KB for the default model).
 */
#ifndef STUDENT_INFER_H
#define STUDENT_INFER_H
#include "student_weights.h"

#ifdef __cplusplus
extern "C" {
#endif
float student_predict(const float x[STU_WIN][STU_IN_CH]);
void  student_logits(const float x[STU_WIN][STU_IN_CH], float out[2]);
#ifdef __cplusplus
}
#endif
#endif
