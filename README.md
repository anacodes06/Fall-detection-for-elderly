# Pre-Impact Fall Detection with CNN-ViT Knowledge Distillation

A wearable fall detector that flags a fall **while it is happening, before the body hits the ground**, so a protection
device (for example an airbag) has time to act. It reproduces and extends
[PreFallKD](https://doi.org/10.1109/ICASSP49357.2023.10094979) (ICASSP 2023): a Vision Transformer **teacher** is distilled into a
tiny 1D-CNN **student** (59,077 parameters) that is small enough to run on a microcontroller (ESP32-S3).

## How it works
- **Input:** 0.5 s windows (50 samples at 100 Hz) of 3-axis acceleration and 3-axis angular velocity from a waist-worn IMU.
- **Output:** probability that the window belongs to a *pre-impact fall* (from fall onset until ground impact).
- **Training:** the teacher (ViT-tiny, 250,690 parameters) is trained first; the student then learns from the true labels
  (focal loss) and from the teacher's soft predictions (KL divergence), with the teacher's weight falling from 1 to 0.
- **Evaluation:** subject-wise 5-fold protocol (no subject appears in two roles), event-level metrics, and a decision
  threshold chosen on validation subjects only.

## Results
KFall, 6 channels (acceleration + gyroscope), young and elderly subjects, 5 folds, test subjects held out:

| Student | Falls detected | F1 | Mean warning before impact |
|---|---|---|---|
| With distillation | **89.8%** (SD 2.0) | **83.9** | **569 ms** |
| Without distillation | 84.8% (SD 2.4) | 80.9 | 554 ms |

- Distillation improved recall on every fold (+2.3 to +6.8 points); false alarms were about the same (574 vs 582 over all folds).
- 85% of falls leave at least 333 ms of warning (the airbag inflation time cited by the paper).
- Applied unchanged to SisFall (a different sensor), the student reaches an area under the recall curve of 0.98, but
  decision thresholds do **not** transfer between sensors and must be recalibrated on your own data.
- Student size: about 59 KB of weights in int8 (236 KB in float32) and 0.37 million multiply-accumulates per decision.

These are single-seed results and use 6 channels, so they are not directly comparable with the paper's numbers.
SisFall has no fall-onset labels; the ones used here are derived from acceleration peaks, so compare models rather than
absolute numbers on that dataset.

## Repository contents
| File | Purpose |
|---|---|
| `data_prep.py`, `sisfall_adapter.py`, `own_data_adapter.py` | Build windows from KFall, SisFall, or your own recordings |
| `models.py`, `utils_6.py`, `thresholds.py` | ViT teacher, CNN student, losses, augmentation, event-level metrics |
| `train_teacher_6ch.py`, `train_student_6ch.py` | Training (all hyperparameters are command-line flags) |
| `select_threshold.py`, `extract_fold_test_6ch.py` | Threshold selection and evaluation |
| `remap_check.py` | Checks that your IMU axes match the training frame |
| `export_student.py`, `student_infer.c/.h`, `test_student.c` | Export the student to plain C and verify it on a PC |
| `eval_main.c`, `eval_trials_on_device.py` | ESP32-S3 firmware and an on-device evaluation client |

## Quick start
```bash
pip install -r requirements.txt

python data_prep.py --kfall_root <KFall folder> --out kfall_windows.npz --channels 6 --include_elder
python train_teacher_6ch.py --data kfall_windows.npz --fold 0 --out teacher_fold0.pt
python train_student_6ch.py --data kfall_windows.npz --fold 0 --teacher teacher_fold0.pt --out student_fold0.pt
python select_threshold.py --data kfall_windows.npz --fold 0 --model student --ckpt student_fold0.pt --norm_from teacher_fold0.pt

# export to C and check it against the PyTorch model
python export_student.py --ckpt student_fold0.pt --thr <threshold> --out_dir firmware
cd firmware && gcc -O2 -std=c99 -Wall -o test_student test_student.c student_infer.c -lm && ./test_student   # prints PASS
```

## Sensor axes
The model expects the KFall frame: X = wearer's right, Y = up, Z = backward (out of the back), gyroscope in deg/s. KFall's
accelerometer reports the gravity vector (about -1 g on Y when standing), the opposite sign of a typical MEMS
accelerometer, so raw data from a board such as the MPU-6050 must be remapped and its accelerometer negated. This was
inferred from the dataset's sensor figure and the data; verify your own mounting with `check_axes.py` before trusting results.

## Datasets
The data is not included. Request KFall from its authors (its terms restrict redistribution) and obtain SisFall from its
authors' published sources, and follow their licences.

## Limitations and next steps
- One training seed per configuration; seed-to-seed variation has not been measured.
- On-device timing, power and a calibrated threshold for your own sensor still need measuring.
- Planned: retrain with recordings from the target sensor, int8 quantization, and IMU-vision fusion that falls back to the IMU when the camera is occluded.

## Credits
Based on *PreFallKD: Pre-Impact Fall Detection via CNN-ViT Knowledge Distillation* (Chi et al., ICASSP 2023) and its public
code. Datasets: KFall (Yu, Jang, Xiong, 2021) and SisFall (Sucerquia, Lopez, Vargas-Bonilla, 2017). Distillation follows
Hinton, Vinyals and Dean (2015).

## Licence
Code written for this project is released under the MIT licence (see LICENSE). It builds on the paper by Chi et al.; methods and ideas are reused from the PREFALLKD repository by brianchi0607; datasets are not included and remain under their own terms.
