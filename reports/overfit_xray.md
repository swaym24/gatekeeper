# Memorising check: xray

| Split | Images | Accuracy | Macro-F1 | Mean confidence |
|---|---:|---:|---:|---:|
| train | 1140 | 0.986 | 0.984 | 0.89 |
| val | 228 | 0.943 | 0.927 | 0.85 |
| test | 228 | 0.965 | 0.971 | 0.86 |

**Train minus test macro-F1: +0.012**, small gap: the model generalises to new patients.

Grad-CAM: on average 32% of the model's attention falls in the outer 12% border, which is 42% of the image area (less than an even spread). The model looks mainly at the anatomy, not at corner markers or labels.

Images: learning_curve_xray.png, gradcam_xray.png
