# Stress test: xray_robust (228 test images)

| Altered to | Imitates | Macro-F1 | vs original | Accuracy | Sent to review (70%) |
|---|---|---:|---:|---:|---:|
| Original | the test images as they are | 0.918 | -0.000 | 0.943 | 11% |
| Darker exposure | under-exposed scanner setting | 0.896 | -0.023 | 0.934 | 15% |
| Brighter exposure | over-exposed scanner setting | 0.928 | +0.010 | 0.939 | 20% |
| Low contrast | older detector / different windowing | 0.938 | +0.020 | 0.943 | 15% |
| Sensor noise | noisy or low-dose acquisition | 0.945 | +0.026 | 0.965 | 12% |
| Blur | motion or lower-quality optics | 0.898 | -0.021 | 0.943 | 15% |
| Low resolution | image downsized to 96 px by a viewer or PACS | 0.948 | +0.029 | 0.956 | 15% |
| JPEG compression | heavily compressed export | 0.953 | +0.034 | 0.965 | 15% |
| Rotated 10° | patient positioned at an angle | 0.937 | +0.018 | 0.956 | 12% |
| Zoomed in 85% | tighter collimation / cropping | 0.953 | +0.035 | 0.947 | 11% |

Largest drop: **Darker exposure** (macro-F1 -0.023). Where the score drops, the share sent to human review rises, so the safety net catches more of the uncertain cases. Fix for deployment: add this change to training augmentation and validate on the new site's data before going live.
