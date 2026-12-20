# Stress test: xray_combined (228 test images)

| Altered to | Imitates | Macro-F1 | vs original | Accuracy | Sent to review (70%) |
|---|---|---:|---:|---:|---:|
| Original | the test images as they are | 0.971 | -0.000 | 0.965 | 11% |
| Darker exposure | under-exposed scanner setting | 0.938 | -0.033 | 0.947 | 14% |
| Brighter exposure | over-exposed scanner setting | 0.930 | -0.041 | 0.930 | 20% |
| Low contrast | older detector / different windowing | 0.968 | -0.004 | 0.961 | 17% |
| Sensor noise | noisy or low-dose acquisition | 0.904 | -0.067 | 0.934 | 54% |
| Blur | motion or lower-quality optics | 0.921 | -0.050 | 0.939 | 31% |
| Low resolution | image downsized to 96 px by a viewer or PACS | 0.924 | -0.048 | 0.943 | 31% |
| JPEG compression | heavily compressed export | 0.930 | -0.042 | 0.952 | 25% |
| Rotated 10° | patient positioned at an angle | 0.942 | -0.029 | 0.952 | 14% |
| Zoomed in 85% | tighter collimation / cropping | 0.979 | +0.008 | 0.974 | 14% |

Largest drop: **Sensor noise** (macro-F1 -0.067). Where the score drops, the share sent to human review rises, so the safety net catches more of the uncertain cases. Fix for deployment: add this change to training augmentation and validate on the new site's data before going live.
