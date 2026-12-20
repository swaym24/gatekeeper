# Stress test: xray (228 test images)

| Altered to | Imitates | Macro-F1 | vs original | Accuracy | Sent to review (70%) |
|---|---|---:|---:|---:|---:|
| Original | the test images as they are | 0.967 | -0.000 | 0.961 | 11% |
| Darker exposure | under-exposed scanner setting | 0.907 | -0.060 | 0.925 | 15% |
| Brighter exposure | over-exposed scanner setting | 0.906 | -0.061 | 0.917 | 21% |
| Low contrast | older detector / different windowing | 0.953 | -0.014 | 0.947 | 19% |
| Sensor noise | noisy or low-dose acquisition | 0.586 | -0.381 | 0.610 | 69% |
| Blur | motion or lower-quality optics | 0.802 | -0.165 | 0.833 | 45% |
| Low resolution | image downsized to 96 px by a viewer or PACS | 0.760 | -0.207 | 0.825 | 39% |
| JPEG compression | heavily compressed export | 0.863 | -0.104 | 0.895 | 35% |
| Rotated 10° | patient positioned at an angle | 0.923 | -0.044 | 0.943 | 17% |
| Zoomed in 85% | tighter collimation / cropping | 0.938 | -0.029 | 0.934 | 22% |

Largest drop: **Sensor noise** (macro-F1 -0.381). Where the score drops, the share sent to human review rises, so the safety net catches more of the uncertain cases. Fix for deployment: add this change to training augmentation and validate on the new site's data before going live.
