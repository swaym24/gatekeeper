# xray_robust: held-out test set (228 images, patients never seen in training)

| Metric | Value |
| --- | --- |
| Macro-F1 | 0.918 (95% range 0.849 to 0.964) |
| Accuracy | 0.943 (95% range 0.908 to 0.969) |
| Calibration error (ECE) before / after temperature scaling | 0.088 / 0.051 (T=0.80) |
| Auto-accepted at confidence >= 0.7 | 93% |
| Accuracy on auto-accepted | 0.976 |
| Sent to human review | 16 (catching 8 of 13 errors) |
| BodyPartExamined filled | 0% |
| Header disagrees with truth | header empty |

## Per class

| class | precision | recall | f1 | support |
| --- | --- | --- | --- | --- |
| Chest | 0.971 | 0.981 | 0.976 | 103.000 |
| Foot | 1.000 | 0.938 | 0.968 | 16.000 |
| Hand | 0.938 | 1.000 | 0.968 | 15.000 |
| Knee | 1.000 | 1.000 | 1.000 | 14.000 |
| Other | 0.912 | 0.838 | 0.873 | 37.000 |
| Pelvis | 0.917 | 0.846 | 0.880 | 13.000 |
| Shoulder | 1.000 | 0.833 | 0.909 | 6.000 |
| Skull | 0.625 | 1.000 | 0.769 | 5.000 |
| Spine | 0.900 | 0.947 | 0.923 | 19.000 |

## Most confused pairs

- Other predicted as Chest: 2
- Other predicted as Spine: 2
- Pelvis predicted as Other: 2
- Chest predicted as Other: 1
- Chest predicted as Skull: 1