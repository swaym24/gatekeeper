# xray: held-out test set (228 images, patients never seen in training)

| Metric | Value |
| --- | --- |
| Macro-F1 | 0.971 (95% range 0.947 to 0.990) |
| Accuracy | 0.965 (95% range 0.939 to 0.987) |
| Calibration error (ECE) before / after temperature scaling | 0.106 / 0.033 (T=0.71) |
| Auto-accepted at confidence >= 0.7 | 94% |
| Accuracy on auto-accepted | 0.986 |
| Sent to human review | 13 (catching 5 of 8 errors) |
| BodyPartExamined filled | 0% |
| Header disagrees with truth | header empty |

## Per class

| class | precision | recall | f1 | support |
| --- | --- | --- | --- | --- |
| Chest | 0.971 | 0.990 | 0.981 | 103.000 |
| Foot | 1.000 | 1.000 | 1.000 | 16.000 |
| Hand | 1.000 | 1.000 | 1.000 | 15.000 |
| Knee | 1.000 | 1.000 | 1.000 | 14.000 |
| Other | 0.969 | 0.838 | 0.899 | 37.000 |
| Pelvis | 0.929 | 1.000 | 0.963 | 13.000 |
| Shoulder | 1.000 | 1.000 | 1.000 | 6.000 |
| Skull | 1.000 | 1.000 | 1.000 | 5.000 |
| Spine | 0.857 | 0.947 | 0.900 | 19.000 |

## Most confused pairs

- Other predicted as Spine: 3
- Other predicted as Chest: 2
- Chest predicted as Other: 1
- Other predicted as Pelvis: 1
- Spine predicted as Chest: 1