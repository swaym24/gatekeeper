# EDA: xray

- 1596 images from 742 people/groups, 9 classes
- Largest class Chest (717), smallest Skull (33): imbalance 21.7x
- BodyPartExamined filled in 0% of images; where filled, it agrees with the true label nan% of the time
- Grouping for the split used: {'PatientID': 1596}

## Header fields filled

| Field | Filled |
| --- | --- |
| PatientID | 100% |
| StudyInstanceUID | 100% |
| SeriesInstanceUID | 100% |
| SOPInstanceUID | 100% |
| Modality | 100% |
| BodyPartExamined | 0% |
| SeriesDescription | 100% |
| StudyDescription | 100% |
| ProtocolName | 0% |
| Rows | 100% |
| Columns | 100% |
| PixelSpacing | 97% |
| SliceThickness | 0% |
| PhotometricInterpretation | 100% |
| ViewPosition | 0% |
| PatientSex | 0% |
| PatientAge | 3% |
| Manufacturer | 0% |
| InstanceNumber | 100% |

## Class counts

| Class | test | train | val | total |
| --- | --- | --- | --- | --- |
| Chest | 103 | 512 | 102 | 717 |
| Other | 37 | 186 | 38 | 261 |
| Spine | 19 | 92 | 19 | 130 |
| Foot | 16 | 78 | 15 | 109 |
| Hand | 15 | 78 | 16 | 109 |
| Knee | 14 | 74 | 14 | 102 |
| Pelvis | 13 | 61 | 12 | 86 |
| Shoulder | 6 | 36 | 7 | 49 |
| Skull | 5 | 23 | 5 | 33 |