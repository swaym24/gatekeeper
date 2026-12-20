# Datasets

All public and de-identified. Record the real counts after `preprocess` + `split` so the slides quote them.

## X-ray (Phase 1)

| | |
|---|---|
| Dataset | The UNIFESP X-Ray Body Part Classification Dataset (Kaggle, by Felipe Kitamura), the data of the *UNIFESP X-ray Body Part Classifier* competition |
| Link | https://www.kaggle.com/datasets/felipekitamura/unifesp-xray-bodypart-classification |
| Content | 2,481 DICOM X-rays (1,738 labelled in `train.csv`, 743 unlabelled in `test/`), already downsized to 256 x 256, from a Brazilian university hospital, `train.csv` with `SOPInstanceUID` and `Target` (one or more class ids per image), files named `<SOPInstanceUID>-c.dcm` |
| Labels | 22 ids: 0 Abdomen, 1 Ankle, 2 Cervical Spine, 3 Chest, 4 Clavicles, 5 Elbow, 6 Feet, 7 Finger, 8 Forearm, 9 Hand, 10 Hip, 11 Knee, 12 Lower Leg, 13 Lumbar Spine, 14 Others, 15 Pelvis, 16 Shoulder, 17 Sinus, 18 Skull, 19 Thigh, 20 Thoracic Spine, 21 Wrist |
| Our classes | Chest; Spine (cervical, thoracic, lumbar); Skull (skull, sinus); Pelvis (pelvis, hip); Shoulder (shoulder, clavicles); Hand (hand, wrist, finger); Knee; Foot (feet, ankle); Other (everything else). See `src/labels.py` and `reports/eda_xray/label_mapping.csv` |
| Why | Real DICOM with real headers, radiologist-reviewed labels, covers every X-ray class the brief names |
| Size | 256 MB zip |
| Licence | CC BY-NC-SA 4.0 (non-commercial use with attribution) |
| Images used | 1,606 single-label images: Chest 724, Other 261, Spine 131, Foot 111, Hand 109, Knee 102, Pelvis 86, Shoulder 49, Skull 33 (22x imbalance) |
| Dropped | 132 multi-label images; 743 unlabelled test images; near-duplicates: (fill in from split output) |

**Optional unseen-hospital test:** VinDr-BodyPartXR (https://vindr.ai/datasets/bodypartxr, 16,093 DICOMs, data-use agreement required). Used only for testing, never for training.

## CT and MRI (Phase 2 and 3): to confirm before downloading

Some sources named in the game plan are very large: the RSNA Intracranial Hemorrhage set, for example, is hundreds of GB.
Before Phase 2 we pick, for each region, a source of at most a few GB of DICOM series with patient IDs.
The pipeline (`preprocess series`) accepts any folder of DICOM files for one region, nested or flat.

## Assumptions (slide 2.1)

1. One image or series shows one body part. UNIFESP images with two or more labels are dropped and counted.
2. The ground truth is the dataset's label, never the DICOM header. The header is what we audit.
3. Two images belong to the same person if they share a PatientID **or** a StudyInstanceUID. This person never crosses splits.
4. Near-duplicates (perceptual hash within 4 of 64 bits) are removed before the split, keeping the first copy.
5. X-ray intensity: modality LUT, then VOI LUT/window from the header, then a 0.5-99.5 percentile stretch. MONOCHROME1 is inverted.
6. CT uses three fixed windows as colour channels: brain 40/80, soft tissue 40/400, bone 400/1800 HU.
7. MRI is normalised per image to its 1-99 percentile range; sequence type (T1/T2/FLAIR) is not modelled.
8. Images are padded to square before resizing, so anatomy keeps its shape.
