# Demo studies (presenter only)

All from the held-out test split. The dataset leaves BodyPartExamined blank, so blank headers are filled with the true body part to simulate a hospital that records it. Two studies are planted to fail: a wrong header and a deleted header.

| File | True body part | Change made | Header now says |
| --- | --- | --- | --- |
| study_01.dcm | Foot | empty header filled with true body part (simulated) | FEET |
| study_02.dcm | Hand | empty header filled with true body part (simulated) | WRIST |
| study_03.dcm | Pelvis | empty header filled with true body part (simulated) | PELVIS |
| study_04.dcm | Other | empty header filled with true body part (simulated) | OTHERS |
| study_05.dcm | Skull | empty header filled with true body part (simulated) | SINUS |
| study_06.dcm | Shoulder | empty header filled with true body part (simulated) | SHOULDER |
| study_07.dcm | Hand | header deleted | (empty) |
| study_08.dcm | Knee | empty header filled with true body part (simulated) | KNEE |
| study_09.dcm | Spine | empty header filled with true body part (simulated) | LUMBARSPINE |
| study_10.dcm | Chest | empty header filled with true body part (simulated) | CHEST |
| study_11.dcm | Knee | header set to CHEST | CHEST |
