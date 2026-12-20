# Metadata vs image: xray (test set, 228 cases)

| Model | Macro-F1 | Accuracy |
| --- | --- | --- |
| Image model (pixels only) | 0.971 | 0.965 |
| Header: technical fields | 0.080 | 0.110 |
| Header: body-part and description text | 0.069 | 0.452 |
| Header: all fields | 0.089 | 0.149 |
| Image + technical header | 0.987 | 0.982 |
| Image + header text | 0.971 | 0.965 |
| Image + all header fields | 0.987 | 0.982 |