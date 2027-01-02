\# AEROVA Progress Tracker



Last updated: 2027-01-02



\## Completed

\- v0.1.0: repository, folder structure, tracking docs, tests, CI

\- Week 1: scoring code, mask-to-counts function, Otsu baseline on the test split

\- Week 2: PyTorch data pipeline, U-Net (ConvBlock, DownBlock, UpBlock, UNet), masked loss, training step, epoch and validation functions, training and evaluation scripts, all with tests

\- U-Net trained for 20 epochs on 252 chips (best epoch 14, about 31 minutes on a CPU) and scored on the test split



\## Key result

Pooled over the test chips, on the same pixels:



| | Precision | Recall | IoU | Dice |

|---|---|---|---|---|

| Otsu | 0.253 | 0.729 | 0.231 | 0.376 |

| U-Net | 0.759 | 0.786 | 0.629 | 0.772 |



Full details and limitations: docs/eval\_reports/unet\_vs\_otsu.md



\## Current milestone

v0.2.0: trained U-Net beats the Otsu baseline



\## Next tasks

\- \[ ] Decide direction: improve dry-scene behavior, or start the map and infrastructure impact step

\- \[ ] Score the held-out Bolivia chips (generalization to a new region)



\## Known issues

\- One training run with one seed, decision threshold and learning rate not tuned

\- U-Net still makes many false alarms on chips with almost no water

\- CI skips the data tests and the PyTorch tests (the robot has neither)

\- The network only works on sizes divisible by 8 (512 is fine)

\- Git sometimes shows "Deletion of directory failed" on Windows. It is harmless, answer n



\## Notes

\- Label -1 and pixels without radar are excluded from every score and from the loss

\- The trained weights are not stored in the repository

