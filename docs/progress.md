\# AEROVA Progress Tracker



Last updated: 2026-12-05



\## Completed

\- v0.1.0: repository, folder structure, tracking docs, tests, CI

\- Segmentation scores (precision, recall, IoU, Dice) with unit tests

\- Function that counts TP, FP, FN while ignoring pixels with no radar or no label, with tests

\- Test split chips downloaded (90 listed, 182 .tif files in data/raw including 2 Bolivia files)

\- Otsu baseline evaluated on the test split (see docs/eval\_reports/otsu\_baseline.md)



\## Current milestone

Week 1 wrap-up, then Week 2: U-Net



\## Key result so far

Otsu baseline, pooled over 88 scored test chips: IoU 0.231, Dice 0.376, precision 0.253, recall 0.729.

Median per-chip IoU is only 0.051. The first Bolivia chip (IoU 0.80) was an unusually easy case.



\## Next tasks

\- \[ ] Learn how a neural network sees an image (explanation before code)

\- \[ ] Build a data loader that serves chips to PyTorch

\- \[ ] Build and train a small U-Net

\- \[ ] Score it with the same code and compare with Otsu on the same test chips



\## Known issues

\- CI skips the 3 data tests because the data is not on GitHub

\- Git sometimes shows "Deletion of directory failed" on Windows. It is harmless, answer n

\- Otsu per-chip IoU is 0 on chips with no water, by definition of our scoring

\- Early commit messages do not follow the type: description style



\## Notes

\- Label -1 means no data and is always excluded from scores

\- Evaluation uses the official Sen1Floods11 hand-labeled test list

