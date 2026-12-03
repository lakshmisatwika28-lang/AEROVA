\# AEROVA Progress Tracker



Last updated: 2026-12-03



\## Completed

\- Project planning and overview (docs/AEROVA\_Project\_Overview.pdf)

\- Repository, README, folder structure, .gitignore (PR #1)

\- Python environment with pinned dependencies

\- Tracking docs: progress, AI usage log, ADR 001 (PR #2)

\- Sample Sen1Floods11 chip downloaded and verified with 3 passing tests (PR #3)

\- GitHub Actions CI: lint and tests on every pull request (PR #4)



\## Current milestone

v0.1.0: Repository Foundation (finishing: tag and README review)



\## Next milestone

Week 1: Otsu baseline and evaluation metrics (IoU, Dice, precision, recall)



\## Known issues

\- CI skips the 3 data tests because the sample chip is not on GitHub

\- Harmless rasterio shutdown error on Python 3.13 when files are opened without "with"

\- Early commit messages do not follow the type: description style



\## Notes

\- Label value -1 means "no data". About 66% of the sample chip is -1.

