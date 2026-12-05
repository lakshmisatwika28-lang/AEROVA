\# AI Usage Log



An honest record, per milestone, of what AI generated, what I reviewed or corrected, and what I decided.



\## Milestone v0.1.0: Repository Foundation



\### What AI generated

\- The initial architecture plan and project overview PDF

\- Draft contents of .gitignore, requirements.txt and the folder structure

\- Draft git commands and explanations



\### What I reviewed or corrected

\- Ran every command myself and checked the output

\- Found and fixed a pasted multi-line command that split in cmd

\- Moved the repo out of OneDrive after hitting a "file in use" error



\### Engineering decisions I made

\- Chose plain React (JavaScript, no TypeScript, no Streamlit) for the frontend

\- Named the project AEROVA

\- Chose a pull-request workflow with short-lived feature branches





\## Week 1: Otsu baseline and metrics



\### What AI generated

\- Draft code for the exploration, histogram, Otsu, agreement and evaluation scripts

\- Draft code and tests for the scores and the mask-to-counts functions

\- Draft text of the Otsu evaluation report



\### What I reviewed or corrected

\- Ran every script myself and read the outputs

\- Fixed the pytest import error by adding pytest.ini

\- Fixed a ruff import-spacing error

\- Checked the four agreement counts add up to the number of fair pixels (88,077)

\- Found that the single Bolivia chip was an easy case: the 88-chip result is much lower



\### Engineering decisions I made

\- Evaluate on the official test list, not on chips I picked

\- Exclude no-data pixels (radar NaN and label -1) from every score

\- Keep the Otsu baseline unchanged instead of tuning it



