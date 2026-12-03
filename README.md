\# AEROVA



!\[CI](https://github.com/lakshmisatwika28-lang/AEROVA/actions/workflows/ci.yml/badge.svg)



AI-powered flood impact intelligence system. It finds flooded areas in Sentinel-1 radar satellite images, estimates which roads and buildings may be affected, and produces an AI-written report based on verified numbers.



\*\*Project overview (PDF):\*\* \[docs/AEROVA\_Project\_Overview.pdf](docs/AEROVA\_Project\_Overview.pdf)



\## Status



\- v0.1.0 done: repository, folder structure, tests, automatic checks (CI)

\- Next: Otsu baseline and evaluation metrics (see \[docs/progress.md](docs/progress.md))

\- Live demo: coming later



\## Setup



Requires Python 3.13. From the project root in cmd:



```

python -m venv .venv

.venv\\Scripts\\activate

pip install -r requirements.txt

pytest -v

```



The tests need a sample satellite chip. Download steps are in \[data/README.md](data/README.md). Without it, the data tests are skipped.



\## Documentation



\- \[Progress tracker](docs/progress.md)

\- \[AI usage log](docs/ai\_usage.md)

\- \[Architecture decision record](docs/decisions/001-architecture.md)

