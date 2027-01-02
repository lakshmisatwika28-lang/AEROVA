\# AEROVA



!\[CI](https://github.com/lakshmisatwika28-lang/AEROVA/actions/workflows/ci.yml/badge.svg)



AI-powered flood impact intelligence system. It finds flooded areas in Sentinel-1 radar satellite images, estimates which roads and buildings may be affected, and produces an AI-written report based on verified numbers.



\*\*Project overview (PDF):\*\* \[docs/AEROVA\_Project\_Overview.pdf](docs/AEROVA\_Project\_Overview.pdf)



## Status

- v0.1.0: repository, tests, automatic checks (CI)
- v0.2.0: trained U-Net beats the Otsu baseline (IoU 0.629 vs 0.231 on the test split, see [docs/eval_reports/unet_vs_otsu.md](docs/eval_reports/unet_vs_otsu.md))
- Next: flood map with roads and buildings, then the AI report (see [docs/progress.md](docs/progress.md))
- Live demo: coming later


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

