# Contributing

Open an [issue](https://github.com/StaffeToxic/qpso-wec-layout/issues) before a large change. Small fixes can go straight to a pull request.

## Setup

```bash
pip install -r requirements.txt
python -m pytest -q
```

The tests use analytic surfaces and need no dataset.

## Reporting results

- Cross-check any gain against a second model. A gain seen only by the model being optimized is not reported as an improvement.
- State the dataset, seeds and starting layout, and commit the raw output under `results/`.
- Do not commit the `.db` or `.csv` datasets.

Use [Conventional Commits](https://www.conventionalcommits.org/) in English, with one logical change per pull request.
