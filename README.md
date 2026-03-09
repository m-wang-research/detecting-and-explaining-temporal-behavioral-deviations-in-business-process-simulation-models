# Detecting and Explaining Temporal Behavioral Deviations in Business Process Simulation Models

This repository contains the code and documentation for the evaluation used in the paper. The pipeline reads prepared synthetic and real event logs, runs the assessment, and writes report summaries and figures.

## Code Layout

- `scripts/main.py`: run assessment and figure generation
- `scripts/assessment.py`: build summaries from synthetic and real logs
- `scripts/reports.py`: build figures and tables from report summaries
- `scripts/preparation.py`: split logs into train and test sets
- `scripts/feature_extraction.py`: extract time features
- `scripts/training.py`: fit the classifier and compute SHAP values
- `scripts/configs/`: synthetic experiment settings

## Input Data

The code reads prepared input data from the project data directory.

Synthetic logs (generated with `simpn`: https://github.com/bpogroup/simpn):

```text
data/synthetic/travel_agency_simpn/
```

Real logs:

```text
data/real/
  bpic_2012/
  bpic_2017/
```

## Quick Start

Run assessment with existing inputs:

```bash
python scripts/main.py \
  --synthetic-input-dir data/synthetic/travel_agency_simpn \
  --real-input-dir data/real
```

Run synthetic only:

```bash
python scripts/main.py \
  --synthetic \
  --synthetic-input-dir data/synthetic/travel_agency_simpn
```

Run real only:

```bash
python scripts/main.py \
  --real \
  --real-input-dir data/real
```

## Reproducing the Supplementary Results

The supplementary document is:

- `docs/supplementary_material.pdf`

To regenerate its summaries and figures with the current input set:

```bash
python scripts/main.py \
  --synthetic-input-dir data/synthetic/travel_agency_simpn \
  --real-input-dir data/real
```

The generated report files will be written to:

```text
results/reports/
```

The generated figures will be written to:

```text
results/figures/<timestamp>/
```

## Main Options

`main.py`

- `--synthetic`
- `--real`
- `--report`
- `--synthetic-input-dir`
- `--real-input-dir`
- `--num-runs`
- `--seed`
- `--catboost-iterations`
- `--catboost-depth`
- `--include-experiments`

## Outputs

Assessment outputs:

- `results/reports/summary_synthetic_<timestamp>.xlsx`
- `results/reports/summary_real_bpic12_<timestamp>.xlsx`
- `results/reports/summary_real_bpic17_<timestamp>.xlsx`
- `results/reports/report_synthetic_<timestamp>.xlsx`
- `results/reports/report_real_bpic12_<timestamp>.xlsx`
- `results/reports/report_real_bpic17_<timestamp>.xlsx`
- `results/reports/repro_params_<timestamp>.json`

Figure outputs:

- `results/figures/<timestamp>/`
