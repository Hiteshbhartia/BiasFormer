# BiasFormer

BiasFormer is a data-preparation pipeline for the Psych-101 dataset, designed to turn raw experiment transcripts into structured trial-level data, participant histories, and train/validation/test splits suitable for behavioral modeling and sequence learning.

This project focuses on a curated subset of seven experiments from the Psych-101 corpus, with the pipeline implemented in `run_pipeline.py`.

## Project goal

The goal is to:

- load the raw Psych-101 dataset
- identify usable experiments
- parse each transcript into structured trials
- clean malformed rows and too-short sessions
- build ordered participant histories
- create per-experiment participant-held-out train/validation/test splits
- save all intermediate and final artifacts to the `output/` directory

## Repository structure

```text
Biasformer/
├── README.md
├── run_pipeline.py
├── data/
│   └── raw/
├── output/
│   ├── experiment_summary.csv
│   ├── participant_histories.jsonl
│   ├── trials_structured.parquet
│   ├── train.csv
│   ├── val.csv
│   ├── test.csv
│   ├── train.parquet
│   ├── val.parquet
│   ├── test.parquet
│   └── README.md
└── __pycache__/
```

## Dataset source

The pipeline loads the official `marcelbinz/Psych-101` dataset from Hugging Face by default:

```python
load_dataset("marcelbinz/Psych-101")["train"]
```

If a local dataset file is available, it can also be provided via `DATA_PATH` in `run_pipeline.py`.

## Selected experiments

The project currently uses these seven experiments:

- `jansen2021dunningkruger/exp1.csv`
- `peterson2021using/exp1.csv`
- `wulff2018description/exp1.csv`
- `wulff2018sampling/exp1.csv`
- `frey2017risk/exp1.csv`
- `frey2017cct/exp1.csv`
- `ruggeri2022globalizability/exp1.csv`

These were selected because they are relevant behavioral and decision-making studies and fit the bias-focused modeling objective.

## Pipeline overview

The project pipeline is implemented in `run_pipeline.py` and contains the following stages:

### 1) Load raw data

- reads the raw Psych-101 dataset from Hugging Face or a local file
- expects the standard schema with fields like:
  - `text`
  - `experiment`
  - `participant`

### 2) Explore and summarize experiments

- groups the dataset by experiment
- counts participants per experiment
- saves the summary to `output/experiment_summary.csv`

### 3) Parse transcripts into structured trials

The pipeline detects choice markers using the pattern:

```python
CHOICE_PATTERN = re.compile(r"<<(.*?)>>([^\n]*)")
```

For each transcript, it extracts:

- instruction text
- trial state text
- chosen action
- trial outcome
- trial index

### 4) Clean the parsed data

The cleaning stage removes:

- rows with empty actions
- exact duplicate rows
- participant-experiment sessions with fewer than 3 trials
- stray whitespace artifacts from transcript parsing

The resulting file is:

- `output/trials_structured.parquet`

### 5) Build participant histories

Each participant-experiment pair is reordered by trial index and saved as a structured JSON object with:

- `experiment`
- `participant`
- `n_trials`
- ordered `trials` list

Output:

- `output/participant_histories.jsonl`

### 6) Create train/validation/test split

The pipeline performs a participant-held-out split within each experiment, preserving each experiment’s representation across splits.

Outputs:

- `output/train.csv`
- `output/val.csv`
- `output/test.csv`

Parquet versions are also saved:

- `output/train.parquet`
- `output/val.parquet`
- `output/test.parquet`

## Output schema

The main structured dataset contains the following columns:

- `experiment`
- `participant`
- `trial_index`
- `instruction`
- `state`
- `options`
- `previous_action`
- `previous_outcome`
- `current_decision`
- `outcome`

This schema is designed for sequential modeling of decision trajectories and participant behavior.

## Important implementation notes

### Experiment-level options

A key correctness fix was applied so that `options` is not built from a participant’s future actions. Instead, the code derives the option set at the experiment level to avoid leaking future information into earlier decisions.

This prevents the model from seeing actions that occur later in the same participant session when encoding earlier trials.

### Per-experiment split methodology

The split follows the reference methodology used in the underlying study design: each experiment is split separately into train/validation/test subsets by participant, rather than using a global participant split across all experiments.

This matches the paper’s experimental structure because the independent experiments are separate tasks/studies rather than a single shared participant pool.

## Running the pipeline

From the project root:

```bash
python run_pipeline.py
```

This will:

1. load the dataset
2. print the experiment summary
3. filter to the selected experiments
4. parse transcript rows into trial-level data
5. clean and save the structured table
6. create participant histories
7. split by participant into train/validation/test sets
8. write outputs to `output/`

## Current status

The project has successfully processed the real Psych-101 dataset and generated the output files.

Verified pipeline outputs include:

- `output/trials_structured.parquet`
- `output/participant_histories.jsonl`
- `output/train.csv`
- `output/val.csv`
- `output/test.csv`

The processed run completed successfully with the following final split summary:

- Train: 2,386,547 trials, 14,986 participants
- Validation: 305,641 trials, 3,353 participants
- Test: 299,266 trials, 3,312 participants

## Notes

- This project is focused on dataset preparation and structured behavioral modeling inputs.
- It is not yet a full training pipeline or a model-serving application.
- The output is meant to support downstream sequence-modeling experiments, behavioral analysis, and bias-structured prediction tasks.

## Future work opportunities

Potential next steps after the data-preparation stage include:

- building a model-training pipeline
- adding experiment-level metadata joins
- creating a canonical benchmark config
- evaluating model performance on train/val/test splits
- adding notebook-based exploratory analysis

## License

This project is intended for research and academic use as part of the BiasFormer pipeline work.
