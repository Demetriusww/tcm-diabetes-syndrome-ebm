# Data access and privacy

This repository intentionally does **not** contain clinical records,
annotation workbooks, patient-level features, program labels, expert
adjudications, model artifacts, or generated results.

The study uses records derived from TCM-SD and a private two-round annotation
study. TCM-SD remains subject to its original `CC BY-NC-SA 4.0` terms. The MIT
license in this repository applies only to the newly written source code and
does not relicense any source data.

Private inputs are expected in directories ignored by Git:

```text
data/raw/                 # licensed source data, if locally permitted
data/annotations/         # anonymized annotation workbooks
data/private/             # sampling manifests and expert adjudication
experiment/data/          # private experiment inputs
experiment/outputs/       # generated patient-level outputs
outputs/                  # revision delivery and model artifacts
```

Access to controlled data should be requested through the corresponding data
provider and the study team. No attempt should be made to reconstruct patient
records from this repository.

## Expected annotation inputs

`experiment/annotation/analyze_annotations.py` expects:

```text
program_labels.csv
annotator_a_round1.xlsx
annotator_a_round2.xlsx
annotator_b_round1.xlsx
annotator_b_round2.xlsx
```

The workbooks use the sheet name `盲态标注`. Column names and allowed labels are
defined in the script. These files are private and must not be committed.

`experiment/annotation/lock_final_labels.py` additionally expects:

```text
data/private/expert_adjudication.csv
```

Its columns are `blind_id`, `final_label`, `decision_type`, `confidence`, and
`rationale`. This file is covered by `.gitignore` and must remain private.
