# Annotation and expert-adjudication protocol

## Collection

Two annotators independently completed two rounds on the same 300 label-blind
records. Workbooks contained record text and 71 binary four-diagnostic feature
columns, but excluded program labels, sampling strata, and model scores.

## Agreement

For each round, the analysis reports:

- Cohen's kappa and raw percentage agreement;
- the full fixed-label confusion matrix;
- class-level support, precision, recall, and F1;
- a seven-class sensitivity mapping for labels outside the model output space;
- second-round manual-vs-program agreement.

The primary by-round A/B comparisons retain all ten observed annotation labels.
The seven-class mapping is a sensitivity analysis and does not replace the
ten-class result.

## Expert lock

Second-round disagreements and selected consensus cases require independent
expert adjudication. The adjudication record is private because it contains
case identifiers, clinical rationale, and potentially identifying free text.

The private file should be a CSV with these columns:

```text
blind_id,final_label,decision_type,confidence,rationale
```

`decision_type` must be one of:

```text
disagreement
consensus_override
```

The final lock process must also read the private program-label manifest. It
must verify that every disagreement has exactly one adjudication, that all
consensus overrides are explicit, and that no clinical text is exported to the
public repository.

Apply the locked labels and recompute agreement with:

```powershell
python experiment/annotation/lock_final_labels.py `
  --merged outputs/annotation/合并标注明细.csv `
  --adjudication data/private/expert_adjudication.csv `
  --out-dir outputs/annotation_final
```

The command writes aggregate metrics, fixed-order confusion matrices,
class-level metrics, public-safe label details, and a checksummed manifest to
the ignored `outputs/annotation_final` directory. The private adjudication
output remains local and must never be committed.

## Statistical boundary

Agreement with program labels measures whether humans and the implementation
apply the rule system similarly. It is not evidence of clinical diagnostic
accuracy. The final expert labels remain a consensus reference rather than an
independent disease gold standard.
