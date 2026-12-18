# Lab experiments

Open [the current-app walkthrough](01-app-walkthrough.ipynb) to inspect the
repo and experiment with questions, thresholds 0.40/0.70, baseline/LoRA,
top-k and the output-token limit. It does not retrain or run the benchmark.
The notebook uses temporary in-memory settings, not the running app's defaults.

## The archived 0.70 threshold experiment

This separate archive preserves the stricter experiment we tried before
restoring the app to 0.40. It is not used by the app or its default tests.

| Version | Threshold | Output check | Unsupported questions declined | Supported LoRA replies accepted |
|---|---:|---|---:|---:|
| [Parked experiment](strict-grounding/README.md) | 0.70 | Complete quotes from cited policies | 4/4 | 1/10 |
| Current app | 0.40 | Original citation checks | 2/4 | 8/10 |

Accepted does not mean correct. The stricter version blocked bad replies but
also blocked nearly all useful ones. We restored 0.40 for the learning project
and documented the unresolved failures in the [report](../reports/evaluation_report.md).

The snapshot keeps the experimental code, development questions, tests, and
results. It is **not a standalone runnable project**: unchanged files were not
duplicated. Revisit it on a separate feature branch and reconcile the changes
with the current app before running it.
