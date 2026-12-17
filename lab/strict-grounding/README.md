# Strict grounding

[Archived experiment notes](snapshot/README.md).

- Default retrieval threshold: 0.70.
- Below-threshold passages excluded from generation.
- Replies must copy complete sentences from cited policy passages.
- [Development questions and label reasons](snapshot/data/development/questions.json).
- [Measured results and limitations](snapshot/reports/evaluation_report.md).

The conservative cutoff reduced unsupported answers but rejected too many
useful replies. This was parked, not adopted as the default. See the parent
[lab notes](../README.md) before trying to run this historical code.
