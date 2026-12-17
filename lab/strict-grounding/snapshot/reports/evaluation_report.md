> **Archived results:** This report describes the parked 0.70 threshold and exact-quote checks. This is a partial snapshot, not runnable as-is. See the [current report](../../../../reports/evaluation_report.md) for the app using 0.40.

# What did LoRA improve?

**The adapter improved reply formatting in the original comparison, but we have not shown that it is worth keeping for customer support.**

The final conservative version declines all four unsupported benchmark
questions and blocks altered policy wording. It also blocks too many useful
answers. Treat it as a coursework experiment, not a finished support service.

## What we compared

Both paths use the same SmolLM2 language model, retrieved passages, prompt,
threshold, and output checks. The only model difference is the LoRA adapter.
It was trained on 16 supplied support replies. The benchmark is unchanged:
10 supported and 4 unsupported questions.

This run covers only the stricter retrieval threshold and exact-quote checks.

## Two changes for the final run

1. **Conservative retrieval.** Only passages scoring at least 0.70 reach the
   language model. If none qualify, it abstains without generating a reply.
2. **Policy-only replies.** A reply must cite a retrieved source and contain
   complete sentences copied from that source. Changed conditions, missing
   negations, and new claims are rejected, not silently rewritten.

This second check deliberately rejects paraphrases. Exact quotes preserve
the policy wording, but do not prove that the policy applies to the question.

## Choose the threshold before evaluating

The assistant wrote [16 development questions](../data/development/questions.json):
8 supported and 8 unsupported. The source IDs and policy-based reasons are recorded with each question. The labels have not been validated by a coach or domain expert.
None is an exact training or benchmark question, but their topics overlap.
These are development checks, not independent evidence of reliability. Seven of the eight unsupported questions concern prices, fees, or payments, so this set does not represent every kind of missing information.

The largest unsupported similarity score was 0.667, for a subscription-pause
fee. We compared the fixed thresholds below and chose the lowest tested value
that let no unsupported development question reach generation. Passing the
threshold does not mean the generated reply will be accepted. The table counts
retrieval eligibility; it does not rerun generation at every threshold.

| Threshold | Supported questions reaching generation | Unsupported questions reaching generation |
|---|---:|---:|
| 0.40 | 8/8 | 7/8 |
| 0.50 | 8/8 | 3/8 |
| 0.60 | 5/8 | 1/8 |
| **0.70** | **1/8** | **0/8** |
| 0.80 | 0/8 | 0/8 |
| 0.90 | 0/8 | 0/8 |

The development delivery example also showed that low-scoring subscription
passages could distract the model. We removed below-threshold passages from
both prompts. After that change, the hybrid answered the delivery example
with an exact policy quote. The baseline reply was rejected.

On the final development run, both paths abstained on all 8 unsupported
questions. The baseline answered 0/8 supported questions and the hybrid 1/8.
The threshold and quoting rule were not adjusted after the final benchmark.
The labels and scores explain a conservative choice on this sample, not an optimal or generally reliable cutoff.

**Evaluation limit:** these benchmark cases had already been inspected in
earlier work. The development questions guided this pass, but we cannot call
the benchmark a new, unseen test. No evaluation or training records were
edited or added to training.

## Unchanged benchmark results

| Check | Baseline | RAG + LoRA |
|---|---:|---:|
| Right policy ranked first before the threshold | 10/10 | Same retrieval |
| Supported questions reaching generation | 5/10 | 5/10 |
| Supported replies accepted | 0/10 | 1/10 |
| Unsupported questions correctly declined | 4/4 | 4/4 |
| Answer-or-abstain decision | 4/14 | 5/14 |
| Mean reply-path time | 0.144 s | 0.092 s |

The timing averages include abstentions. They exclude loading, retrieval,
and index construction, so they do not establish that LoRA is faster.

Recall@3 and MRR@3 were both 1.0 **before filtering**. Finding the right source
was not enough: five supported questions fell below the conservative
threshold. That is a coverage failure, not a retrieval success at serving time.

| Automatic metric on supported cases | Baseline | RAG + LoRA |
|---|---:|---:|
| Expected terms in raw replies | 40% | 40% |
| Expected-term coverage after checks | 0% | 10% |
| Citation and forbidden-term check | 0% | 10% |
| Basic raw-style check | 50% | 50% |

Expected-term coverage after checks averages all 10 supported questions, counting rejected or declined replies as zero.

An accepted reply passed the formatting and exact-quote checks. A rejected
reply failed a check. An abstention declined the question without a usable
reply. Neither the term checks nor the decision score proves correctness.
On unsupported-only runs Recall and MRR are `null`, while abstentions are scored.

<details>
<summary>Decisions for all 14 cases</summary>

The IDs refer to the unchanged [benchmark](../../../../data/evaluation/cases.json).

| Case | Baseline | RAG + LoRA |
|---|---|---|
| eval-refund-ticket | rejected | rejected |
| eval-duplicate-payment | abstained | abstained |
| eval-authenticator | abstained | abstained |
| eval-passport | abstained | abstained |
| eval-packed-address | rejected | rejected |
| eval-standard-shipping | abstained | abstained |
| eval-annual-refund | rejected | answered |
| eval-pause | rejected | rejected |
| eval-outage-updates | rejected | rejected |
| eval-log-secrets | abstained | abstained |
| eval-bank-chargeback | abstained | abstained |
| eval-shipping-compensation | abstained | abstained |
| eval-cafeteria | abstained | abstained |
| eval-bicycle | abstained | abstained |

</details>

## Inspect the failures, not just the averages

- **Authentication tokens:** the old adapter said diagnostic logs could
  contain secrets. The final system abstains because the policy match falls
  below the threshold. It did not learn the correct answer. A synthetic
  regression also checks that changing “must not contain” to “may contain”
  cannot pass the quote gate.
- **Bank chargeback and late-delivery compensation:** both paths now abstain.
  The policies contain related terms but not the requested facts.
- **Workshop refund:** the hybrid still generates a confused refund rule.
  The source-quote check rejects it. This blocks an unsafe reply; it does not
  correct the underlying language model.
- **Annual subscription refund:** the hybrid returns the exact policy
  sentence that annual subscriptions are not partially refunded after 30 days.
  This is the one accepted supported reply.
- **Duplicate payment:** its correct source scores 0.525 and is now blocked.
  This is a useful reply we lose by making the threshold conservative.

## Answer the five project questions

1. **Which held-out behaviors changed after loading the adapter?** In the
   original comparison the hybrid passed the output checks on 8/10 supported
   questions versus 0/10 for baseline, but some answers were wrong. With the
   final shared gates, that becomes 1/10 versus 0/10. Both abstain on 4/4
   unsupported questions. The adapter does not get credit for Python's checks.
2. **Did the adapter improve evidence use, style, both, or neither?** Citation
   formatting improved. The original expected-term scores changed only from
   60% to 65%. The weak style check cannot establish a tone improvement.
   The observed wrong claims do not support a factual-reliability claim.
3. **Which retrieval errors limit both systems?** Similarity confuses a
   related topic with an available answer. Raising the threshold blocks
   relevant passages too. Adding unrelated lower-scoring passages also
   distracted generation in the development delivery example.
4. **Does the improvement justify training and maintenance?** Not for customer
   use. The original 8-epoch Mac run took 18.9 seconds and trained 460,800 LoRA
   parameters out of 134,975,808 combined base-plus-adapter parameters. Training
   is cheap here, but the improvement does not justify the low coverage,
   adapter maintenance, and review burden.
5. **What experiment would most reduce uncertainty?** Have a policy expert
   create a fresh, balanced set of answerable questions and near-topic
   unsupported questions. Compare the same two systems and pre-selected gates,
   scoring factual correctness and useful coverage separately. Keep it
   untouched until the design is fixed.

## Decision and remaining limitations

**Reject the current hybrid design for customer support.** The safety gates
blocked the observed unsupported and altered-policy replies, but the useful
answer rate is too low. This satisfies the measured abstention requirement;
it does not establish a general solution to unsupported questions.

Do not continue adding features to make LoRA look successful. Submit the
comparison with its failures and low coverage made explicit. Further features are outside this experiment.

<details>
<summary>Full effective configuration and reproduction</summary>

```json
{
  "base_model": "HuggingFaceTB/SmolLM2-135M-Instruct",
  "base_revision": "12fd25f77366fa6b3b4b768ec3050bf629380bac",
  "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
  "embedding_revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
  "data_dir": "data",
  "artifact_dir": "artifacts/local-hybrid",
  "top_k": 3,
  "min_score": 0.7,
  "chunk_tokens": 256,
  "max_sequence_length": 768,
  "max_new_tokens": 80,
  "epochs": 8,
  "learning_rate": 0.0002,
  "seed": 42,
  "rank": 8,
  "alpha": 16,
  "dropout": 0.05,
  "target_modules": [
    "q_proj",
    "v_proj"
  ]
}
```

The existing adapter was not retrained in this pass. Its prompt, source data,
and pinned model revisions are unchanged. Both paths use the native chat
template and greedy decoding.

Run the development check, then the unchanged benchmark with
`python tools/check_development.py` and
`python tools/run_comparison.py evaluate`, both through `uv run --locked`.
Choose the existing adapter directory using `NORTHSTAR_ARTIFACT_DIR`.
Generated JSON contains actual record fingerprints, adapter fingerprint,
settings, package versions, evidence, raw replies, decisions, and timings.

</details>
