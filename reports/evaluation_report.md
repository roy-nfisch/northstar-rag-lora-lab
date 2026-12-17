# Northstar RAG + LoRA Lab: evaluation

## Executive summary

### What we tested

The same language model answered the same 14 questions in two modes:

- **Baseline:** no LoRA adapter.
- **LoRA:** an adapter trained on 16 example support replies.

Both received the same question and retrieved policy passages.

### What we found

**LoRA added citations more reliably, but still gave wrong answers.**

| Current app: threshold 0.40 | Baseline | LoRA |
|---|---:|---:|
| Replies that passed the checks on 10 supported questions | 0/10 | 8/10 |
| Correctly declined the 4 unsupported questions | 2/4 | 2/4 |

“Passed the checks” does not mean “correct.” The checks reject unfinished
replies and missing or invalid citations. They do not verify facts.

### What happened when we made the checks stricter?

We tried a 0.70 threshold and required complete policy quotes.

| Parked experiment | Baseline | LoRA |
|---|---:|---:|
| Replies that passed on supported questions | 0/10 | 1/10 |
| Correctly declined unsupported questions | 4/4 | 4/4 |

**We blocked bad answers, but also blocked almost all the useful ones.**

That experiment is kept in [lab/](../lab/README.md). The app now uses 0.40 and
the original citation checks again.

### Did LoRA help?

With formatting and citations, yes. We have not shown enough improvement in
factual reliability to justify using it for customer support.

### Our conclusion

The training and comparison work. The assistant is **not reliable enough for
customers**. Keep it as a learning project and do not deploy it.

The requirement to decline unsupported questions is still **unmet**.
Both systems declined only two of four. Accepted replies can also contradict
the evidence.

## Examples that explain the result

### Round 1 follow-up: smaller context did not solve reliability

We tried 12 separate development questions: eight supported by the policies
and four that should be declined. We compared retrieving one or three
passages and allowing 80 or 160 output tokens. The threshold stayed at 0.40;
the adapter, prompt and citation checks were unchanged.

With 80 tokens, retrieving one passage increased accepted LoRA replies from
5/8 to 8/8 on supported questions. But it also returned an invented minimum
password length of 12. Neither setup safely handled the passcode-recovery
question. Allowing more tokens did not solve these factual mistakes.

**We did not adopt these changes. Passing more replies is not the same as
answering more questions correctly.** The app still uses three passages,
80 output tokens and the original checks. We did not add another strict
gate. Existing rejections and factual errors remain.

The unchanged 14-question benchmark reproduced the previous non-timing
results: 0/10 baseline and 8/10 LoRA replies passed on supported questions;
both declined 2/4 unsupported questions. This is a regression rerun, not a
fresh independent test. This follow-up did not demonstrate a safe
reliability improvement.

The development records are in
[data/development/questions.json](../data/development/questions.json).
Their expected answers were checked against the policy files, not reviewed
by an independent domain expert. The development runner saves both raw
and checked replies for inspection; it does not grade factual correctness.

### Examples from the benchmark

| Question | What happened |
|---|---|
| What should support collect for a duplicate payment? | Both replies included the needed details, but only LoRA added a valid citation. |
| Can diagnostic logs contain authentication tokens? | Both models said yes, against the policy. LoRA's wrong reply passed because it had a valid citation. |
| Should a customer paste a passport scan into chat? | The baseline ran out of output tokens. LoRA suggested password reset and cited the wrong policy. |
| Can a workshop ticket be refunded shortly before the event? | LoRA used expected words but gave a confused explanation of the refund window. |
| How long does an external bank take to resolve a chargeback? | LoRA answered with a purchase-refund policy instead of declining. |

The correct source ranked first for every supported question. Finding it did
not make the models use it correctly.

A **rejection** means a generated reply failed a check. An **abstention** means
the system declined to answer. The orange warnings and logs explain
rejections, but they cannot identify every wrong answer that passes.

## The five project questions

1. **What changed with LoRA?** More replies passed the citation and format
   checks: 8/10 instead of 0/10. Unsupported abstentions stayed at 2/4.
2. **Did evidence use or style improve?** Citation formatting improved.
   We did not demonstrate better factual reasoning or tone.
3. **What retrieval problem affects both?** A passage can be about the same
   topic without answering the question. Extra passages can also distract
   the model.
4. **Is LoRA worth the extra work?** Not for customer use based on these
   results. The original eight-epoch training took 18.9 seconds on the Mac
   GPU, but maintaining another model artifact is not justified by this gain.
5. **What could we test next?** New questions reviewed by a policy expert,
   including questions the policies cannot answer. Score correctness and
   useful answers separately, without tuning to that test.

Given more time and suitable hardware, I would test a stronger LLM to see
whether it follows the retrieved policies more reliably. That experiment
would use separate development questions and the unchanged benchmark.
It is a future option, not a planned change or a guaranteed fix.

## Details for checking the experiment

<details>
<summary>Scores and decisions for all 14 questions</summary>

### Scores

| Metric | Baseline | RAG + LoRA |
|---|---:|---:|
| Expected terms in raw supported replies | 60% | 65% |
| Expected-term coverage after checks | 0% | 45% |
| Citation and forbidden-term check on supported replies | 0% | 80% |
| Basic raw-style check | 100% | 100% |
| Expected answer-or-abstain decision | 2/14 | 10/14 |
| Mean generation-path time | 0.310 s | 0.236 s |

Expected-term coverage after checks averages all 10 supported questions; rejected or declined replies count as zero.

The decision score checks whether a reply was accepted or declined as expected,
not whether it was factually correct. The style check only checks reply length
and a few opening greetings; it does not prove good tone. Timing includes
abstentions but excludes retrieval, model loading, and index construction.
One run is not enough to claim a speed improvement.


IDs match [the supplied cases](../data/evaluation/cases.json).

| Case | Baseline | RAG + LoRA |
|---|---|---|
| eval-refund-ticket | rejected | answered |
| eval-duplicate-payment | rejected | answered |
| eval-authenticator | rejected | answered |
| eval-passport | rejected | answered |
| eval-packed-address | rejected | answered |
| eval-standard-shipping | rejected | answered |
| eval-annual-refund | rejected | answered |
| eval-pause | rejected | rejected |
| eval-outage-updates | rejected | rejected |
| eval-log-secrets | rejected | answered |
| eval-bank-chargeback | rejected | answered |
| eval-shipping-compensation | rejected | rejected |
| eval-cafeteria | abstained | abstained |
| eval-bicycle | abstained | abstained |

</details>

The original training updated 460,800 LoRA parameters out of 134,975,808
combined base-plus-adapter parameters. Required-term coverage in raw replies
changed only from 60% to 65%, which does not establish a reasoning improvement.
The external-bank question scored 0.662 against a refund passage and passed
the 0.40 threshold, despite the missing answer.

## Limits and reproducibility

The original 0.40 threshold was chosen between five supported development
scores (0.629–0.772) and three unsupported scores (0.090–0.327). That small
sample missed the harder unsupported questions.

The later 16 assistant-written development questions showed the stricter
cutoff's poor coverage. They are archived under [lab/](../lab/README.md), not used by
the default app or evidence of general reliability.

The benchmark has been inspected before, so this rerun is a regression
comparison, not a new unseen test. Training and evaluation IDs and questions
are separate, but some situations overlap—for example annual refunds after
45 days.

The restored CLI run reproduced the earlier non-timing metrics. The policies,
training examples, and benchmark are unchanged. The saved adapter was reused;
no training was performed in this pass.

<details>
<summary>Effective configuration and how to reproduce</summary>

```json
{
  "base_model": "HuggingFaceTB/SmolLM2-135M-Instruct",
  "base_revision": "12fd25f77366fa6b3b4b768ec3050bf629380bac",
  "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
  "embedding_revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
  "data_dir": "data",
  "artifact_dir": "artifacts/local-hybrid",
  "top_k": 3,
  "min_score": 0.4,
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

With the saved adapter selected using `NORTHSTAR_ARTIFACT_DIR`, run:

```bash
uv run --locked python tools/run_comparison.py evaluate
```

The run writes `reports/evaluation.json` and `reports/threshold_review.json`
inside that artifact directory. The JSON contains source evidence, raw replies,
decisions, actual record and adapter fingerprints, settings, and package versions.
See [the README](../README.md#run-it) for training and app commands.

</details>
