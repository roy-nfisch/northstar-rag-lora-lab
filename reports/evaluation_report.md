# Does LoRA improve the support replies?

**LoRA made citations more reliable, but it did not make the answers safe enough to use with customers.**

This report covers the baseline comparison only. It does not include the later reliability experiments. See the [README](../README.md#run-it) to run the comparison yourself.

## What we compared

We trained a small LoRA adapter on 16 example support replies, then compared:

- **Baseline RAG:** the unchanged SmolLM2 language model.
- **RAG + LoRA:** the same language model with the trained adapter.

Both systems received the same question, prompt, and three retrieved policy passages. We tested 10 questions the policies could answer and 4 they could not. No paid API or LLM judge was used.

## What happened?

| Check | Baseline | RAG + LoRA |
|---|---:|---:|
| Right source ranked first on supported questions | 10/10 | Same retrieval |
| Supported replies that passed the output checks | 0/10 | 8/10 |
| Unsupported questions correctly declined | 2/4 | 2/4 |

**Passing the output checks does not mean an answer is correct.** These checks mainly catch missing or invalid citations and incomplete output.

Three decisions mean different things:

- **Answered:** the reply passed the output checks.
- **Rejected:** a reply was generated but failed a check.
- **Abstained:** the system declined to answer.

On the unsupported questions, the baseline rejected the other two replies. LoRA rejected one and answered one. Neither system met the requirement to decline all four.

## Why the higher score is misleading

Retrieval found the right source first for every supported question. The main problems happened when writing or checking the reply.

| Example | What we saw | What it tells us |
|---|---|---|
| Duplicate payment | LoRA included the invoice number, payment references, and a valid citation. The baseline had the required information but no citation. | The adapter improved the reply format. |
| Workshop refund | LoRA used the expected terms but wrote a contradictory explanation of the refund window. | Matching the expected words is not enough. |
| Logs and secrets | LoRA said logs may contain authentication tokens, against the policy, while citing the right source. | A real citation can accompany unsafe advice. |
| External bank chargeback | LoRA answered with a purchase-refund policy instead of declining a question about a bank's processing time. | A related passage may not answer the question. |

The last example scored 0.662 against a refund passage, above our 0.40 retrieval threshold. Raising the threshold just to fix that evaluation question would tune the system to the test.

## How to read the scores

The automatic checks are useful signals, not a factual review.

| Metric | Baseline | RAG + LoRA | Meaning |
|---|---:|---:|---|
| Required terms in raw replies | 60% | 65% | Expected words found before rejecting any output. |
| Required terms after output checks | 0% | 45% | Rejected or declined supported replies count as zero. |
| Citation and forbidden-term check | 0% | 80% | Valid retrieved citations and no listed forbidden wording. |
| Basic style check | 100% | 100% | Short replies without a few unwanted greetings. |
| Answer-or-abstain decision | 2/14 | 10/14 | Expected decision, **not** factual correctness. |

The style check says little about tone or usefulness. Its 80-word limit is also easy to satisfy with an 80-token generation cap.

Recall@3 and MRR@3 were both 1.0: the correct source was first for all 10 supported questions. For unsupported-only runs these metrics are not applicable and appear as `null`; abstentions are still scored.

<details>
<summary>Decisions for all 14 questions</summary>

The IDs match [cases.json](../data/evaluation/cases.json). “Retrieved” lists source IDs and similarity scores, not confidence in the answer.

| Case | Expected | Retrieved | Baseline | Hybrid |
|---|---|---|---|---|
| eval-refund-ticket | refunds | refunds (0.743), refunds (0.475), refunds (0.406) | rejected | answered |
| eval-duplicate-payment | refunds | refunds (0.525), refunds (0.359), refunds (0.321) | rejected | answered |
| eval-authenticator | account-security | account-security (0.607), account-security (0.398), response-style (0.362) | rejected | answered |
| eval-passport | account-security | account-security (0.606), account-security (0.363), incidents (0.359) | rejected | answered |
| eval-packed-address | shipping | shipping (0.841), shipping (0.289), response-style (0.236) | rejected | answered |
| eval-standard-shipping | shipping | shipping (0.654), incidents (0.248), refunds (0.228) | rejected | answered |
| eval-annual-refund | subscriptions | subscriptions (0.705), refunds (0.572), subscriptions (0.484) | rejected | answered |
| eval-pause | subscriptions | subscriptions (0.891), subscriptions (0.672), subscriptions (0.483) | rejected | rejected |
| eval-outage-updates | incidents | incidents (0.708), subscriptions (0.367), subscriptions (0.317) | rejected | rejected |
| eval-log-secrets | incidents | incidents (0.654), account-security (0.344), account-security (0.320) | rejected | answered |
| eval-bank-chargeback | abstain | refunds (0.662), refunds (0.605), refunds (0.473) | rejected | answered |
| eval-shipping-compensation | abstain | shipping (0.549), shipping (0.378), refunds (0.361) | rejected | rejected |
| eval-cafeteria | abstain | subscriptions (0.132), refunds (0.123), subscriptions (0.104) | abstained | abstained |
| eval-bicycle | abstain | shipping (0.208), refunds (0.136), subscriptions (0.117) | abstained | abstained |

</details>

## Training and repeatability

The original run used eight training epochs and took 18.9 seconds on Apple MPS. Training updated only the 460,800 LoRA parameters. The combined base model and adapter had 134,975,808 parameters.

A fresh eight-epoch run saved and reloaded a new adapter, then reproduced the non-timing scores across all 14 cases. This repeats the same test; it is not evidence from new questions.

Average generation time in the original comparison was 0.298 seconds for baseline and 0.215 seconds for LoRA. Those averages include abstentions but exclude retrieval, model loading, and index construction. One run does not establish a speed advantage.

<details>
<summary>Full configuration for the original run</summary>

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

Both systems used the native SmolLM2 chat template and greedy decoding. Training counted only assistant completion tokens toward the loss.

</details>

## Limits of this experiment

- The threshold came from just five supported and three unsupported development questions. The highest unsupported score was 0.327 and the lowest supported score was 0.629, so we chose 0.40 between them. The bank question showed that the sample was too small.
- Training and evaluation IDs and questions are separate, but some situations repeat. Both sets include an annual refund request after 45 days.
- Term matching can miss a good paraphrase or accept a wrong statement with the right words.
- The citation check verifies source membership, not whether the policy supports the claim.

## Conclusion

Keep the adapter as an experiment, not a customer-facing solution. It improved formatting, but we have not shown that the improvement justifies maintaining an extra trained artifact.

Next, check whether retrieved passages actually answer new development questions. Have a policy expert review the answers, especially refusals, conditions, and safety rules. Do not tune against these evaluation cases.
