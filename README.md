# Northstar RAG + LoRA Lab

Does fine-tuning help a support assistant follow policy, or just make its answers look better?

**RAG** finds relevant policy passages and gives them to the language model with the question. **LoRA** is a small trained add-on that changes how the model responds without changing the base model's weights.

This lab compares the same model with LoRA off and on. Both get the same question and policy passages. Everything runs locally, with no paid API.

[Project brief](project-description.md) · [Evaluation report](reports/evaluation_report.md)

## Run it

Use uv 0.13.5 or newer and Python 3.13.17 or a later 3.13 patch. Run the commands from the repository root.

### Install once

```bash
uv sync --locked
```

The first model run downloads the public model weights. Training uses Apple MPS when available, otherwise CPU.

### Option A: Train and compare from the command line

Choose a new directory for the run:

```bash
export NORTHSTAR_ARTIFACT_DIR=artifacts/run-01
uv run --locked python tools/run_comparison.py train-and-evaluate
```

The script trains the adapter, saves it, then reloads it to compare both systems. It prints the scores and saves them in `artifacts/run-01/reports/evaluation.json`. See [Read the results](#read-the-results) for what to look at first.

Training will not overwrite an existing adapter. For another training run, change `run-01` to a new name.

#### Optional: Train or evaluate separately

To train only:

```bash
uv run --locked python tools/run_comparison.py train
```

To evaluate a saved adapter without training again:

```bash
uv run --locked python tools/run_comparison.py evaluate
```

Keep `NORTHSTAR_ARTIFACT_DIR` set to the directory containing the adapter you want to use.

### Option B: Open the local app

After installing the dependencies, run:

```bash
uv run --locked python -m uvicorn northstar.api:app --host 127.0.0.1 --port 8765
```

Open [Northstar](http://127.0.0.1:8765) to ask questions, train an adapter, or run the comparison. To reuse the CLI run, start the app with the same `NORTHSTAR_ARTIFACT_DIR` (for example, `artifacts/run-01`). Keep it on loopback with one worker. [API docs](http://127.0.0.1:8765/docs) are available while it runs.

Rejected replies show an orange warning on the answer card. The app logs the system, rejection reason, and token limit at warning level, without logging the question or reply. A rejected reply is hidden rather than shown as an answer.

Restart the app after editing policies or evaluation cases. The Evaluation page flags old scores when you reload it after these edits or a change to the prompt or scoring rules. Run a new comparison to refresh the scores.

If the training examples change, the old adapter is no longer used and its saved results are marked stale. Train in a new artifact directory to compare again.

## How the comparison works

1. Load the support policies and split them into passages.
2. Use MiniLM embeddings and local Qdrant to find relevant passages.
3. Give the same evidence to both systems:
   - **Baseline RAG:** the unchanged SmolLM2 language model.
   - **RAG + LoRA:** SmolLM2 with the trained adapter switched on.
4. Check the replies and compare the results on 14 evaluation questions.

If the best retrieval score is too low, the system declines to answer. Otherwise, it generates a reply and checks that its citations refer to the retrieved sources.

**Current result:** LoRA improved citation formatting, but both systems declined only 2 of 4 unsupported questions. Some accepted replies contradicted policy: a valid citation does **not** prove correctness. The unsupported-question requirement is not met. This is a learning project, not a customer support service; see the [evaluation report](reports/evaluation_report.md) for the failures.

Given more time and suitable hardware, I would test a stronger LLM to see
whether it follows the retrieved policies more reliably. This is a possible
future experiment, not a planned change or a guaranteed fix.

## Retrieval flow

Both systems use the same search results. The passages keep their source IDs so the replies can cite them.

```mermaid
flowchart LR
    P[Policy files] --> C[Split into passages]
    C --> E[MiniLM embeddings]
    E --> I[Local Qdrant index]
    Q[Question] --> V[MiniLM question embedding]
    V --> S[Search for similar passages]
    I --> S
    S --> R[Top passages with source IDs and scores]
```

## Evaluation flow

Retrieve once per question, then compare the base language model with the same model using LoRA. The evaluation questions are not used in training.

```mermaid
flowchart TD
    Q[Evaluation question] --> R[Retrieve policy passages once]
    R --> B[Baseline RAG]
    R --> L[RAG + LoRA]
    B --> C[Collect reply and decision]
    L --> C
    X[Expected sources and scoring criteria]
    R --> M[Score retrieval]
    X --> M
    C --> A[Score replies and declines]
    X --> A
    M --> F[Per-question results and summary report]
    A --> F

    classDef inputs fill:#fef3c7,stroke:#b45309,color:#451a03
    classDef retrieval fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef models fill:#ede9fe,stroke:#7c3aed,color:#2e1065
    classDef scores fill:#dcfce7,stroke:#15803d,color:#052e16
    classDef report fill:#fed7aa,stroke:#ea580c,color:#431407
    class Q,X inputs
    class R retrieval
    class B,L,C models
    class M,A scores
    class F report
```

| Color | What it marks |
|---|---|
| 🟨 Amber | Evaluation question and expected results |
| 🟦 Blue | Shared policy retrieval |
| 🟪 Purple | Baseline and LoRA replies and decisions |
| 🟩 Green | Retrieval and answer scoring |
| 🟧 Orange | Per-question results and summary report |

Retrieval scores ask whether we found the right sources. Answer scores use term matches, citation rules, and the expected answer-or-abstain decision. They do not prove factual correctness.

## What the adapter learns

The [16 training examples](data/training/instruction_examples.jsonl) each contain a question, policy evidence, and a target reply. They demonstrate short support replies, policy citations, and when to decline an answer.

### Example: A refund without an order ID

| Part | Training example |
|---|---|
| Question | A customer requests a refund after 12 days but did not provide an order ID. Draft the reply. |
| Policy and guidance | Standard purchases are refundable within 30 calendar days when the customer provides the order ID. Do not invent exceptions. Ask for missing information. |
| Target reply | The purchase may be eligible, but the order ID is required. Ask the customer to provide it before starting the refund. `[refunds]` |

**Only the target reply counts toward the training loss.** The question and policy are inputs. Training keeps the base language model frozen and updates only the LoRA adapter.

During training, the policy passage is already included in the example. Retrieval only runs when the system answers a new question. The [evaluation questions](data/evaluation/cases.json) are kept out of training.

## Read the results

Each run saves its files together:

```text
artifacts/run-01/
├── adapter/                     # Weights and training record
└── reports/
    ├── evaluation.json          # Replies, evidence, scores, and run settings
    └── threshold_review.json    # Separate retrieval probes
```

Start with the individual replies, not just the average score:

- Did retrieval find the right policy?
- Did the answer follow it and include a valid citation?
- Did the system decline questions the policies could not answer?

The automatic checks use term matches and citation rules. They can miss wrong claims or reject good paraphrases. A rejected reply failed a check; an abstention means the system declined to answer. They are scored separately.

For runs containing only unsupported questions, retrieval recall and mean reciprocal rank (MRR) are not applicable and appear as `null`. The report still scores abstentions.

The training and evaluation records each get a content fingerprint. Changing a record, selecting a subset, or changing the order changes that fingerprint. The training source file has a separate hash for the adapter reload check.

## Review answers on separate development questions

Use the [development questions](data/development/questions.json) to inspect
changes before rerunning the benchmark. Each question includes the expected
policy source and a short answer guide. These are working examples, not an
independent test or an automatic correctness score.

```bash
HF_HUB_OFFLINE=1 uv run --locked python tools/check_development.py \
  --output artifacts/development/current.json
```

The saved file includes raw replies, rejection reasons, retrieved passages,
settings and content fingerprints. Existing output files are not overwritten.
Use `--top-k` or `--max-new-tokens` to try one setting at a time without
changing the app defaults. Read the replies: more accepted answers can also
mean more accepted mistakes. See the [report](reports/evaluation_report.md)
for the latest findings.

## Settings

Defaults live in [settings.py](src/northstar/settings.py). You can override the supported settings through environment variables or an optional `.env` file; see [.env.example](.env.example). Environment variables take precedence.

Keep `.env`, trained adapters, and generated reports out of Git. The written [evaluation report](reports/evaluation_report.md) belongs in Git; it explains the findings and limitations.

## Tests

Tests are grouped by component and marked as `unit` or `integration`. Run the full suite, including the API tests, with the command below. Install Node.js to include the UI rendering test; otherwise it is skipped.

```bash
HF_HUB_OFFLINE=1 uv run --locked python -m pytest -q
```

These tests do not download models. The real training and comparison run is a separate check.

## Where to look in the code

- [run_comparison.py](tools/run_comparison.py) connects the steps.
- [training.py](src/northstar/training.py) trains and saves the adapter.
- [generation.py](src/northstar/generation.py) builds prompts, switches the adapter, and checks replies.
- [evaluation.py](src/northstar/evaluation.py) compares both systems and writes the reports.

## Parked experiments

The 0.70 threshold and exact-policy-quote experiment is preserved in
[lab/](lab/README.md) for later exploration. It is not used by the app.
