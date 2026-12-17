"""Small, real response-only LoRA optimization on the Mac GPU or CPU."""

import json
import random
from hashlib import sha256
from time import perf_counter

import torch
from peft import LoraConfig, get_peft_model

from .data import records_sha256
from .generation import PROMPT_VERSION, SYSTEM, Generator, training_tokens


def train(settings, examples):
    """Train on assistant replies and save a new adapter with its provenance."""
    if settings.adapter_dir.exists():
        raise FileExistsError(
            "Adapter already exists; choose a new NORTHSTAR_ARTIFACT_DIR"
        )
    examples = tuple(example.model_copy(deep=True) for example in examples)
    if not examples:
        raise ValueError("Training examples must not be empty")
    training_file = settings.data_dir / "training/instruction_examples.jsonl"
    records_hash = records_sha256(examples)
    source_hash = sha256(training_file.read_bytes()).hexdigest()
    generator = Generator(settings)
    records = [
        training_tokens(generator.tokenizer, row, settings.max_sequence_length)
        for row in examples
    ]
    model = _attach_lora(generator.model, settings)
    started = perf_counter()
    losses = _optimize(model, records, generator.device, settings)
    metadata = _training_metadata(
        settings,
        generator,
        model,
        records,
        records_hash,
        source_hash,
        losses,
        perf_counter() - started,
    )
    if sha256(training_file.read_bytes()).hexdigest() != source_hash:
        raise ValueError(
            "Training file changed during optimization; adapter was not saved"
        )
    _save_adapter(settings.adapter_dir, model, generator.tokenizer, metadata)
    return metadata


def _attach_lora(base_model, settings):
    """Add trainable LoRA weights to the base model."""
    return get_peft_model(
        base_model,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=settings.rank,
            lora_alpha=settings.alpha,
            lora_dropout=settings.dropout,
            target_modules=settings.target_modules,
        ),
    )


def _optimize(model, records, device, settings):
    """Shuffle the records each epoch and report the mean loss."""
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=settings.learning_rate
    )
    rng = random.Random(settings.seed)
    losses = []
    model.train()
    for epoch in range(settings.epochs):
        order = list(range(len(records)))
        rng.shuffle(order)
        epoch_losses = []
        for index in order:
            epoch_losses.append(_train_step(model, optimizer, records[index], device))
        losses.append(sum(epoch_losses) / len(epoch_losses))
        print(f"Epoch {epoch + 1}/{settings.epochs}: loss={losses[-1]:.4f}", flush=True)
    if device == "mps":
        torch.mps.synchronize()
    return losses


def _train_step(model, optimizer, record, device):
    """Run one optimizer step for a single tokenized record."""
    batch = {key: torch.tensor([value], device=device) for key, value in record.items()}
    optimizer.zero_grad(set_to_none=True)
    loss = model(**batch).loss
    if not torch.isfinite(loss):
        raise ValueError("Non-finite training loss; adapter was not saved")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return loss.item()


def _training_metadata(
    settings, generator, model, records, records_hash, source_hash, losses, seconds
):
    """Record the exact inputs, configuration, and training measurements."""
    trainable, total = model.get_nb_trainable_parameters()
    return {
        "settings": settings.model_dump(mode="json"),
        "prompt_version": PROMPT_VERSION,
        "system_sha256": sha256(SYSTEM.encode()).hexdigest(),
        "template_sha256": sha256(
            generator.tokenizer.chat_template.encode()
        ).hexdigest(),
        "training_records_sha256": records_hash,
        "training_source_sha256": source_hash,
        "examples": len(records),
        "max_training_tokens": max(len(r["input_ids"]) for r in records),
        "trainable_parameters": trainable,
        "total_parameters": total,
        "device": generator.device,
        "seconds": seconds,
        "epoch_losses": losses,
        "torch_version": torch.__version__,
        "batch_size": 1,
    }


def _save_adapter(directory, model, tokenizer, metadata):
    """Save adapter weights, tokenizer, and the training record together."""
    directory.mkdir(parents=True)
    model.save_pretrained(directory, safe_serialization=True)
    tokenizer.save_pretrained(directory)
    (directory / "training.json").write_text(json.dumps(metadata, indent=2) + "\n")
