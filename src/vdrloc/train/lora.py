"""LoRA fine-tuning of a late-interaction retriever (stretch goal). Owner: Member C.

STATUS: starter code. The wiring follows colpali-engine 0.3.18 (``ColModelTraining`` +
``ColPaliEngineDataset`` + ``ColbertLoss``). Checked on CPU up to the first optimizer step (model,
streamed data, adapter and trainer all build); the step itself needs a GPU (a 7 GB CPU machine runs
out of memory). Run it first with ``max_steps: 5`` on Colab, and record changes in docs/DECISIONS.md.

The released retrievers are LoRA adapters on a ``-base`` model (e.g. ``vidore/colSmol-256M`` sits on
``vidore/ColSmolVLM-Instruct-256M-base``). ``init_from`` chooses what to train:

``released_adapter`` (default)  load the base model and continue training the released adapter
``new_adapter``                 load the base model and train a fresh adapter (ablation)

Data: ``vidore/colpali_train_set`` (118,195 query-page pairs; columns ``query`` and ``image``) is
streamed, so only ``max_train_examples`` pages are downloaded. In-batch negatives (ColbertLoss) need
no mined negatives.

Research question for the report: does fine-tuning improve retrieval (nDCG@10 on the core corpora)
and localization (RQ1 metrics) *together*? Evaluate the saved adapter by pointing a retriever config
at it: ``checkpoint: <output_dir>``.
"""

from __future__ import annotations

import itertools
from typing import Any

from vdrloc.utils import get_logger

log = get_logger(__name__)


def train_from_config(cfg: dict[str, Any]) -> None:
    import torch
    from colpali_engine.data.dataset import ColPaliEngineDataset
    from colpali_engine.loss.late_interaction_losses import ColbertLoss
    from colpali_engine.trainer.colmodel_training import ColModelTraining, ColModelTrainingConfig
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import TrainingArguments

    from vdrloc.retrieval.colpali import DEFAULT_CHECKPOINTS, _classes
    from vdrloc.utils import resolve_device, resolve_dtype

    family = cfg.get("family", "colsmol")
    checkpoint = cfg.get("checkpoint", DEFAULT_CHECKPOINTS[family])
    device = resolve_device(cfg.get("device", "auto"))
    dtype = resolve_dtype(cfg.get("dtype", "auto"), device)
    model_cls, proc_cls = _classes(family)

    init_from = cfg.get("init_from", "released_adapter")
    if init_from not in ("released_adapter", "new_adapter"):
        raise ValueError("init_from must be released_adapter or new_adapter")
    base = _adapter_base(checkpoint)
    if base is None:  # a full model rather than an adapter: train a new adapter on it
        base, init_from = checkpoint, "new_adapter"
    log.info("Loading base %s (%s on %s); init_from=%s", base, dtype, device, init_from)
    model = model_cls.from_pretrained(base, torch_dtype=dtype)
    processor = proc_cls.from_pretrained(checkpoint)
    pretrained_adapter = checkpoint if init_from == "released_adapter" else None

    n_train = int(cfg.get("max_train_examples", 2000))
    n_eval = int(cfg.get("max_eval_examples", 100))
    ds_name = cfg.get("dataset", "vidore/colpali_train_set")
    log.info("Streaming %d training / %d eval examples from %s", n_train, n_eval, ds_name)
    train_rows = [
        {"query": r["query"], "image": r["image"]}
        for r in itertools.islice(load_dataset(ds_name, split="train", streaming=True), n_train)
    ]
    eval_rows = [
        {"query": r["query"], "image": r["image"]}
        for r in itertools.islice(load_dataset(ds_name, split="test", streaming=True), n_eval)
    ]
    train_ds = ColPaliEngineDataset(train_rows, pos_target_column_name="image")
    eval_ds = ColPaliEngineDataset(eval_rows, pos_target_column_name="image") if eval_rows else None

    lora = cfg.get("lora", {})
    peft_config = LoraConfig(
        r=lora.get("r", 32),
        lora_alpha=lora.get("alpha", 32),
        lora_dropout=lora.get("dropout", 0.1),
        init_lora_weights="gaussian",
        bias="none",
        task_type="FEATURE_EXTRACTION",
        target_modules=lora.get(
            "target_modules",
            r"(.*(model.text_model).*(down_proj|gate_proj|up_proj|k_proj|q_proj|v_proj|o_proj).*$|.*(custom_text_proj).*$)",
        ),
    )
    t = cfg.get("training", {})
    args = TrainingArguments(
        output_dir=cfg["output_dir"],
        per_device_train_batch_size=t.get("batch_size", 8),
        per_device_eval_batch_size=t.get("batch_size", 8),
        gradient_accumulation_steps=t.get("grad_accum", 4),
        learning_rate=float(t.get("learning_rate", 5e-5)),
        num_train_epochs=t.get("epochs", 1),
        max_steps=t.get("max_steps", -1),
        warmup_steps=t.get("warmup_steps", 20),
        logging_steps=t.get("logging_steps", 10),
        eval_strategy="steps" if eval_ds is not None else "no",
        eval_steps=t.get("eval_steps", 100),
        save_steps=t.get("save_steps", 200),
        save_total_limit=2,
        bf16=dtype == torch.bfloat16,
        fp16=dtype == torch.float16,
        gradient_checkpointing=t.get("gradient_checkpointing", True),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=t.get("num_workers", 2),
        report_to=t.get("report_to", "none"),
        seed=cfg.get("seed", 0),
    )
    config = ColModelTrainingConfig(
        model=model,
        processor=processor,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        tr_args=args,
        output_dir=cfg["output_dir"],
        peft_config=peft_config,
        loss_func=ColbertLoss(temperature=float(cfg.get("temperature", 0.02))),
        run_eval=eval_ds is not None,
        pretrained_peft_model_name_or_path=pretrained_adapter,
    )
    trainable = sum(p.numel() for p in config.model.parameters() if p.requires_grad)
    log.info("Trainable parameters: %s", f"{trainable:,}")
    if cfg.get("dry_run"):
        log.info("dry_run: model, data and adapter are ready; skipping training")
        return
    app = ColModelTraining(config)
    app.train()
    app.save()
    log.info("Saved adapter + processor to %s", cfg["output_dir"])


def _adapter_base(checkpoint: str) -> str | None:
    """Base model of a PEFT adapter repo/folder, or None if ``checkpoint`` is a full model."""
    import json
    from pathlib import Path

    local = Path(checkpoint) / "adapter_config.json"
    if local.exists():
        return json.loads(local.read_text())["base_model_name_or_path"]
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(checkpoint, "adapter_config.json")
    except Exception:
        return None
    return json.loads(Path(path).read_text())["base_model_name_or_path"]
