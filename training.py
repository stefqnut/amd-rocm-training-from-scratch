from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import random

import torch
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from thesis_ml.cli import GENERATORS
from thesis_ml.ml.tinycyber import LABELS, load_events, sha256_file
from thesis_ml.processing.merging import merge
from thesis_ml.reporting.export import export
from thesis_ml.validation.quality import validate


def build_corpus(events: list[dict]) -> list[str]:
    corpus = []
    for event in events:
        payload = json.dumps(event["features"], ensure_ascii=True, sort_keys=True)
        corpus.append(
            "### Task: assess a synthetic cyber event.\n"
            f"Source: {event['source']}\nType: {event['event_type']}\n"
            f"Severity: {event['severity']}\nFeatures: {payload}\n"
            f"Assessment: {event['label']}\n"
            "This example is synthetic and is not evidence about a real system.\n"
        )
        corpus.append(
            f"A {event['event_type']} event from {event['source']} has label {event['label']}. "
            f"Its scenario is {event['scenario_id']}. Features: {payload}\n"
        )
    corpus.extend([
        "Cybersecurity triage should preserve provenance, timestamps, and uncertainty. "
        "A synthetic label is a scenario annotation, not a confirmed incident finding.",
        "A model trained only on synthetic data can learn generator artifacts and must not be used for operational security decisions.",
        "Separate scenarios before fitting preprocessing parameters to avoid train-test leakage.",
    ])
    return corpus


def load_or_generate_dataset(config: dict, dataset_path: Path) -> list[dict]:
    if dataset_path.exists():
        return load_events(dataset_path)
    rng = random.Random(config["seed"])
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    sources = config["sources"]
    base, remainder = divmod(config["source_rows"], len(sources))
    collections = []
    for index, name in enumerate(sources):
        count = base + (index < remainder)
        if count:
            collections.append(GENERATORS[name](count, rng, start))
    events = merge(*collections)
    quality = validate(events)
    if not quality["valid"]:
        raise RuntimeError("Generated dataset failed validation: " + "; ".join(quality["issues"]))
    export(events, dataset_path.parent, ("json",), config["seed"])
    return load_events(dataset_path)


def select_device(cfg: dict) -> str:
    """Returnează 'cuda' dacă este disponibil (NVIDIA CUDA sau AMD ROCm via HIP), altfel 'cpu'."""
    use_cuda = torch.cuda.is_available()
    hip = getattr(torch.version, "hip", None)
    if use_cuda and hip:
        print(f"Detectat dispozitiv: cuda (ROCm / AMD HIP {hip})")
    elif use_cuda:
        print("Detectat dispozitiv: cuda (NVIDIA)")
    else:
        print("Detectat dispozitiv: cpu")
    return "cuda" if use_cuda else "cpu"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/tinycyber_model.json")
    parser.add_argument("--output", default="artifacts/tinycyber-hf")
    parser.add_argument("--dataset", default="datasets/synthetic/events.json",
                        help="Existing canonical events.json dataset; generated through the project pipeline if absent")
    parser.add_argument("--max-steps", type=int, help="Override training steps for a short GPU smoke run")
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(cfg.get("threads", 2))

    device = select_device(cfg)
    use_amp = bool(cfg.get("use_amp", False)) and device == "cuda"
    amp_dtype = torch.float16 if use_amp else torch.float32
    if use_amp:
        print("Mixed precision (AMP) activat.")

    dataset_path = Path(args.dataset)
    events = load_or_generate_dataset(cfg, dataset_path)
    training_events = [event for event in events if event.get("label") in LABELS]
    if not training_events:
        raise RuntimeError("The selected dataset contains no labelled events for supervised language-model training")
    corpus = build_corpus(training_events)

    tokenizer = Tokenizer(models.BPE(unk_token=" "))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.train_from_iterator(corpus, trainers.BpeTrainer(
        vocab_size=cfg["vocab_size"], min_frequency=2,
        special_tokens=[" ", "", "
