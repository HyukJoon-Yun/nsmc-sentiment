"""Train on train, select on valid, and evaluate fixed checkpoints on test."""

import hashlib
import json
import platform
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import (
    CHECKPOINTS, LABELS, PREPARED, RESULTS, ROOT, load_split, read_json, sha256,
    tokenize, write_json,
)
from .model import TextCNN, batch_encode, probabilities


def configure_runtime(config):
    torch.set_num_threads(config["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    torch.backends.mkldnn.deterministic = True


def experiment_inputs(config):
    vocabulary = read_json(ROOT / "vocab.json")
    manifest = read_json(RESULTS / "data_summary.json")
    for setting in ("seed", "validation_fraction", "min_token_frequency", "max_length"):
        if manifest[setting] != config[setting]:
            raise ValueError(f"{setting} 설정이 전처리 기록과 다릅니다. prepare부터 다시 실행하세요.")
    identifying_data = (config, manifest, vocabulary)
    run_id = hashlib.sha256(
        json.dumps(identifying_data, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    return vocabulary, manifest, run_id


def checked_split(name, manifest):
    expected = manifest["splits"][name]["sha256"]
    if sha256(PREPARED / f"{name}.jsonl") != expected:
        raise ValueError(f"{name} 분할이 기록과 다릅니다. prepare부터 다시 실행하세요.")
    return load_split(name)


def make_tensors(rows, vocabulary, config):
    ids = batch_encode([row["text"] for row in rows], vocabulary, config["max_length"])
    labels = torch.tensor([row["label"] for row in rows], dtype=torch.long)
    return ids, labels


def metrics(gold, predicted):
    matrix = torch.bincount(2 * gold + predicted, minlength=4).reshape(2, 2)
    rows = []
    for index, label in enumerate(LABELS):
        correct = int(matrix[index, index])
        support = int(matrix[index].sum())
        predicted_count = int(matrix[:, index].sum())
        rows.append({
            "label": label, "support": support,
            "precision": correct / predicted_count if predicted_count else 0.0,
            "recall": correct / support if support else 0.0,
            "f1": 2 * correct / (support + predicted_count)
            if support + predicted_count else 0.0,
        })
    return {
        "rows": len(gold),
        "accuracy": int(matrix.trace()) / len(gold),
        "macro_f1": sum(row["f1"] for row in rows) / len(LABELS),
        "confusion_matrix": matrix.tolist(),
        "per_class": rows,
    }


def save_checkpoint(model, run_id, variant, epoch):
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=CHECKPOINTS) as directory:
        pending = Path(directory) / f"{variant}.pt"
        torch.save({
            "run_id": run_id, "variant": variant, "epoch": epoch,
            "state_dict": model.state_dict(),
        }, pending)
        pending.replace(CHECKPOINTS / f"{variant}.pt")


def load_model(config, vocabulary, selection, variant):
    checkpoint = torch.load(CHECKPOINTS / f"{variant}.pt", map_location="cpu", weights_only=True)
    if (
        checkpoint["run_id"] != selection["run_id"]
        or checkpoint["variant"] != variant
        or checkpoint["epoch"] != selection["variants"][variant]["best_epoch"]
    ):
        raise ValueError(f"{variant} 체크포인트와 validation 선택 기록이 일치하지 않습니다.")
    model = TextCNN(len(vocabulary), config, variant)
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()


def train_variant(config, vocabulary_size, run_id, variant, train_data, valid_data):
    torch.manual_seed(config["seed"])
    shuffle = torch.Generator().manual_seed(config["seed"])
    model = TextCNN(vocabulary_size, config, variant)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()
    torch.manual_seed(config["seed"])
    x_train, y_train = train_data
    x_valid, y_valid = valid_data
    history = []
    best_score, best_epoch = -1.0, None
    for epoch in range(1, config["epochs"] + 1):
        start = time.monotonic()
        model.train()
        total_loss = 0.0
        for indices in torch.randperm(len(y_train), generator=shuffle).split(config["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x_train[indices]), y_train[indices])
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(indices)

        predicted = probabilities(model, x_valid, config["batch_size"]).argmax(1)
        scores = metrics(y_valid, predicted)
        history.append({"epoch": epoch, "train_loss": total_loss / len(y_train), **scores})
        if scores["macro_f1"] > best_score:
            best_score, best_epoch = scores["macro_f1"], epoch
            save_checkpoint(model, run_id, variant, epoch)
        print(
            f"{variant} epoch {epoch}: loss={total_loss / len(y_train):.4f} "
            f"valid macro-F1={scores['macro_f1']:.4f} ({time.monotonic() - start:.1f}s)",
            flush=True,
        )
    return {"dropout": config["dropout"][variant], "best_epoch": best_epoch, "history": history}


def train(config):
    configure_runtime(config)
    vocabulary, manifest, run_id = experiment_inputs(config)
    train_data = make_tensors(checked_split("train", manifest), vocabulary, config)
    valid_data = make_tensors(checked_split("valid", manifest), vocabulary, config)
    y_train = train_data[1]
    y_valid = valid_data[1]
    majority = int(y_train.bincount(minlength=2).argmax())
    variants = {}
    for variant in ("B", "C"):
        variants[variant] = train_variant(
            config, len(vocabulary), run_id, variant, train_data, valid_data
        )
    validation = {"A": metrics(y_valid, torch.full_like(y_valid, majority))}
    for variant, run in variants.items():
        validation[variant] = run["history"][run["best_epoch"] - 1]
    selected = max(variants, key=lambda name: validation[name]["macro_f1"])
    selection = {
        "run_id": run_id, "selection_metric": "validation macro-F1",
        "majority_label": majority, "selected_model": selected,
        "validation": validation, "variants": variants,
        "environment": {
            "python": platform.python_version(), "torch": str(torch.__version__),
            "numpy": np.__version__, "platform": platform.platform(),
            "device": "cpu", "threads": config["cpu_threads"],
        },
    }
    write_json(RESULTS / "selection.json", selection)
    print(f"validation에서 선택한 모델: {selected}", flush=True)


def read_selection(config):
    vocabulary, manifest, run_id = experiment_inputs(config)
    selection = read_json(RESULTS / "selection.json")
    if selection["run_id"] != run_id:
        raise ValueError("현재 설정, 어휘 또는 분할이 validation 선택 기록과 다릅니다.")
    return vocabulary, manifest, selection


def length_metrics(rows, gold, predicted):
    lengths = torch.tensor([len(tokenize(row["text"])) for row in rows])
    groups = [(1, 19), (20, 49), (50, 96), (97, None)]
    scores = []
    for low, high in groups:
        mask = lengths >= low
        if high is not None:
            mask &= lengths <= high
        if mask.any():
            scores.append({"min_tokens": low, "max_tokens": high, **metrics(gold[mask], predicted[mask])})
    return scores


def evaluate(config):
    configure_runtime(config)
    vocabulary, manifest, selection = read_selection(config)
    models = {variant: load_model(config, vocabulary, selection, variant) for variant in ("B", "C")}
    rows = checked_split("test", manifest)
    ids, gold = make_tensors(rows, vocabulary, config)
    test = {"A": metrics(gold, torch.full_like(gold, selection["majority_label"]))}
    selected = selection["selected_model"]
    for variant, model in models.items():
        probs = probabilities(model, ids, config["batch_size"])
        predicted = probs.argmax(dim=1)
        test[variant] = metrics(gold, predicted)
        if variant == selected:
            by_length = length_metrics(rows, gold, predicted)
            cases = [
                {**row, "prediction": label, "probabilities": scores}
                for row, label, scores in zip(rows, predicted.tolist(), probs.tolist(), strict=True)
                if row["label"] != label
            ]
            write_json(CHECKPOINTS / "test_errors.json", cases)
    write_json(RESULTS / "test_metrics.json", {
        "run_id": selection["run_id"], "selected_model": selected,
        "test_sha256": manifest["splits"]["test"]["sha256"],
        "label_order": LABELS, "models": test, "selected_model_by_length": by_length,
    })
    for variant, scores in test.items():
        print(f"{variant} test accuracy={scores['accuracy']:.6f} macro-F1={scores['macro_f1']:.6f}")


def predict(config, examples, variant):
    configure_runtime(config)
    vocabulary, _, selection = read_selection(config)
    variant = selection["selected_model"] if variant is None else variant
    ids = batch_encode([row["text"] for row in examples], vocabulary, config["max_length"])
    if variant == "A":
        distribution = torch.zeros((len(ids), 2))
        distribution[:, selection["majority_label"]] = 1.0
    else:
        model = load_model(config, vocabulary, selection, variant)
        distribution = probabilities(model, ids, config["batch_size"])
    predictions = []
    for row, values in zip(examples, distribution.tolist(), strict=True):
        label = max(range(len(LABELS)), key=values.__getitem__)
        predictions.append({
            **row, "prediction": label, "prediction_label": LABELS[label],
            "probabilities": {"negative": values[0], "positive": values[1]},
        })
    return {"model": variant, "predictions": predictions}
