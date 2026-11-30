"""Download, clean, split and encode the NSMC reviews."""

import hashlib
import itertools
import json
import random
import tempfile
import unicodedata
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PREPARED = ROOT / "data" / "prepared"
CHECKPOINTS = ROOT / "checkpoints"
RESULTS = ROOT / "results"
REVISION = "cc0670e872d4ac27bfe36c87456783004b39ef6c"
RAW_SHA256 = {
    "ratings_train.txt": "e03b7d14e9e41be8d464a28057cd25d7396c53e67aa7fd5f7e552c59b0ee2940",
    "ratings_test.txt": "8ac9f64052f11dbf6ae0acb5e038f03d90a76f0eda7820cfb3a92d02edfcebda",
}
LABELS = ("부정", "긍정")
PAD, UNK = "<PAD>", "<UNK>"
TOKEN_EXAMPLES = ("연기가 정말 좋았다!", "CG는 좋았지만 결말은 실망이다.", "연출은 좋았다 🎞️")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as temporary:
        json.dump(value, temporary, ensure_ascii=False, indent=2)
        temporary.write("\n")
    Path(temporary.name).replace(path)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(name):
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / name
    if path.exists() and sha256(path) == RAW_SHA256[name]:
        return path

    url = f"https://raw.githubusercontent.com/e9t/nsmc/{REVISION}/{name}"
    with tempfile.TemporaryDirectory(dir=RAW) as temporary:
        pending = Path(temporary) / name
        with urllib.request.urlopen(url, timeout=60) as response:
            pending.write_bytes(response.read())
        if sha256(pending) != RAW_SHA256[name]:
            raise ValueError(f"SHA-256 불일치: {name}")
        pending.replace(path)
    return path


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(text.split())


def duplicate_key(text):
    # Remove punctuation and spacing for grouping only. The model sees both.
    key = "".join(
        char for char in text if char != " " and not unicodedata.category(char).startswith("P")
    )
    return ("text", key) if key else ("punctuation", text.replace(" ", ""))


def read_source(path):
    groups = {}
    stats = {"raw_rows": 0, "empty_rows": 0, "conflict_groups": 0,
             "conflict_rows": 0, "duplicate_rows": 0}
    with path.open(encoding="utf-8") as stream:
        if stream.readline().strip() != "id\tdocument\tlabel":
            raise ValueError(f"TSV 헤더 오류: {path.name}")
        for line in stream:
            stats["raw_rows"] += 1
            content, label = line.rstrip("\r\n").rsplit("\t", 1)
            review_id, document = content.split("\t", 1)
            normalized = normalize(document)
            if not normalized:
                stats["empty_rows"] += 1
                continue
            row = {"id": review_id, "text": document, "label": int(label)}
            groups.setdefault(duplicate_key(normalized), []).append(row)

    clean = {}
    for key, rows in groups.items():
        if len({row["label"] for row in rows}) > 1:
            stats["conflict_groups"] += 1
            stats["conflict_rows"] += len(rows)
        else:
            clean[key] = rows[0]
            stats["duplicate_rows"] += len(rows) - 1
    return clean, set(groups), stats


def stratified_split(rows, fraction, seed):
    rng = random.Random(seed)
    train, valid = [], []
    for label in range(len(LABELS)):
        group = [row for row in rows if row["label"] == label]
        rng.shuffle(group)
        count = round(len(group) * fraction)
        valid.extend(group[:count])
        train.extend(group[count:])
    rng.shuffle(train)
    rng.shuffle(valid)
    return train, valid


def tokenize(text):
    return list(normalize(text))


def build_vocab(rows, minimum):
    counts = Counter(itertools.chain.from_iterable(tokenize(row["text"]) for row in rows))
    vocabulary = {PAD: 0, UNK: 1}
    for token in sorted(counts, key=lambda token: (-counts[token], token)):
        if counts[token] >= minimum:
            vocabulary[token] = len(vocabulary)
    return vocabulary


def encode(tokens, vocabulary):
    return [vocabulary.get(token, vocabulary[UNK]) for token in tokens]


def token_statistics(rows, vocabulary, max_length):
    total = unknown = truncated = 0
    for row in rows:
        tokens = tokenize(row["text"])
        total += len(tokens)
        unknown += sum(token not in vocabulary for token in tokens)
        truncated += len(tokens) > max_length
    return {
        "tokens_before_truncation": total, "unknown_tokens": unknown,
        "unknown_rate": unknown / total, "truncated_reviews": truncated,
    }


def load_split(name):
    path = PREPARED / f"{name}.jsonl"
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def prepare(config):
    train_pool, _, train_stats = read_source(download("ratings_train.txt"))
    test_pool, test_keys, test_stats = read_source(download("ratings_test.txt"))
    isolated_train = [row for key, row in train_pool.items() if key not in test_keys]
    train_stats["removed_for_official_test_overlap"] = len(train_pool) - len(isolated_train)
    train, valid = stratified_split(isolated_train, config["validation_fraction"], config["seed"])
    splits = {"train": train, "valid": valid, "test": list(test_pool.values())}

    vocabulary = build_vocab(train, config["min_token_frequency"])
    write_json(ROOT / "vocab.json", vocabulary)
    examples = []
    for text in TOKEN_EXAMPLES:
        tokens = tokenize(text)
        examples.append({"text": text, "tokens": tokens, "ids": encode(tokens, vocabulary)})
    write_json(RESULTS / "token_examples.json", examples)
    PREPARED.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source": "https://github.com/e9t/nsmc",
        "revision": REVISION, "raw_sha256": RAW_SHA256, "seed": config["seed"],
        "validation_fraction": config["validation_fraction"],
        "cleanup": {"official_train": train_stats, "official_test": test_stats},
        "min_token_frequency": config["min_token_frequency"],
        "vocabulary_size_including_special_tokens": len(vocabulary),
        "max_length": config["max_length"], "splits": {},
    }
    for name, rows in splits.items():
        path = PREPARED / f"{name}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        counts = Counter(row["label"] for row in rows)
        manifest["splits"][name] = {
            "rows": len(rows), "labels": [counts[0], counts[1]], "sha256": sha256(path),
            **token_statistics(rows, vocabulary, config["max_length"]),
        }
    write_json(RESULTS / "data_summary.json", manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
