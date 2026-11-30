import ast
import json
from collections import Counter
from pathlib import Path

import pandas as pd

CSV_PATH = "conll2003_all.csv"
OUT_DIR = Path("data")


def parse_list(v):
    if isinstance(v, (list, tuple)):
        return list(v)
    s = str(v)
    try:
        return json.loads(s)
    except Exception:
        return ast.literal_eval(s)


def entities_from_tags(tags):
    ents, start, typ = [], None, None
    for i, tag in enumerate(list(tags) + ["O"]):
        if tag == "O" or "-" not in tag:
            prefix, cur = "O", None
        else:
            prefix, cur = tag.split("-", 1)
        if prefix == "B" or (prefix == "I" and cur != typ):
            if start is not None:
                ents.append((start, i - 1, typ))
            start, typ = i, cur
        elif prefix == "O":
            if start is not None:
                ents.append((start, i - 1, typ))
            start, typ = None, None
    return ents


def main():
    OUT_DIR.mkdir(exist_ok=True)
    df = pd.read_csv(CSV_PATH)
    print("columns:", list(df.columns))
    print("rows:", len(df))
    print(df["split"].value_counts().to_string())

    mismatch = 0
    buckets = {"train": [], "validation": [], "test": []}
    for _, row in df.iterrows():
        tokens = [str(t) for t in parse_list(row["tokens"])]
        tags = [str(t) for t in parse_list(row["ner_tags"])]
        assert len(tokens) == len(tags), row["sentence_id"]

        text = " ".join(tokens)
        if str(row["text"]) != text:
            mismatch += 1

        offsets, pos = [], 0
        for t in tokens:
            offsets.append([pos, pos + len(t)])
            pos += len(t) + 1

        buckets[str(row["split"]).strip().lower()].append({
            "id": str(row["sentence_id"]),
            "tokens": tokens,
            "tags": tags,
            "text": text,
            "offsets": offsets,
        })

    print("\ntext vs join(tokens) mismatch:", mismatch)

    for split, recs in buckets.items():
        path = OUT_DIR / (split + ".jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        n_tok = sum(len(r["tokens"]) for r in recs)
        ents = Counter()
        for r in recs:
            for _, _, typ in entities_from_tags(r["tags"]):
                ents[typ] += 1
        lengths = sorted(len(r["tokens"]) for r in recs)
        print("\n[%s] %d sentences | %d tokens" % (split, len(recs), n_tok))
        print("  entities:", dict(ents), "| total", sum(ents.values()))
        print("  len max=%d p99=%d p95=%d mean=%.1f" % (
            lengths[-1],
            lengths[int(len(lengths) * 0.99)],
            lengths[int(len(lengths) * 0.95)],
            n_tok / len(recs),
        ))

    pool = []
    for r in buckets["train"]:
        n_ent = len(entities_from_tags(r["tags"]))
        if 8 <= len(r["tokens"]) <= 40 and 1 <= n_ent <= 3:
            pool.append(r)
    with open(OUT_DIR / "fewshot_pool.jsonl", "w", encoding="utf-8") as f:
        for r in pool:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("\nfew-shot pool:", len(pool), "-> data/fewshot_pool.jsonl")


if __name__ == "__main__":
    main()
