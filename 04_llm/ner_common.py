import json
import re

LABELS = {"PER", "LOC", "ORG", "MISC"}


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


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


def _norm_map(text):
    chars, idx = [], []
    for i, ch in enumerate(text):
        if ch.isspace():
            continue
        chars.append(ch.lower())
        idx.append(i)
    return "".join(chars), idx


def _locate(text, span):
    pos = text.find(span)
    if pos >= 0:
        return pos, pos + len(span) - 1
    m = re.search(re.escape(span), text, flags=re.IGNORECASE)
    if m:
        return m.start(), m.end() - 1
    ntext, idx = _norm_map(text)
    nspan, _ = _norm_map(span)
    p = ntext.find(nspan)
    if p >= 0:
        return idx[p], idx[p + len(nspan) - 1]
    return None


def _token_span(offsets, cs, ce):
    start = end = None
    for i, (s, e) in enumerate(offsets):
        if e <= cs:
            continue
        if s > ce:
            break
        if start is None:
            start = i
        end = i
    if start is None:
        return None
    return start, end


def align_entities(record, preds):
    tokens = record["tokens"]
    text = record["text"]
    offsets = record["offsets"]
    tags = ["O"] * len(tokens)
    stats = {"pred": 0, "bad_type": 0, "not_found": 0, "overlap": 0, "ok": 0}
    occupied = [False] * len(tokens)
    for p in preds:
        if not isinstance(p, dict):
            stats["bad_type"] += 1
            continue
        stats["pred"] += 1
        typ = str(p.get("type", "")).strip().upper()
        span = str(p.get("text", "")).strip()
        if typ not in LABELS or not span:
            stats["bad_type"] += 1
            continue
        loc = _locate(text, span)
        if loc is None:
            stats["not_found"] += 1
            continue
        ts = _token_span(offsets, loc[0], loc[1])
        if ts is None:
            stats["not_found"] += 1
            continue
        s, e = ts
        if any(occupied[i] for i in range(s, e + 1)):
            stats["overlap"] += 1
            continue
        for i in range(s, e + 1):
            occupied[i] = True
        tags[s] = "B-" + typ
        for i in range(s + 1, e + 1):
            tags[i] = "I-" + typ
        stats["ok"] += 1
    return tags, stats


def entity_metrics(gold_seqs, pred_seqs):
    correct = predicted = gold = 0
    for g, p in zip(gold_seqs, pred_seqs):
        gs = set(entities_from_tags(g))
        ps = set(entities_from_tags(p))
        correct += len(gs & ps)
        gold += len(gs)
        predicted += len(ps)
    prec = correct / predicted if predicted else 0.0
    rec = correct / gold if gold else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1,
            "correct": correct, "pred": predicted, "gold": gold}
