import json
import random
import re

from ner_common import entities_from_tags, load_jsonl


def has_alpha(tok):
    return re.search(r"[A-Za-z]", tok) is not None


def jaccard(a, b):
    A, B = set(a), set(b)
    return len(A & B) / max(1, len(A | B))


def main():
    pool = load_jsonl("data/train.jsonl")
    cand = []
    for r in pool:
        toks = r["tokens"]
        n = len(toks)
        if not (14 <= n <= 28):
            continue
        if toks[-1] not in {".", "!"}:
            continue
        if not has_alpha(toks[0]) or toks[0] in {"-", "--"}:
            continue
        ents = entities_from_tags(r["tags"])
        types = {t for _, _, t in ents}
        if not (2 <= len(ents) <= 4) or len(types) < 2:
            continue
        alpha = sum(has_alpha(t) for t in toks) / n
        upper = sum(1 for t in toks if t.isupper() and len(t) > 1) / n
        if alpha < 0.8 or upper > 0.4:
            continue
        cand.append((r, types, n))

    rng = random.Random(42)
    rng.shuffle(cand)

    chosen = []

    def diverse(r):
        if any(jaccard(r["tokens"], c["tokens"]) >= 0.35 for c in chosen):
            return False
        if len(r["tokens"]) in {len(c["tokens"]) for c in chosen}:
            return False
        return True

    covered = set()
    for r, types, n in cand:
        if len(chosen) >= 5:
            break
        if (types - covered) and diverse(r):
            chosen.append(r)
            covered |= types
    for r, types, n in cand:
        if len(chosen) >= 5:
            break
        if all(jaccard(r["tokens"], c["tokens"]) < 0.35 for c in chosen):
            chosen.append(r)

    chosen.sort(key=lambda r: (-len({t for _, _, t in entities_from_tags(r["tags"])}),
                               len(r["tokens"])))

    with open("data/fewshot_examples.json", "w", encoding="utf-8") as f:
        json.dump(chosen, f, ensure_ascii=False, indent=1)

    print("covered types:", sorted(covered))
    for i, r in enumerate(chosen, 1):
        ents = [(" ".join(r["tokens"][s:e + 1]), t)
                for s, e, t in entities_from_tags(r["tags"])]
        types_str = ",".join(sorted({t for _, _, t in entities_from_tags(r["tags"])}))
        print("---", i, "| type:", types_str, "| len:", len(r["tokens"]))
        print("TEXT:", r["text"])
        print("ENTS:", ents)


if __name__ == "__main__":
    main()
