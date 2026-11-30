import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from ner_common import align_entities, entities_from_tags, load_jsonl
from prompts import SYSTEM_PROMPT, gold_entities
from run_llm_ner import call_llm

SCHEMA = ('Output ONLY a JSON object, no markdown, no explanation: '
          '{"entities": [{"text": "...", "type": "PER|LOC|ORG|MISC"}]}. '
          'If there is no entity, output {"entities": []}.')

RULES = ('Rules: 1. Copy each entity text exactly as it appears in the sentence, '
         'keeping the same characters and case. 2. Only output entities that are '
         'explicitly present in the sentence. ')

VARIANTS = {
    "nodef": ("You are an information extraction system for the CoNLL-2003 named "
              "entity recognition task. Extract every named entity mention from the "
              "sentence and label it as PER, LOC, ORG or MISC. " + RULES + SCHEMA),
    "nocopy": SYSTEM_PROMPT.replace(
        "1. Copy each entity text exactly as it appears in the sentence, keeping the same characters and case.\n", ""),
}

TYPES = ["PER", "LOC", "ORG", "MISC"]


def build(record, examples, system):
    msgs = [{"role": "system", "content": system}]
    for ex in examples or []:
        msgs.append({"role": "user", "content": "Sentence: " + ex["text"]})
        msgs.append({"role": "assistant",
                     "content": json.dumps({"entities": gold_entities(ex)}, ensure_ascii=False)})
    msgs.append({"role": "user", "content": "Sentence: " + record["text"]})
    return msgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=list(VARIANTS), required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    system = VARIANTS[args.variant]
    examples = json.load(open("data/fewshot_examples.json", encoding="utf-8"))[:5]
    gold = {r["id"]: r for r in load_jsonl("data/test.jsonl")}
    records = list(gold.values())

    out_path = Path("results/ablate_%s.jsonl" % args.variant)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        for line in open(out_path, encoding="utf-8"):
            if line.strip():
                done.add(json.loads(line)["id"])
    todo = [r for r in records if r["id"] not in done]
    print("variant=%s total=%d done=%d todo=%d" % (args.variant, len(records), len(done), len(todo)))

    def work(rec):
        ents, raw, data = call_llm(build(rec, examples, system))
        tags, stats = align_entities(rec, ents)
        return {"id": rec["id"], "entities": ents, "tags": tags, "stats": stats,
                "raw": raw, "model": data.get("model")}

    start, ok, err = time.time(), 0, 0
    with open(out_path, "a", encoding="utf-8") as fout:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(work, r): r for r in todo}
            for i, fut in enumerate(as_completed(futs), 1):
                try:
                    fout.write(json.dumps(fut.result(), ensure_ascii=False) + "\n")
                    fout.flush()
                    ok += 1
                except Exception as e:
                    err += 1
                    print("FAIL", futs[fut]["id"], str(e)[:120])
                if i % 200 == 0:
                    print("%d/%d ok=%d err=%d %.0fs" % (i, len(todo), ok, err, time.time() - start))

    rows = load_jsonl(str(out_path))
    seen, uniq = set(), []
    for r in rows:
        if r["id"] in seen:
            continue
        seen.add(r["id"]); uniq.append(r)
    tp = fp = fn = 0
    st = {t: [0, 0, 0] for t in TYPES}
    for r in uniq:
        gs = set(entities_from_tags(gold[r["id"]]["tags"]))
        ps = set(entities_from_tags(r["tags"]))
        tp += len(gs & ps); fp += len(ps - gs); fn += len(gs - ps)
        for e in gs & ps:
            st[e[2]][0] += 1
        for e in ps - gs:
            st[e[2]][1] += 1
        for e in gs - ps:
            st[e[2]][2] += 1
    P = tp / (tp + fp); R = tp / (tp + fn); F = 2 * P * R / (P + R)
    print("\ncover=%d/%d | P=%.4f R=%.4f F1=%.4f" % (len(uniq), len(gold), P, R, F))
    for t in TYPES:
        a, b, c = st[t]
        p = a / (a + b) if a + b else 0
        r = a / (a + c) if a + c else 0
        print("  %s F1=%.3f (P%.3f/R%.3f)" % (t, 2 * p * r / (p + r) if p + r else 0, p, r))
    tot = {"not_found": 0, "bad_type": 0, "overlap": 0}
    for r in uniq:
        for k in tot:
            tot[k] += r["stats"].get(k, 0)
    print("align:", tot)


if __name__ == "__main__":
    main()
