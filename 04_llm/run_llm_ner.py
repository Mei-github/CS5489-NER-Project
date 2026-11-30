import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

from ner_common import (align_entities, entities_from_tags, entity_metrics,
                        load_jsonl)
from prompts import build_messages

URL = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-chat"
HEADERS = {
    "Content-Type": "application/json",
    "Authorization": "Bearer " + os.environ["DEEPSEEK_API_KEY"],
}


def call_llm(messages, retries=3):
    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": 0,
        "max_tokens": 512,
        "response_format": {"type": "json_object"},
    }
    last = None
    for attempt in range(retries + 1):
        try:
            r = requests.post(URL, headers=HEADERS, json=payload, timeout=120)
        except Exception as e:
            last = "request error: %s" % e
            time.sleep(2 * (attempt + 1))
            continue
        if r.status_code == 429:
            time.sleep(5 * (attempt + 1))
            last = "429 rate limit"
            continue
        if r.status_code != 200:
            last = "HTTP %s: %s" % (r.status_code, r.text[:200])
            time.sleep(2 * (attempt + 1))
            continue
        data = r.json()
        content = data["choices"][0]["message"]["content"]
        try:
            obj = json.loads(content)
            ents = obj.get("entities", [])
            if not isinstance(ents, list):
                raise ValueError("entities not list")
            return ents, content, data
        except Exception as e:
            last = "parse error: %s | raw=%s" % (e, content[:200])
            time.sleep(1)
    raise RuntimeError(last)


def load_examples(shots, path="data/fewshot_examples.json"):
    if shots <= 0:
        return None
    with open(path, encoding="utf-8") as f:
        pool = json.load(f)
    if len(pool) < shots:
        raise ValueError("need %d examples, only %d" % (shots, len(pool)))
    return pool[:shots]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--shots", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out_path = Path(args.out or "results/%s_%dshot.jsonl" % (args.split, args.shots))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    gold = {r["id"]: r for r in load_jsonl("data/%s.jsonl" % args.split)}
    records = list(gold.values())
    if args.limit:
        records = records[:args.limit]

    done = set()
    if out_path.exists():
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    done.add(json.loads(line)["id"])
    todo = [r for r in records if r["id"] not in done]
    print("total=%d done=%d todo=%d" % (len(records), len(done), len(todo)))

    examples = load_examples(args.shots)
    start = time.time()
    n_ok = n_err = 0

    def work(rec):
        ents, raw, data = call_llm(build_messages(rec, examples))
        tags, stats = align_entities(rec, ents)
        return {
            "id": rec["id"],
            "model": data.get("model"),
            "fingerprint": data.get("system_fingerprint"),
            "entities": ents,
            "raw": raw,
            "tags": tags,
            "stats": stats,
            "usage": data.get("usage", {}),
        }

    with open(out_path, "a", encoding="utf-8") as fout:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futures = {ex.submit(work, r): r for r in todo}
            for i, fut in enumerate(as_completed(futures), 1):
                rec = futures[fut]
                try:
                    row = fut.result()
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fout.flush()
                    n_ok += 1
                except Exception as e:
                    n_err += 1
                    print("FAIL", rec["id"], str(e)[:150])
                if i % 50 == 0:
                    el = time.time() - start
                    print("%d/%d | ok=%d err=%d | %.1fs | %.2f it/s"
                          % (i, len(todo), n_ok, n_err, el, i / el))

    print("\ndone: ok=%d err=%d in %.1fs" % (n_ok, n_err, time.time() - start))

    rows = load_jsonl(str(out_path))
    golds = [gold[r["id"]]["tags"] for r in rows]
    preds = [r["tags"] for r in rows]
    print("micro:", entity_metrics(golds, preds))
    tot = {"pred": 0, "bad_type": 0, "not_found": 0, "overlap": 0, "ok": 0}
    for r in rows:
        for k in tot:
            tot[k] += r["stats"].get(k, 0)
    print("align:", tot)


if __name__ == "__main__":
    main()
