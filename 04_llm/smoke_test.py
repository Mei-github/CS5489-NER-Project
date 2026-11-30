import json
import os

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


def call_llm(messages, retries=2):
    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": 0,
        "max_tokens": 512,
        "response_format": {"type": "json_object"},
    }
    last = None
    for _ in range(retries + 1):
        r = requests.post(URL, headers=HEADERS, json=payload, timeout=120)
        if r.status_code != 200:
            last = "HTTP %s: %s" % (r.status_code, r.text[:200])
            continue
        data = r.json()
        content = data["choices"][0]["message"]["content"]
        try:
            obj = json.loads(content)
            ents = obj.get("entities", [])
            if isinstance(ents, list):
                return ents, data
            last = "entities is not a list"
        except Exception as e:
            last = "JSON parse error: %s | raw=%s" % (e, content[:200])
    raise RuntimeError(last)


def show(rec, ents):
    return [(" ".join(rec["tokens"][s:e + 1]), t) for s, e, t in ents]


def main():
    records = load_jsonl("data/test.jsonl")[:5]
    golds, preds = [], []
    total = {"pred": 0, "bad_type": 0, "not_found": 0, "overlap": 0, "ok": 0}
    for rec in records:
        ents, data = call_llm(build_messages(rec))
        tags, stats = align_entities(rec, ents)
        for k in total:
            total[k] += stats[k]
        print("=" * 70)
        print("ID   :", rec["id"], "| model:", data.get("model"))
        print("TEXT :", rec["text"])
        print("GOLD :", show(rec, entities_from_tags(rec["tags"])))
        print("PRED :", show(rec, entities_from_tags(tags)))
        print("ALIGN:", stats)
        golds.append(rec["tags"])
        preds.append(tags)
    print("=" * 70)
    print("micro metrics:", entity_metrics(golds, preds))
    print("align total:", total)


if __name__ == "__main__":
    main()
