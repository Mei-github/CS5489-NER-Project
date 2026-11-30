import re

from ner_common import entities_from_tags, entity_metrics, load_jsonl


def group_of(tokens):
    n = len(tokens)
    if n == 0:
        return "normal"
    num_ratio = sum(1 for t in tokens if re.search(r"\d", t)) / n
    words = [t for t in tokens if len(t) > 1]
    up_ratio = sum(1 for t in words if t.isupper()) / len(words) if words else 0.0
    if num_ratio >= 0.30 or up_ratio >= 0.60:
        return "structured"
    return "normal"


def main():
    gold = {r["id"]: r for r in load_jsonl("data/test.jsonl")}
    groups = {r["id"]: group_of(r["tokens"]) for r in gold.values()}
    print("test sentences: structured=%d normal=%d"
          % (sum(1 for g in groups.values() if g == "structured"),
             sum(1 for g in groups.values() if g == "normal")))

    for shot in ["0", "5"]:
        rows = load_jsonl("results/test_%sshot.jsonl" % shot)
        golds = {"normal": [], "structured": []}
        preds = {"normal": [], "structured": []}
        errs = {"normal": 0, "structured": 0}
        for r in rows:
            rec = gold[r["id"]]
            g = groups[r["id"]]
            golds[g].append(rec["tags"])
            preds[g].append(r["tags"])
            gs = set(entities_from_tags(rec["tags"]))
            ps = set(entities_from_tags(r["tags"]))
            errs[g] += len(gs - ps) + len(ps - gs)
        total_err = max(1, errs["normal"] + errs["structured"])
        for g in ["normal", "structured"]:
            m = entity_metrics(golds[g], preds[g])
            n_ent = sum(len(set(entities_from_tags(t))) for t in golds[g])
            print("%s-shot | %-11s n_sent=%4d n_ent=%4d | P=%.4f R=%.4f F1=%.4f | err_share=%.1f%%"
                  % (shot, g, len(golds[g]), n_ent, m["precision"], m["recall"],
                     m["f1"], 100.0 * errs[g] / total_err))


if __name__ == "__main__":
    main()
