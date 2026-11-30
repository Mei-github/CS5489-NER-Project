import csv
import glob
import json
from collections import Counter

from ner_common import entities_from_tags, load_jsonl

TYPES = ["PER", "LOC", "ORG", "MISC"]


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def per_type(golds, preds):
    st = {t: [0, 0, 0] for t in TYPES}
    for g, p in zip(golds, preds):
        gs, ps = set(entities_from_tags(g)), set(entities_from_tags(p))
        for e in gs & ps:
            st[e[2]][0] += 1
        for e in ps - gs:
            st[e[2]][1] += 1
        for e in gs - ps:
            st[e[2]][2] += 1
    return {t: prf(*st[t]) for t in TYPES}


def classify(gs, ps):
    exact = gs & ps
    rest_g, rest_p = gs - exact, ps - exact
    type_conf, boundary = [], []
    mg, mp = set(), set()
    for ge in list(rest_g):
        for pe in list(rest_p):
            if pe in mp:
                continue
            if ge[0] == pe[0] and ge[1] == pe[1]:
                type_conf.append((ge, pe))
                mg.add(ge); mp.add(pe)
                break
    for ge in list(rest_g - mg):
        for pe in list(rest_p - mp):
            if pe in mp:
                continue
            if not (ge[1] < pe[0] or pe[1] < ge[0]):
                boundary.append((ge, pe))
                mg.add(ge); mp.add(pe)
                break
    return exact, type_conf, boundary, rest_g - mg, rest_p - mp


def text_of(rec, ent):
    s, e, t = ent
    return " ".join(rec["tokens"][s:e + 1])


def main():
    gold = {r["id"]: r for r in load_jsonl("data/test.jsonl")}
    summary = []
    for path in sorted(glob.glob("results/test_*shot.jsonl")):
        seen, rows = set(), []
        for r in load_jsonl(path):
            if r["id"] in seen:
                continue
            seen.add(r["id"]); rows.append(r)
        golds = [gold[r["id"]]["tags"] for r in rows]
        preds = [r["tags"] for r in rows]

        tp = fp = fn = 0
        for g, p in zip(golds, preds):
            gs, ps = set(entities_from_tags(g)), set(entities_from_tags(p))
            tp += len(gs & ps); fp += len(ps - gs); fn += len(gs - ps)
        P, R, F = prf(tp, fp, fn)
        pt = per_type(golds, preds)

        agg = Counter()
        conf_pairs = Counter()
        examples = {"type_conf": [], "boundary": [], "spurious": [], "missed": []}
        for r in rows:
            rec = gold[r["id"]]
            gs = set(entities_from_tags(rec["tags"]))
            ps = set(entities_from_tags(r["tags"]))
            exact, tc, bd, mi, sp = classify(gs, ps)
            agg["type_conf"] += len(tc); agg["boundary"] += len(bd)
            agg["spurious"] += len(sp); agg["missed"] += len(mi)
            for ge, pe in tc:
                conf_pairs[ge[2] + "->" + pe[2]] += 1
            if len(examples["type_conf"]) < 20:
                for ge, pe in tc[:1]:
                    examples["type_conf"].append([rec["text"], text_of(rec, ge), ge[2], text_of(rec, pe), pe[2]])
            if len(examples["boundary"]) < 20:
                for ge, pe in bd[:1]:
                    examples["boundary"].append([rec["text"], text_of(rec, ge), text_of(rec, pe)])
            if len(examples["spurious"]) < 20:
                for e in list(sp)[:1]:
                    examples["spurious"].append([rec["text"], text_of(rec, e), e[2]])
            if len(examples["missed"]) < 20:
                for e in list(mi)[:1]:
                    examples["missed"].append([rec["text"], text_of(rec, e), e[2]])

        shot = path.split("_")[-1].replace("shot.jsonl", "")
        print("=" * 78)
        print("SHOT=%s | n=%d | P=%.4f R=%.4f F1=%.4f | tp=%d fp=%d fn=%d"
              % (shot, len(rows), P, R, F, tp, fp, fn))
        print("  " + " | ".join("%s F1=%.3f (P%.3f/R%.3f)" % (t, pt[t][2], pt[t][0], pt[t][1]) for t in TYPES))
        print("  errors: type_conf=%d boundary=%d spurious=%d missed=%d"
              % (agg["type_conf"], agg["boundary"], agg["spurious"], agg["missed"]))
        print("  top confusion:", conf_pairs.most_common(5))

        with open("results/error_analysis_%s.json" % shot, "w", encoding="utf-8") as f:
            json.dump({"shot": shot, "n": len(rows), "P": P, "R": R, "F1": F,
                       "tp": tp, "fp": fp, "fn": fn,
                       "per_type": {t: {"P": pt[t][0], "R": pt[t][1], "F1": pt[t][2]} for t in TYPES},
                       "errors": dict(agg),
                       "confusion": dict(conf_pairs.most_common()),
                       "examples": examples}, f, ensure_ascii=False, indent=1)

        summary.append([shot, len(rows), P, R, F] + [round(pt[t][2], 4) for t in TYPES])

    with open("results/summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["shot", "n", "P", "R", "F1"] + ["F1_" + t for t in TYPES])
        w.writerows(summary)
    print("\nsaved: results/summary.csv, results/error_analysis_*.json")


if __name__ == "__main__":
    main()
