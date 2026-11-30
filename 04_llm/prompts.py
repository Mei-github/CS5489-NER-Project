import json

from ner_common import entities_from_tags

SYSTEM_PROMPT = """You are an information extraction system for the CoNLL-2003 named entity recognition task.

Extract every named entity mention from the sentence. Entity types:
- PER: person names
- LOC: locations - countries, cities, states, regions, geographical features
- ORG: organizations - companies, agencies, institutions, sports teams
- MISC: miscellaneous - nationalities, religious or political groups, wars, sports events, awards, titles of works

Rules:
1. Copy each entity text exactly as it appears in the sentence, keeping the same characters and case.
2. Only output entities that are explicitly present in the sentence. Do not invent or normalise.
3. Output ONLY a JSON object with this exact schema, no markdown, no explanation:
{"entities": [{"text": "...", "type": "PER|LOC|ORG|MISC"}]}
4. If there is no entity, output {"entities": []}."""


def gold_entities(record):
    out = []
    for s, e, t in entities_from_tags(record["tags"]):
        out.append({"text": " ".join(record["tokens"][s:e + 1]), "type": t})
    return out


def build_messages(record, examples=None):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex in examples or []:
        messages.append({"role": "user", "content": "Sentence: " + ex["text"]})
        messages.append({
            "role": "assistant",
            "content": json.dumps({"entities": gold_entities(ex)}, ensure_ascii=False),
        })
    messages.append({"role": "user", "content": "Sentence: " + record["text"]})
    return messages
