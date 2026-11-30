"""Export the same CoNLL-2003 English dataset and schema used in Group 40."""
import json
from pathlib import Path
import pandas as pd
from datasets import load_dataset

def main():
    dataset = load_dataset("lhoestq/conll2003", trust_remote_code=True)
    names = ["O","B-PER","I-PER","B-ORG","I-ORG","B-LOC","I-LOC","B-MISC","I-MISC"]
    records = []
    for split in ("train","validation","test"):
        label_names = dataset[split].features["ner_tags"].feature.names
        if set(label_names) != set(names):
            raise ValueError("Unexpected dataset labels")
        for i, sample in enumerate(dataset[split]):
            tokens = sample["tokens"]
            tags = [label_names[int(tag)] for tag in sample["ner_tags"]]
            records.append(dict(sentence_id=f"{split}_{i}", split=split,
                text=" ".join(tokens), tokens=json.dumps(tokens,ensure_ascii=False),
                ner_tags=json.dumps(tags,ensure_ascii=False)))
    df = pd.DataFrame(records)
    assert df.split.value_counts().to_dict() == {"train":14041,"validation":3250,"test":3453}
    out = Path(__file__).resolve().parent / "conll2003_all.csv"
    df.to_csv(out,index=False,encoding="utf-8-sig")
    print(out, df.split.value_counts().to_dict())

if __name__ == "__main__":
    main()
