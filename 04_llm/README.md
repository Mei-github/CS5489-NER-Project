# Method C — LLM Prompting

Original implementation and experimental summary supplied by Member C. Imported into the Group 40 repository without claiming authorship of the original work.

## Setup

Run all commands from the `04_llm/` directory. Install the dependencies with `python -m pip install -r requirements.txt`.

Dataset: [lhoestq/conll2003](https://huggingface.co/datasets/lhoestq/conll2003). Obtain the group's exported `conll2003_all.csv` locally (14,041 train, 3,250 validation, 3,453 test). Required columns: sentence_id, split, tokens, ner_tags, text; tokens and ner_tags are serialized lists of words and BIO labels. Place the CSV next to prepare_data.py. The raw corpus is excluded from Git until redistribution permissions are confirmed.

```bash
python prepare_data.py
python make_fewshot.py
```

These scripts generate data/train.jsonl, data/validation.jsonl, data/test.jsonl, data/fewshot_pool.jsonl and data/fewshot_examples.json. Set DEEPSEEK_API_KEY in your local environment; never commit credentials. The following experiments send requests to the DeepSeek API and can incur charges.

```bash
python smoke_test.py
python run_llm_ner.py --shots 0
python run_llm_ner.py --shots 1
python run_llm_ner.py --shots 3
python run_llm_ner.py --shots 5
python eval_results.py
python plot_results.py
python stratify.py
python run_ablation.py --variant nodef
```

The original aggregate results are in results/summary.csv. To plot the reported results without API requests, run python plot_results.py directly. Raw predictions, examples containing corpus text, and generated datasets are not included in this initial import. API model availability and outputs may change over time.
