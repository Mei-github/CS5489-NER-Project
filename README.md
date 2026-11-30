# CS5489 — Named Entity Recognition on CoNLL-2003

Group 40 | Semester A 2026/27 | City University of Hong Kong

Three approaches to English named entity recognition: supervised recurrent sequence labeling, pretrained Transformer fine-tuning, and LLM prompting.

## Repository structure

- 01_data: shared dataset preparation.
- 02_bilstm_crf: Member A model, training, CV/ablation CSVs and report notebook.
- 03_bert: Member B fine-tuning, CV recovery, checkpoint evaluation and reported summaries.
- 04_llm: Member C zero/few-shot prompting, evaluation and result summary.
- 05_comparison: held-out test comparison.

## Environment and data

Python 3.10/3.11 recommended; GPU recommended for neural training.

```bash
python -m pip install -r requirements.txt
python 01_data/prepare_data.py
```

The dataset source used in the project is https://huggingface.co/datasets/lhoestq/conll2003. The preparation script exports 14,041 training, 3,250 validation and 3,453 test sentences to 01_data/conll2003_all.csv. It produces sentence_id, split, text, tokens and ner_tags columns, with tokens and BIO labels stored as JSON arrays. If the remote loader is unavailable, use an existing authorized export with that schema at the same path. Dataset redistribution permission is not established; raw corpus and generated text examples are excluded.

For Method A obtain https://nlp.stanford.edu/data/glove.6B.zip and extract glove.6B.100d.txt into 01_data/. Do not commit embeddings.

## Run experiments

From repository root:

```bash
python 02_bilstm_crf/run.py --csv 01_data/conll2003_all.csv --glove 01_data/glove.6B.100d.txt --mode all
python 03_bert/finetune_bert_ner.py --csv 01_data/conll2003_all.csv --model google-bert/bert-base-cased --mode all --out 03_bert/runs
python 03_bert/plot_results.py
```

For exact BERT checkpoint reuse follow 03_bert/README.md. The all mode retrains the final configuration; the reported test result reused the selected search checkpoint.

For Method C, copy the shared CSV to 04_llm/conll2003_all.csv locally, then change directory:

```bash
cd 04_llm
python prepare_data.py
python make_fewshot.py
```

Set DEEPSEEK_API_KEY in your environment (never commit it), then run:

```bash
python run_llm_ner.py --shots 0
python run_llm_ner.py --shots 1
python run_llm_ner.py --shots 3
python run_llm_ner.py --shots 5
python eval_results.py
python plot_results.py
```

API calls may cost money. Model availability and results can change. See each method's README for details.

## Evaluation and limitations

Use entity-level micro precision, recall and F1 with span and type matching. The original test split is held out. A and B used sentence-level shuffled KFold because document IDs were unavailable. B selected its learning rate on the development split before CV; CV is a stability analysis, not nested tuning. Reported aggregate results are preserved separately from future runs. The B summaries are transcribed from experiment outputs; A's CV and ablation tables are supplied CSVs. Full end-to-end training and the remote dataset loader have not been rerun after repository integration.

## Course submission

Submit ProjectGroup_40_Code.zip (necessary code and instructions, no large datasets or weights), a separate report PDF, the Panopto presentation (maximum five minutes, titled Group 40: Named Entity Recognition), and the contribution statement to their designated Canvas assignments by December 1, 2026, 11:59 PM. GitHub is a collaboration repository and does not replace Canvas submission.
