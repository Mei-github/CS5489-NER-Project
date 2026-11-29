# CS5489 — Named Entity Recognition on CoNLL-2003

Course project, Semester A 2026/27. Group number: to be supplied by the team.

## 1. Project organization

| Folder | Contents | Status |
|---|---|---|
| 01_data | Dataset preparation | Script supplied |
| 02_bilstm_crf | Member A: BiLSTM, CRF, GloVe, CharCNN | Existing CV and ablation results |
| 03_bert | Member B: BERT token classification | Implementation supplied; training pending |
| 04_llm | Member C: zero/few-shot NER | Awaiting member C files |
| 05_comparison | Held-out test comparison | Partial |
| 06_report | Report source materials | Member A draft supplied |
| 07_presentation | Presentation materials | Pending |

## 2. Environment

Python 3.10 or 3.11 recommended. GPU recommended for neural training.

```bash
python -m venv .venv
# Activate the environment before installing dependencies.
pip install -r requirements.txt
```

## 3. Dataset download and preprocessing

Dataset: CoNLL-2003 English, https://huggingface.co/datasets/lhoestq/conll2003 (the source used in the team's original preprocessing notebook). Run from the repository root:

```bash
python 01_data/prepare_data.py
```

Alternatively, place the team's existing `conll2003_all.csv` at `01_data/conll2003_all.csv`. The script exports the official train, validation and test splits with columns `sentence_id`, `split`, `text`, `tokens`, `ner_tags`. Tokens and labels are JSON arrays. No further preprocessing is required. The original dataset is not bundled. Dataset download has not been tested in this environment; if the repository loader is unavailable, use the team's existing CSV.

For Member A, download GloVe 6B from https://nlp.stanford.edu/projects/glove/ (archive: https://nlp.stanford.edu/data/glove.6B.zip), extract `glove.6B.100d.txt` into `01_data/`. Do not commit the archive or embeddings.

## 4. Run experiments

From repository root:

```bash
python 02_bilstm_crf/run.py --csv 01_data/conll2003_all.csv --glove 01_data/glove.6B.100d.txt --mode all
python 03_bert/finetune_bert_ner.py --csv 01_data/conll2003_all.csv --mode check
python 03_bert/finetune_bert_ner.py --csv 01_data/conll2003_all.csv --mode all --out 03_bert/results
python 03_bert/plot_results.py --out 03_bert/results
```

For CV-based BERT learning-rate selection use `--mode all --cv-tune --out 03_bert/results_cv_tuned` instead. Default CV is a stability analysis at the development-selected rate. The dataset has no document IDs, so sentence-level shuffled KFold is used. Test is excluded from tuning. Member A's original `run_all` argument error was corrected and a CLI wrapper added; full training has not been rerun.

## 5. Evaluation

Entity-level micro precision, recall and F1 with exact span/type match. Compare only held-out test metrics against held-out test metrics. Keep CV separate. Record hardware and timing protocol. Existing Member A results are preserved; no BERT or LLM results are fabricated.

## 6. Submission

Submit one ZIP named `ProjectGroup_[YourGroupNumber]_Code.zip` on Canvas, with this README and all required source files. Exclude datasets, caches, weights and credentials. Submit the final report as a separate PDF and embed the Panopto video (maximum five minutes, title `Group X: Y`) in the designated Canvas assignment. Submit the group contribution statement separately. Due December 1, 2026 at 11:59 PM. GitHub is for collaboration, not a substitute for Canvas submission.
