# CS5489 — Named Entity Recognition (Group 40)

City University of Hong Kong | Machine Learning: Algorithms & Applications | Semester A 2026/27

This project compares a supervised GloVe/CharCNN/BiLSTM-CRF, BERT token classification and hosted LLM zero/few-shot extraction on the official English CoNLL-2003 splits. The code archive is self-contained with respect to project source files; publicly downloadable data, pretrained weights and API credentials must be obtained separately.

## 1. Environment

Use Python 3.10 or 3.11 in a clean virtual environment. A CUDA GPU is recommended for A/B; CPU is supported but substantially slower. Install a PyTorch build compatible with your CUDA version if necessary. From the directory containing this README:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The BERT experiment used transformers 4.48.3, accelerate 1.3.0, seqeval 1.2.2 and a Tesla T4. Other dependency versions are compatible targets, not an exact historical environment lock. The data loader uses datasets 3.6.0 to support the legacy dataset script. Internet access is required for initial dataset/model downloads and C API inference.

## 2. Dataset and preprocessing

Source: https://huggingface.co/datasets/lhoestq/conll2003 (English CoNLL-2003). Original benchmark: https://www.clips.uantwerpen.be/conll2003/ner/ . Run:

```bash
python 01_data/prepare_data.py
python 01_data/explore_data.py --csv 01_data/conll2003_all.csv
```

The first command exports `01_data/conll2003_all.csv` (one sentence per row, `sentence_id`, `split`, `text`, `tokens`, `ner_tags`). Tokens and tags are JSON arrays; tags are strings in the nine BIO classes. Expected counts: 14,041 training; 3,250 validation; 3,453 test. The script reads the source label metadata rather than assuming integer IDs. If the remote legacy loader is unavailable, place an authorized copy of the team's CSV with this exact schema at the same path. No document IDs are available in the original CSV; sentence-level shuffled KFold is used instead of GroupKFold. The exploration command generates split statistics, entity counts, sentence-length plots and training-only standardized PCA. The PCA is exploratory, not part of the NER training pipeline.

## 3. Member A — BiLSTM-CRF

Download Stanford GloVe 6B: https://nlp.stanford.edu/data/glove.6B.zip ; extract `glove.6B.100d.txt` into `01_data/`. No GloVe weights are included.

```bash
python 02_bilstm_crf/run.py --csv 01_data/conll2003_all.csv --glove 01_data/glove.6B.100d.txt --mode cv
python 02_bilstm_crf/run.py --csv 01_data/conll2003_all.csv --glove 01_data/glove.6B.100d.txt --mode ablation
python 02_bilstm_crf/run.py --csv 01_data/conll2003_all.csv --glove 01_data/glove.6B.100d.txt --mode final
```

`--mode all` runs these three stages. CV compares random/GloVe embeddings crossed with Softmax/CRF, using no CharCNN in the four CV variants. The separate ablation uses GloVe+CharCNN+BiLSTM-CRF and varies learning rate/hidden dimension. The final configuration uses 100-dimensional GloVe, 30-dimensional character embeddings, 30 CNN filters, hidden size 200, dropout 0.5, Adam, LR 0.0005, batch size 32, max 50 epochs, patience 8, gradient clipping 5 and seed 42. Results from new runs are saved in timestamped `ner_experiment_outputs/` directories. The supplied model source is retained; the wrapper invokes each method directly. The historical CV and ablation CSVs are original, and their summary is recomputed.

## 4. Member B — BERT

Model: https://huggingface.co/google-bert/bert-base-cased . First WordPiece per word receives its BIO target; special tokens and continuation pieces receive -100. AdamW, linear schedule, warmup 10%, weight decay 0.01, batch 16, accumulation 2, three epochs, seed 42, best development entity F1, early stopping patience 2.

```bash
python 03_bert/finetune_bert_ner.py --csv 01_data/conll2003_all.csv --mode check --out 03_bert/runs
python 03_bert/finetune_bert_ner.py --csv 01_data/conll2003_all.csv --model google-bert/bert-base-cased --mode search --out 03_bert/runs
python 03_bert/finetune_bert_ner.py --csv 01_data/conll2003_all.csv --model google-bert/bert-base-cased --mode cv --lr 5e-5 --out 03_bert/runs
```

Search tests 1e-5, 2e-5, 3e-5 and 5e-5 on the official development split. CV uses the selected rate on the pooled train/dev set, with seed 42 for splitting and seed+fold for model training. Completed folds are saved atomically in `completed_fold.json` and reused only with identical dataset SHA-256 and configuration. An interrupted fold restarts from scratch; this is not mid-epoch checkpoint recovery. Old cache files from the interrupted experiment are not automatically imported. Use the same output directory and flags to resume. `--cv-tune` optionally runs all four rates on five folds (20 runs); this was NOT the historical BERT experiment.

To reproduce the actual final evaluation protocol (reuse selected checkpoint, no retraining), read `best_checkpoint` from the new search CSV, then run:

```bash
python 03_bert/finetune_bert_ner.py --csv 01_data/conll2003_all.csv --model google-bert/bert-base-cased --mode final --lr 5e-5 --checkpoint 03_bert/runs/lr_5e-05/checkpoints/checkpoint-1317 --out 03_bert/runs
```

Replace the example checkpoint path with the actual selected checkpoint. Only use a checkpoint selected without the test set. Without `--checkpoint`, final mode retrains the chosen configuration. `--mode all` performs search, CV and a fresh final training run. The original final test was performed using the best saved search checkpoint after a Colab interruption; training time comes from that search run. Historical Drive paths in the CSVs are provenance, not usable local paths. New checkpoint-only evaluation records no new training time. The original search and final test CSVs are preserved byte-for-byte; CV and entity summaries are transcribed from completed experiment records, with limited precision for the final fold and entity metrics. Missing predictions and original fold checkpoint files are not fabricated.

To regenerate plots without training:

```bash
python 03_bert/plot_results.py --out 03_bert/reported_results
```

## 5. Member C — LLM prompting

Use the hosted DeepSeek chat API, not local training. API access, an account/key and possible charges are required. The original requested model was `deepseek-chat`; the service reported `deepseek-flash` during the experiment. Future outputs can differ as the provider changes model versions. Copy the shared CSV into `04_llm/` before running the original scripts. From the project root:

```bash
python -c "import shutil; shutil.copyfile('01_data/conll2003_all.csv','04_llm/conll2003_all.csv')"
cd 04_llm
python prepare_data.py
python make_fewshot.py
```

Set `DEEPSEEK_API_KEY` in your environment (Bash: `export DEEPSEEK_API_KEY=...`; PowerShell: `$env:DEEPSEEK_API_KEY='...'`). Do not put it in source code. Then:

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

Few-shot examples are regenerated from the training split with seed 42; no test examples enter the prompt. The inference script supports interrupted run continuation by sentence ID and uses JSON parsing and span-to-BIO alignment. Use separate output files for different model/prompt settings. The reported 0/1/3/5-shot summaries, aggregate error JSONs (text examples removed) and figures are bundled; raw prediction JSONL files and the source corpus are excluded. To plot existing historical results without an API call, run `python plot_results.py` directly in `04_llm/`. To recompute full error analysis, regenerate predictions first. Reported shot experiments each cover all 3,453 test sentences; the original archived predictions were rescored during packaging and all four F1 values matched exactly.

## 6. Evaluation and interpretation

All three methods use entity-level micro precision, recall and F1 with matching entity boundaries and type. A/C implement BIO span extraction; B uses seqeval default entity extraction. CV scores are validation scores, not test scores. B's original LR search used official dev, not CV tuning, while A used CV to compare decoder/embedding configurations; CV-based B LR tuning is optional only. C compared shot counts on the official test set; its best-shot comparison is descriptive rather than a separately tuned estimate. Reported test F1: A 0.8608 (rounded from member report), B 0.9118679775, C five-shot 0.8813529150. These are recorded experiment outcomes, not newly trained results.

## 7. Submission archive contents

`ProjectGroup_40_Code.zip` contains the following paths (root of archive is the project root):

| Path | Contents |
|---|---|
| README.md | Setup, commands, provenance and file inventory |
| requirements.txt | Shared Python dependencies |
| .gitignore | Exclusions for credentials, caches, raw data and weights |
| 01_data/prepare_data.py | Shared dataset export |
| 01_data/explore_data.py | EDA and train-only PCA |
| 01_data/exploration/ | Actual EDA tables, PCA loadings/variance and figures |
| 02_bilstm_crf/bilstm_crf.py | Original recurrent/CharCNN/CRF implementation |
| 02_bilstm_crf/run.py | Command-line wrapper |
| 02_bilstm_crf/results/ | Original CV/ablation CSVs and calculated CV summary |
| 03_bert/finetune_bert_ner.py | Fine-tuning, LR search, CV, recovery and checkpoint evaluation |
| 03_bert/plot_results.py | Plot generation |
| 03_bert/reported_results/ | Historical LR/test CSVs, reconstructed CV/entity summaries and figures |
| 04_llm/*.py | Data preparation, prompts, few-shot selection, API inference, alignment, evaluation, plotting, ablation and stratification |
| 04_llm/results/ | Historical aggregate result tables, redacted error summaries and figures |
| 05_comparison/test_comparison.csv | Shared held-out test comparison |
| tests/smoke_test.py | Lightweight A/C component tests |
| VALIDATION.md | Checks performed and remaining limitations |

Not included: public corpus, GloVe embeddings, BERT model checkpoints, generated text/JSONL, API keys, temporary caches, videos or the final report. The report is a separate Notebook working document (`Group40_NER_Final_Report.ipynb`); submit its PDF export separately on Canvas. The presentation (max five minutes, title `Group 40: Named Entity Recognition`) and contribution statement are separate submissions. Code archive name: `ProjectGroup_40_Code.zip`. Due: December 1, 2026, 23:59, per course instructions.

## 8. Validation status

Run `python -m compileall -q .` and `python tests/smoke_test.py`. See VALIDATION.md. No claim is made that the integrated version was fully retrained. GPU BERT training and hosted API calls were not repeated after integration; dataset remote download was not exercised in the packaging environment. The archive is the revised submission version, not an exact snapshot of the earlier GitHub commits.

## GitHub and submission archive

The GitHub repository also retains earlier standalone scripts, per-method READMEs, and development history. The final report notebook and published report-rendered figures are stored here for review. The ZIP inventory above describes the separate Canvas archive; its lightweight tests and validation log are not part of this GitHub update. No training or API calls were repeated for this sync.
