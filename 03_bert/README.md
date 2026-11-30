# Method B — BERT token classification

Member B fine-tuned google-bert/bert-base-cased on CoNLL-2003 using first-subword supervision, nine BIO labels, AdamW, weight decay 0.01, linear scheduling with 10% warmup, validation F1 model selection and early stopping (patience 2). Effective batch size 32; three epochs; split seed 42.

## Reproduction

Run commands from the repository root. Install dependencies:

```bash
python -m pip install -r 03_bert/requirements.txt
```

Obtain the shared CSV from [lhoestq/conll2003](https://huggingface.co/datasets/lhoestq/conll2003) using the group's preprocessing. Place it at 01_data/conll2003_all.csv. Required columns: sentence_id (unique), split (train/validation/test), tokens and ner_tags (JSON lists, tags as BIO strings). Expected split sizes: 14,041 / 3,250 / 3,453. The dataset is not bundled.

```bash
python 03_bert/finetune_bert_ner.py --csv 01_data/conll2003_all.csv --mode search --model google-bert/bert-base-cased --batch 16 --accum 2 --epochs 3 --out 03_bert/runs
python 03_bert/finetune_bert_ner.py --csv 01_data/conll2003_all.csv --mode cv --model google-bert/bert-base-cased --lr 5e-5 --batch 16 --accum 2 --epochs 3 --out 03_bert/runs
python 03_bert/evaluate_checkpoint.py --csv 01_data/conll2003_all.csv --checkpoint 03_bert/runs/lr_5e-05/checkpoints/checkpoint-1317 --search-results 03_bert/runs/lr_search_results.csv --out 03_bert/runs/final
```

Use the actual best_checkpoint path recorded in the search results if different. Alternatively --mode final retrains the selected configuration on the original training split and evaluates on test. CUDA is recommended. The refactored CV cache skips completed folds only if dataset hash and configuration match; interrupted folds retrain. The new cache is not backward-compatible with the earlier notebook cache.

## Reported results

The reported_results directory contains summaries transcribed from the actual experiment outputs shared in the project discussion, not byte-identical original exports. CV values are rounded to six decimals as displayed in the original table; the mean and sample SD are recalculated from those values. Independent test F1 is 0.9118679775. Best validation F1 is 0.9488426702. The CV used sentence-level shuffled KFold on train+validation because document IDs were absent; it assessed the selected learning rate and was not nested hyperparameter tuning. The test split was held out. No raw predictions or model weights are included. The standalone evaluation script and cache are post-experiment consolidations; they have not been rerun on GPU.
