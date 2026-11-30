# Method A — BiLSTM-CRF

Original model, report notebook and experimental CSVs supplied by Member A. The CLI wrapper calls the existing experiment methods individually, avoiding the argument mismatch in the original run_all method. Model source is retained. CV summary is computed from the supplied 20 rows. Final test metrics in the report are rounded to four decimals.

From repository root, install dependencies and prepare the shared CSV as described in the root README. Download https://nlp.stanford.edu/data/glove.6B.zip and extract glove.6B.100d.txt into 01_data/.

```bash
python -m pip install -r 02_bilstm_crf/requirements.txt
python 02_bilstm_crf/run.py --csv 01_data/conll2003_all.csv --glove 01_data/glove.6B.100d.txt --mode all
```

Modes cv, ablation and final can be run individually. The final configuration uses GloVe, CharCNN, BiLSTM-CRF, Adam, learning rate 0.0005 and hidden dimension 200. CV compares random/GloVe embeddings and Softmax/CRF without CharCNN. Results from a new run are saved in a timestamped ner_experiment_outputs directory. No weights or corpus are included. Full training has not been rerun after integration.
