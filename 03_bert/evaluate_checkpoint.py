"""Evaluate a previously selected checkpoint on the untouched test split."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModelForTokenClassification, DataCollatorForTokenClassification, Trainer, TrainingArguments
from seqeval.metrics import precision_score, recall_score, f1_score, classification_report
from finetune_bert_ner import load_data, LABELS, L2I

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--csv',required=True)
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--search-results')
    p.add_argument('--batch',type=int,default=16)
    args=p.parse_args()
    test=load_data(args.csv).query("split == 'test'").reset_index(drop=True)
    tok=AutoTokenizer.from_pretrained(args.checkpoint,use_fast=True)
    model=AutoModelForTokenClassification.from_pretrained(args.checkpoint)
    assert model.config.id2label==dict(enumerate(LABELS))
    class Encoded(Dataset):
        def __init__(self):
            self.items=[]
            for row in test.itertuples():
                enc=tok(row.tokens,is_split_into_words=True,truncation=False)
                assert len(enc['input_ids'])<=512
                prev=None; labels=[]
                for w in enc.word_ids():
                    labels.append(L2I[row.ner_tags[w]] if w is not None and w!=prev else -100)
                    prev=w
                assert sum(x!=-100 for x in labels)==len(row.tokens)
                enc['labels']=labels
                self.items.append(dict(enc))
        def __len__(self): return len(self.items)
        def __getitem__(self,i): return self.items[i]
    def decode(p):
        logits,labels=p
        pred=np.argmax(logits,axis=-1)
        return ([[LABELS[j] for j,k in zip(a,b) if k!=-100] for a,b in zip(pred,labels)],
                [[LABELS[k] for k in b if k!=-100] for b in labels])
    def metrics(p):
        pred,gold=decode(p)
        return {'precision':precision_score(gold,pred,zero_division=0),
                'recall':recall_score(gold,pred,zero_division=0),
                'f1':f1_score(gold,pred,zero_division=0)}
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    trainer=Trainer(model=model,args=TrainingArguments(output_dir=str(out/'tmp'),
        per_device_eval_batch_size=args.batch,report_to=[],fp16=torch.cuda.is_available(),
        dataloader_num_workers=0),processing_class=tok,
        data_collator=DataCollatorForTokenClassification(tok),compute_metrics=metrics)
    result=trainer.predict(Encoded())
    pred,gold=decode((result.predictions,result.label_ids))
    row={}
    if args.search_results:
        search=pd.read_csv(args.search_results)
        row=search.sort_values('dev_f1',ascending=False).iloc[0].to_dict()
        # The supplied checkpoint must be the selected search model.
        recorded=Path(str(row['best_checkpoint']))
        if recorded.name!=Path(args.checkpoint).name or recorded.parent.parent.name!=Path(args.checkpoint).parent.parent.name:
            raise ValueError('Checkpoint path does not match selected search run')
    row.update({k:result.metrics['test_'+k] for k in ['precision','recall','f1']})
    row.update(test_seconds=result.metrics['test_runtime'],test_sentences=len(test),
               parameters=sum(p.numel() for p in model.parameters()),reused_checkpoint=args.checkpoint)
    pd.DataFrame([row]).to_csv(out/'final_test_results.csv',index=False)
    pd.DataFrame(classification_report(gold,pred,output_dict=True,zero_division=0)).T.to_csv(out/'per_entity_results.csv')
    pd.DataFrame({'sentence_id':test.sentence_id,'tokens':test.tokens.map(json.dumps),
                  'gold':[json.dumps(x) for x in gold],'prediction':[json.dumps(x) for x in pred]}).to_csv(out/'predictions.csv',index=False)
    print(row)

if __name__=='__main__':
    main()
