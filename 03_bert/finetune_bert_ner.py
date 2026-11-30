"""CoNLL2003 word-level NER with pretrained Transformers.
Reconstructed from Member B's original experiment script in the project discussion.
"""
import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold

LABELS = ['O','B-PER','I-PER','B-ORG','I-ORG','B-LOC','I-LOC','B-MISC','I-MISC']
L2I = {v:i for i,v in enumerate(LABELS)}

def load_data(path):
    df = pd.read_csv(path)
    for col in ['tokens','ner_tags']:
        df[col] = df[col].map(json.loads)
    assert df.sentence_id.is_unique
    assert set(df.split) == {'train','validation','test'}
    assert all(len(x)==len(y)>0 and set(y)<=set(LABELS) for x,y in zip(df.tokens,df.ner_tags))
    return df

def folds(df, seed):
    pool = df[df.split.isin(['train','validation'])].reset_index(drop=True)
    if 'document_id' in pool and pool.document_id.notna().all():
        return pool, GroupKFold(5).split(pool,groups=pool.document_id), 'GroupKFold'
    return pool, KFold(5,shuffle=True,random_state=seed).split(pool), 'KFold'

def run(train,dev,test,lr,name,out,args,seed,fold=None):
    import torch
    from torch.utils.data import Dataset
    from transformers import AutoTokenizer, AutoModelForTokenClassification, DataCollatorForTokenClassification, Trainer, TrainingArguments, EarlyStoppingCallback, set_seed
    from seqeval.metrics import precision_score, recall_score, f1_score, classification_report
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(name,use_fast=True)
    class Encoded(Dataset):
        def __init__(self,df):
            self.items=[]
            for row in df.itertuples():
                enc=tok(row.tokens,is_split_into_words=True,truncation=False)
                if len(enc['input_ids'])>512:
                    raise ValueError(f'Sentence {row.sentence_id} exceeds 512 subwords')
                prev=None
                labels=[]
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
    model=AutoModelForTokenClassification.from_pretrained(name,num_labels=9,id2label=dict(enumerate(LABELS)),label2id=L2I)
    params=sum(p.numel() for p in model.parameters())
    out.mkdir(parents=True,exist_ok=True)
    config=TrainingArguments(output_dir=str(out/'checkpoints'),learning_rate=lr,
        per_device_train_batch_size=args.batch,per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.accum,num_train_epochs=args.epochs,
        weight_decay=.01,warmup_ratio=.1,lr_scheduler_type='linear',optim='adamw_torch',
        eval_strategy='epoch',save_strategy='epoch',load_best_model_at_end=True,
        metric_for_best_model='f1',greater_is_better=True,save_total_limit=1,
        logging_strategy='epoch',report_to=[],seed=seed,data_seed=seed,
        fp16=torch.cuda.is_available(),dataloader_num_workers=0)
    trainer=Trainer(model=model,args=config,train_dataset=Encoded(train),eval_dataset=Encoded(dev),
        data_collator=DataCollatorForTokenClassification(tok),processing_class=tok,
        compute_metrics=metrics,callbacks=[EarlyStoppingCallback(early_stopping_patience=2)])
    start=time.perf_counter()
    trainer.train()
    elapsed=time.perf_counter()-start
    val=trainer.evaluate()
    row={'model':name,'learning_rate':lr,'seed':seed,'fold':fold,'dev_f1':val['eval_f1'],
         'dev_precision':val['eval_precision'],'dev_recall':val['eval_recall'],
         'parameters':params,'train_seconds':elapsed,
         'device':torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU',
         'train_sentences':len(train),'validation_sentences':len(dev),
         'best_checkpoint':trainer.state.best_model_checkpoint,'epochs_completed':trainer.state.epoch}
    pd.DataFrame(trainer.state.log_history).to_csv(out/'history.csv',index=False)
    if test is not None:
        result=trainer.predict(Encoded(test))
        pred,gold=decode((result.predictions,result.label_ids))
        row.update({k:result.metrics['test_'+k] for k in ['precision','recall','f1']})
        row['test_seconds']=result.metrics['test_runtime']
        row['test_sentences']=len(test)
        pd.DataFrame(classification_report(gold,pred,output_dict=True,zero_division=0)).T.to_csv(out/'per_entity_results.csv')
        pd.DataFrame({'sentence_id':test.sentence_id.tolist(),'tokens':test.tokens.map(json.dumps).tolist(),
            'gold':[json.dumps(x) for x in gold],'prediction':[json.dumps(x) for x in pred]}).to_csv(out/'predictions.csv',index=False)
        trainer.save_model(str(out/'model'))
        tok.save_pretrained(str(out/'model'))
    (out/'metrics.json').write_text(json.dumps(row,indent=2))
    del trainer,model
    gc.collect()
    torch.cuda.empty_cache()
    return row

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--csv',default='conll2003_all.csv')
    p.add_argument('--out',default='results')
    p.add_argument('--mode',choices=['search','cv','final','all','extra','check'],default='all')
    p.add_argument('--model',default='bert-base-cased')
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--accum',type=int,default=2)
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--lr',type=float,default=None)
    p.add_argument('--cv-tune',action='store_true')
    args=p.parse_args()
    df=load_data(args.csv)
    train=df[df.split=='train']; dev=df[df.split=='validation']; test=df[df.split=='test']
    out=Path(args.out); out.mkdir(exist_ok=True,parents=True)
    rates=[1e-5,2e-5,3e-5,5e-5]
    pool,splits,strategy=folds(df,args.seed)
    print(df.split.value_counts().to_string(),'CV:',strategy)
    if args.mode=='check':
        for i,(a,b) in enumerate(splits,1):
            print(i,len(a),len(b)); assert not set(a)&set(b)
        return
    def save(rows,file): pd.DataFrame(rows).to_csv(out/file,index=False)
    def cached(a,b,c,lr,name,d,seed,fold=None):
        if fold is None:
            return run(a,b,c,lr,name,d,args,seed,fold)
        # Cache only completed folds with identical input and training settings.
        import hashlib
        fingerprint=hashlib.sha256(Path(args.csv).read_bytes()).hexdigest()
        config={'batch':args.batch,'accum':args.accum,'epochs':args.epochs,
                'dataset_sha256':fingerprint,'split_seed':args.seed,'cv_strategy':strategy}
        target=d/'metrics.json'
        if target.exists():
            try:
                row=json.loads(target.read_text())
                if (row.get('fold')==fold and row.get('seed')==seed
                    and row.get('model')==name and row.get('learning_rate')==lr
                    and row.get('train_sentences')==len(a)
                    and row.get('validation_sentences')==len(b)
                    and row.get('cv_config')==config):
                    print(f'Fold {fold} already completed. Skipping.',flush=True)
                    return row
            except (OSError,ValueError):
                pass
        print(f'===== Starting Fold {fold}/5 =====',flush=True)
        row=run(a,b,c,lr,name,d,args,seed,fold)
        row['cv_config']=config
        temporary=d/'metrics.tmp'
        temporary.write_text(json.dumps(row,indent=2))
        temporary.replace(target)
        print(f'===== Fold {fold}/5 completed =====',flush=True)
        return row
    if args.mode in ['search','all']:
        rows=[]
        for lr in rates:
            rows.append(cached(train,dev,None,lr,args.model,out/f'lr_{lr:g}',args.seed))
            save(rows,'lr_search_results.csv')
    lr=args.lr
    if lr is None and (out/'lr_search_results.csv').exists():
        lr=float(pd.read_csv(out/'lr_search_results.csv').sort_values('dev_f1',ascending=False).iloc[0].learning_rate)
    lr=lr or 2e-5
    if args.mode in ['cv','all']:
        rows=[]
        for i,(a,b) in enumerate(splits,1):
            for rate in (rates if args.cv_tune else [lr]):
                row=cached(pool.iloc[a],pool.iloc[b],None,rate,args.model,out/f'cv_{i}_lr_{rate:g}',args.seed+i,i)
                row['cv_strategy']=strategy
                rows.append(row)
                save(rows,'cv_results.csv')
        summary=pd.DataFrame(rows).groupby('learning_rate').dev_f1.agg(['mean','std','count']).reset_index()
        summary.to_csv(out/'cv_summary.csv',index=False)
        if args.cv_tune: lr=float(summary.sort_values('mean',ascending=False).iloc[0].learning_rate)
    if args.mode=='final' and args.lr is None and (out/'cv_summary.csv').exists():
        summary=pd.read_csv(out/'cv_summary.csv')
        lr=float(summary.sort_values('mean',ascending=False).iloc[0].learning_rate)
    if args.mode in ['final','all','extra']:
        name='distilbert-base-cased' if args.mode=='extra' else args.model
        row=cached(train,dev,test,lr,name,out/('extra' if args.mode=='extra' else 'final'),args.seed)
        save([row],'extra_test_results.csv' if args.mode=='extra' else 'final_test_results.csv')

if __name__=='__main__':
    main()
