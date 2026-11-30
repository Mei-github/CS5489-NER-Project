from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def main():
    root=Path(__file__).resolve().parent
    data=root/'reported_results'
    out=root/'figures'
    out.mkdir(exist_ok=True)
    lr=pd.read_csv(data/'lr_search_results.csv')
    fig,ax=plt.subplots()
    ax.plot(range(len(lr)),100*lr.dev_f1,marker='o')
    ax.set_xticks(range(len(lr)),[f'{x:.0e}' for x in lr.learning_rate])
    ax.set(xlabel='Learning rate',ylabel='Validation entity F1 (%)')
    fig.tight_layout(); fig.savefig(out/'learning_rate.png',dpi=200); plt.close(fig)
    cv=pd.read_csv(data/'cv_results.csv')
    fig,ax=plt.subplots()
    ax.bar(cv.fold,100*cv.dev_f1)
    ax.set(xlabel='Fold',ylabel='Validation entity F1 (%)',ylim=(0,100))
    fig.tight_layout(); fig.savefig(out/'cross_validation.png',dpi=200); plt.close(fig)
    entity=pd.read_csv(data/'per_entity_results.csv').iloc[:4]
    fig,ax=plt.subplots()
    ax.bar(entity.entity,100*entity.f1)
    ax.set(ylabel='Test entity F1 (%)',ylim=(0,100))
    fig.tight_layout(); fig.savefig(out/'entity_f1.png',dpi=200); plt.close(fig)

if __name__=='__main__':
    main()
