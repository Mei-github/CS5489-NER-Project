import argparse,json,re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

def main():
    p=argparse.ArgumentParser(); p.add_argument('--csv',required=True); p.add_argument('--out',default='01_data/exploration'); a=p.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(a.csv); df['tokens']=df.tokens.map(json.loads); df['tags']=df.ner_tags.map(json.loads)
    counts=[]; entities=[]
    for split,g in df.groupby('split'):
        lens=g.tokens.map(len); tags=[t for seq in g.tags for t in seq]; c={k:tags.count('B-'+k) for k in ['PER','LOC','ORG','MISC']}; entities.append({'split':split,**c}); counts.append(dict(split=split,sentences=len(g),tokens=len(tags),entities=sum(c.values()),mean_length=lens.mean(),o_share=tags.count('O')/len(tags)))
    pd.DataFrame(counts).to_csv(out/'split_summary.csv',index=False); e=pd.DataFrame(entities).set_index('split'); e.to_csv(out/'entities.csv'); e.plot.bar(); plt.ylabel('Entity count'); plt.tight_layout(); plt.savefig(out/'entities.png',dpi=180); plt.close()
    for split,g in df.groupby('split'): plt.hist(g.tokens.map(len).clip(upper=80),bins=40,alpha=.45,label=split)
    plt.legend(); plt.xlabel('Sentence length (clipped at 80 for display)'); plt.tight_layout(); plt.savefig(out/'length.png',dpi=180); plt.close()
    def features(t):
        n=len(t); words=[x for x in t if len(x)>1]
        return [np.log1p(n),np.mean(list(map(len,t))),sum(bool(re.search(r'\d',x)) for x in t)/n,sum(x.isupper() for x in words)/max(1,len(words)),sum(all(not c.isalnum() for c in x) for x in t)/n,len(set(x.lower() for x in t))/n]
    x=np.array([features(t) for t in df[df.split=='train'].tokens]); pca=PCA(n_components=2); y=pca.fit_transform(StandardScaler().fit_transform(x)); pd.DataFrame(pca.components_.T,index=['log_length','mean_token_length','digit_ratio','uppercase_ratio','punctuation_ratio','type_token_ratio'],columns=['PC1','PC2']).to_csv(out/'pca_loadings.csv'); pd.DataFrame({'component':['PC1','PC2'],'explained_variance_ratio':pca.explained_variance_ratio_}).to_csv(out/'pca_variance.csv',index=False)
    i=np.random.default_rng(42).choice(len(x),min(2500,len(x)),replace=False); structured=(x[:,2]>=.30)|(x[:,3]>=.60); plt.scatter(y[i,0],y[i,1],c=structured[i],s=8,alpha=.5); plt.xlabel('PC1'); plt.ylabel('PC2'); plt.tight_layout(); plt.savefig(out/'pca.png',dpi=180); plt.close()
if __name__=='__main__': main()
