"""Reproduce exactly the earlier analytic domain and predictor matrix.
No respondent-level data are written to deliverable directories.
"""
from pathlib import Path
from types import SimpleNamespace
import numpy as np, pandas as pd
from scipy.special import expit, logit

def load_data(cohort, design, fit, recipient):
    a=SimpleNamespace(cohort=cohort,design=design,fit=fit,recipient=recipient)
    d=pd.read_pickle(a.cohort).sort_values(['pidp','wave']).copy();c=d[['siblings','children','grandchildren']].to_numpy(float);S=c.sum(1);prop=np.divide(c,S[:,None],out=np.zeros_like(c),where=S[:,None]>0);d['log_size']=np.log1p(S);d['zero_kin']=(S==0).astype(float);d['desc_fraction']=prop[:,1:].sum(1);d['entropy']=-(np.where(prop>0,prop*np.log(np.maximum(prop,1e-300)),0)).sum(1)
    for k in range(3):d['p'+str(k)]=prop[:,k]
    prev=d.groupby('pidp')[['p0','p1','p2','zero_kin']].shift();d['previous_zero']=prev.zero_kin;defined=(d.zero_kin==0)&(prev.zero_kin==0);d['both_positive']=defined.astype(float);d['transformation']=np.where(defined,.5*np.abs(d[['p0','p1','p2']].to_numpy()-prev[['p0','p1','p2']].to_numpy()).sum(1),0)
    d['same_sex']=(d.group=='same_sex').astype(float);d['no_linked_partner']=(d.group=='no_linked_partner').astype(float);d['female_recorded']=(d.sex_dv==2).astype(float)
    knots=np.array([20,35,50,65,85],dtype=float);aa=d.age_dv.to_numpy(float)
    def truncated(k):return (np.maximum(aa-k,0)**3-np.maximum(aa-knots[-1],0)**3)/(knots[-1]-k)
    age=np.column_stack([(aa-50)/10]+[(truncated(k)-truncated(knots[-2]))/1000 for k in knots[:-2]])
    for j in range(age.shape[1]):d[f'age_basis_{j}']=age[:,j]
    for w in [7,9,11,13]:d[f'wave_{w}']=(d.wave==w).astype(float)
    common=['same_sex','no_linked_partner','female_recorded']+[f'age_basis_{j}' for j in range(age.shape[1])]+[f'wave_{w}' for w in [7,9,11,13]]
    kin=['parent_presence','log_size','zero_kin','desc_fraction','entropy'];change=['previous_zero','both_positive','transformation']
    fullframe=pd.read_pickle(a.design)[['design_strata','design_psu']].drop_duplicates().sort_values(['design_strata','design_psu']).reset_index(drop=True);lookup={x:i for i,x in enumerate(fullframe.itertuples(index=False,name=None))};stratum_indices=[x.index.to_numpy() for _,x in fullframe.groupby('design_strata')];assert min(map(len,stratum_indices))>1
    assert d.groupby('pidp').design_psu.nunique().max()==1
    
    fit=np.load(a.fit);names=fit['names'].tolist();b=fit['beta_mle'];V=fit['design_cov'];target=1 if a.recipient=='parents' else 5
    complete=d.naidxhh.ge(1)&d.aidhu1.isin(range(1,7))&((d.naidxhh==1)|d.aidhu2.isin(range(1,7)))
    eligible=(d.aidxhh==2)|((d.aidxhh==1)&complete)
    d=d[(d.wave>=5)&eligible].copy();y=((d.aidxhh==1)&d[['aidhu1','aidhu2']].eq(target).any(axis=1)).to_numpy(float)
    X=np.column_stack([np.ones(len(d)),d[names[1:]].to_numpy(float)]);w=d.weight.to_numpy(float);w=w/w.mean();N,P=X.shape
    idx=np.array([lookup[x] for x in zip(d.design_strata,d.design_psu)])
    score=X.T@(w*(y-expit(X@b)))
    assert np.max(np.abs(score))<1e-3
    return dict(d=d,X=X,y=y,w=w,names=names,b=b,V=V,fit=fit,idx=idx,fullframe=fullframe,stratum_indices=stratum_indices)

def design_matrices(data, beta):
    X,y,w=data['X'],data['y'],data['w']
    q=expit(X@beta)
    H=X.T@((w*q*(1-q))[:,None]*X)
    scores=np.zeros((len(data['fullframe']),X.shape[1]))
    np.add.at(scores,data['idx'],X*(w*(y-q))[:,None])
    J=np.zeros_like(H)
    for ix in data['stratum_indices']:
        ss=scores[ix]-scores[ix].mean(0)
        J+=len(ix)/(len(ix)-1)*ss.T@ss
    Hi=np.linalg.inv(H);V=Hi@J@Hi
    return H,(V+V.T)/2
