"""Reproduce exactly the earlier analytic domain and predictor matrix.
No respondent-level data are written to deliverable directories.
"""
from pathlib import Path
from types import SimpleNamespace
import numpy as np, pandas as pd
from scipy.special import expit, logit

def link_parents(d,require_care=True,cohort=None):
    # A partner must have a record in the same wave and point back to the respondent.
    # Main restriction is symmetric. In the availability-only check the partner
    # need not have a classified care record, but must belong to the balanced cohort.
    partner=d if require_care else cohort
    fields=['pidp','ppid','wave','hidp','parent_presence','design_psu','design_strata']
    rhs=partner[fields].rename(columns={k:'other_'+k for k in fields if k!='wave'})
    out=d.merge(rhs,left_on=['ppid','wave'],right_on=['other_pidp','wave'],how='left',
                sort=False,validate='many_to_one')
    assert np.array_equal(out.pidp,d.pidp)
    paired=out.other_pidp.notna()
    assert (out.loc[paired,'other_ppid']==out.loc[paired,'pidp']).all()
    for key in ['hidp','design_strata','design_psu']:
        assert (out.loc[paired,key]==out.loc[paired,'other_'+key]).all(),key
    assert (out.loc[~paired & out.group.eq('no_linked_partner'),'ppid']==-8).all()
    return out

def load_data(cohort, design, fit, recipient, domain='full'):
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
    if domain in ('own','either'):
        paired=link_parents(d)
        keep=(paired.other_pidp.notna() | paired.group.eq('no_linked_partner')).to_numpy()
        d=paired.loc[keep].copy()
        X=X[keep].copy();y=y[keep];idx=idx[keep];w=w[keep];w=w/w.mean();N=len(y)
        if domain=='either':
            X[:,names.index('parent_presence')]=np.maximum(d.parent_presence,d.other_parent_presence.fillna(0))
    if recipient=='any' or domain!='full':
        # Use the parent fit only as a column template. Re-estimate the unpenalised
        # logit start and covariance on the selected records.
        if recipient=='any': y=d.aidxhh.eq(1).to_numpy(float)
        b=np.zeros(P); b[0]=logit(np.average(y,weights=w))
        for step in range(40):
            q=expit(X@b)
            score=X.T@(w*(y-q))
            if np.max(np.abs(score)) < 1e-6: break
            b+=np.linalg.solve(X.T@((w*q*(1-q))[:,None]*X),score)
        _,V=design_matrices(dict(X=X,y=y,w=w,idx=idx,fullframe=fullframe,
                                 stratum_indices=stratum_indices),b)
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
