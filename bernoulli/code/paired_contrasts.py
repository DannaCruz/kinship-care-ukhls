"""Aggregate partner-roster audit and paired survey linearisation.

Run after constructing the licensed cohort and unpenalised parent fit. This
script writes aggregates only. Paired changes use a separate design-based
estimator. Never subtract draws simulated independently for two specifications.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from scipy.optimize import minimize
from data_model import load_data,link_parents

def analyse(cohort,design,fit):
    a=load_data(cohort,design,fit,'parents')
    d=link_parents(a['d'])
    x=a['X']; w=a['w']; psu=a['idx']; frame=a['fullframe']
    s=frame.design_strata.to_numpy()
    _,stratum,nh=np.unique(s,return_inverse=True,return_counts=True)
    assert min(nh)>1
    def se(influence):
        # Influence is indexed by the full classified sample, including zeroes
        # outside each domain. The sampling frame also includes empty PSUs.
        v=np.bincount(psu,weights=influence,minlength=len(s))
        centred=v-(np.bincount(stratum,weights=v)/nh)[stratum]
        return np.sqrt((centred**2*(nh/(nh-1))[stratum]).sum())
    def summary(est,infl,bounded=False):
        sd=se(infl)
        if bounded:
            limits=expit(logit(est)+np.array([-1,1])*1.959964*sd/(est*(1-est)))
        else:
            limits=est+np.array([-1,1])*1.959964*sd
        return [float(est),float(limits[0]),float(limits[1])]
    def ratio(y,sub,weight=w):
        v=weight*sub
        m=v@y/v.sum()
        return summary(m,v*(y-m)/v.sum(),True)
    p=d.parent_presence.eq(1).to_numpy()
    q=d.other_parent_presence.eq(1).to_numpy()
    paired=d.other_pidp.notna().to_numpy()
    unlinked=d.no_linked_partner.eq(1).to_numpy()
    same=d.same_sex.eq(1).to_numpy()
    Y={'any':d.aidxhh.eq(1).to_numpy(),
       'parents':a['y'].astype(bool),
       'friends':d.aidxhh.eq(1).to_numpy() & d[['aidhu1','aidhu2']].eq(5).any(axis=1).to_numpy()}
    y=Y['parents']
    assert np.all((~unlinked)==d.ppid.gt(0).to_numpy())
    assert not np.any(paired & unlinked)
    assert d.loc[paired,['pidp','wave']].duplicated().sum()==0
    pairs=d.loc[paired & (d.pidp<d.ppid).to_numpy()]
    assert len(pairs)*2==paired.sum()
    def counts(sub):
        return dict(n=int(sub.sum()),people=int(d.loc[sub,'pidp'].nunique()),
                    **{k:int((target&sub).sum()) for k,target in Y.items()})
    out={'units':'Estimates are proportions. Triples give point, lower and upper 95% limits.',
         'full':counts(np.ones(len(d),bool)),'linked':counts(paired|unlinked),
         'pairs':int(len(pairs.drop_duplicates(['pidp','ppid']))),
         'pair_waves':len(pairs),'matched':counts(paired),
         'dual_reports':int(sum(Y['parents']&Y['friends'])),
         'neither_of_two':int(sum(Y['any']&~Y['friends']&~Y['parents'])),
         'changing_group':int((d.groupby('pidp').group.nunique()>1).sum()),
         'provision_by_group':{},'availability':{},'models':{}}
    for g,sub in [('different',~unlinked&~same),('same',same),('no_link',unlinked)]:
        out['provision_by_group'][g]=dict(counts(sub),**{k+'_rate':ratio(target,sub) for k,target in Y.items()})
    for label,sub in [('neither',~p&~q),('partner_only',~p&q),('own_only',p&~q),('both',p&q)]:
        sub=sub&paired
        out['availability'][label]=dict(n=int(sub.sum()),events=int(sum(sub&y)),
                                        rate=ratio(y,sub),event_share=ratio(sub,paired&y))
    missed=paired&y&~p
    all_missing=~unlinked&y&~p
    out['audit']={
        'own_absent_given_care':ratio(~p,paired&y),
        'both_absent_given_care':ratio(~p&~q,paired&y),
        'partner_present_given_mismatch':ratio(q,missed),
        'partner_present_no_own':ratio(q,paired&~p),
        'partner_present_no_own_no_parental_care':ratio(q,paired&~p&~y),
        'mismatch_unweighted':int(missed.sum()),'covered_unweighted':int(sum(missed&q)),
        'mismatch_all_linked':int(sum(all_missing)),
        'bounds_unobserved_partner':[float(w[missed&q].sum()/w[all_missing].sum()),
             float((w[missed&q].sum()+w[all_missing&~paired].sum())/w[all_missing].sum())],
        'unweighted_coverage':float(q[missed].mean()),
        'first_report_per_person':ratio(q,missed & ~d.pidp.where(missed).duplicated().to_numpy()),
        'at_most_two':ratio(q,missed&d.naidxhh.le(2).to_numpy()),
        'coverage_by_wave':[ratio(q,missed&d.wave.eq(t).to_numpy()) for t in [5,7,9,11,13]]}
    # Distinguish a change in the conditioning set from a change in sample.
    # Missing partner records are never treated as negative partner responses.
    extra=link_parents(a['d'],False,pd.read_pickle(cohort))
    extra_pair=extra.other_pidp.notna().to_numpy()
    qplus=extra.other_parent_presence.eq(1).to_numpy()
    out['audit']['availability_only']=ratio(qplus,extra_pair&y&~p)
    # Each model uses a logit, refitted with survey weights for paired inference.
    # A standardised gap integrates over all interviews in the chosen domain.
    def estimate(X,mask,target,flex=False,reduced=False):
        X=X[mask].copy();v=w[mask];v=v/v.mean();response=target[mask].astype(float)
        if flex:
            X=np.column_stack([X,X[:,4:8]*X[:,12,None],X[:,2]*X[:,12]])
        centre=np.r_[0,np.average(X[:,1:],weights=v,axis=0)]
        scale=np.r_[1,np.sqrt(np.average((X[:,1:]-centre[1:])**2,weights=v,axis=0))]
        Z=(X-centre)/scale
        def obj(b):
            eta=Z@b
            return np.sum(v*(np.logaddexp(0,eta)-eta*response)),Z.T@(v*(expit(eta)-response))
        def hess(b):
            prob=expit(Z@b)
            return Z.T@((v*prob*(1-prob))[:,None]*Z)
        initial=np.r_[logit(np.average(response,weights=v)),np.zeros(Z.shape[1]-1)]
        fit=minimize(obj,initial,jac=True,hess=hess,method='trust-exact',options={'gtol':1e-7,'maxiter':200})
        b=fit.x
        for _ in range(3):
            if np.abs(obj(b)[1]).max()<1e-7: break
            b-=np.linalg.solve(hess(b),obj(b)[1])
        assert np.abs(obj(b)[1]).max()<1e-5
        diff=np.zeros(len(Z));grad=np.zeros(len(b));rates=[]
        for g in [0,1]:
            new=X.copy()
            if reduced: new[:,1]=g
            else: new[:,1]=0;new[:,2]=g
            if flex: new[:,-1]=g*new[:,12]
            zz=(new-centre)/scale;pred=expit(zz@b)
            rates.append(float(np.average(pred,weights=v)))
            diff+=(2*g-1)*pred
            grad+=(2*g-1)*(zz.T@(v*pred*(1-pred)))/v.sum()
        m=np.average(diff,weights=v)
        infl=np.zeros(len(w))
        infl[mask]=v*((diff-m)/v.sum()+(response-expit(Z@b))*(Z@np.linalg.solve(hess(b),grad)))
        assert abs(infl.sum())<1e-6
        return m,infl,rates
    assert a['names'][1:3]==['same_sex','no_linked_partner'] and a['names'][12]=='parent_presence'
    link=paired|unlinked
    age=d.age_dv.between(40,69).to_numpy()
    # A negative sensitivity code is never interpreted as absence.
    for key,mask,other in [('full',np.ones(len(y),bool),None),('linked',link,q),
                          ('age40_69',link&age,q),('flexible',link,q),
                          ('partner_roster_only',extra_pair|unlinked,qplus),
                          ('two_recipients',link&(~Y['any']|d.naidxhh.le(2).to_numpy()),q),
                          ('first_only',link,q),('no_initial_interval',link&d.wave.gt(5).to_numpy(),q),
                          ('different_vs_no_link',link&~same,q)]:
        entry={'records':int(mask.sum())}; store_influence={}
        for k,target in Y.items():
            if key=='first_only' and k!='any':
                target=Y['any'] & d.aidhu1.eq(1 if k=='parents' else 5).to_numpy()
            vals={}
            for rule in (['own'] if other is None else ['own','either']):
                X=x.copy()
                if rule=='either': X[:,12]=p|other
                if key=='different_vs_no_link':
                    # Remove the now empty same-sex column after retaining its position
                    # in the original design for all other fits. Use a reduced routine.
                    X=X[:,[0,2]+list(range(3,X.shape[1]))]
                m,infl,rates=estimate(X,mask,target,key=='flexible',key=='different_vs_no_link')
                vals[rule]=dict(rd=summary(m,infl),rates=rates)
                store_influence[(k,rule)]=(m,infl)
                if rule=='either':
                    m0,i0=store_influence[(k,'own')]
                    vals['change']=summary(m-m0,infl-i0)
            entry[k]=vals
        if other is not None:
            ma,ia=store_influence['parents','either'];mb,ib=store_influence['parents','own']
            mc,ic=store_influence['friends','either'];md,id_=store_influence['friends','own']
            entry['parent_change_minus_friend_change']=summary(ma-mb-mc+md,ia-ib-ic+id_)
        out['models'][key]=entry
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ['cohort','design','fit','output']:ap.add_argument('--'+k,required=True,type=Path)
    args=ap.parse_args()
    result=analyse(args.cohort,args.design,args.fit)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
