"""Checks on the paired comparisons, using licensed files only at runtime."""
from pathlib import Path
import argparse,json
import numpy as np
from scipy.special import expit
from data_model import load_data

def run(cohort,design,fit,replicates):
    data=load_data(cohort,design,fit,'parents','own')
    d=data['d']; X=data['X']; w=data['w']
    assert np.array_equal(d.parent_presence,X[:,12])
    P=X[:,12].copy(); both=np.maximum(P,d.other_parent_presence.fillna(0).to_numpy())
    N=X[:,2]==1
    assert np.all(P[N]==both[N])
    # Keep an identical target distribution across rules in a midlife population.
    # Cells are indexed by sex, five-year age band and the relevant parental report.
    mid=(X[:,1]==0)&d.age_dv.between(40,69).to_numpy()
    cell=(d.age_dv.to_numpy()//5-8)*4+(d.sex_dv.to_numpy()-1)*2
    y=np.column_stack([data['y'],d[['aidhu1','aidhu2']].eq(5).any(axis=1).to_numpy()]).astype(float)
    def estimates(weights):
        ref=mid&N
        target=np.bincount((cell+P)[ref].astype(int),weights=weights[ref],minlength=24)
        target=target/target.sum()
        refmean=weights[ref]@y[ref]/weights[ref].sum()
        groups=[]
        for variable in [P,both]:
            group=mid&~N
            idx=(cell+variable)[group].astype(int)
            denom=np.bincount(idx,weights=weights[group],minlength=24)
            if denom.min()==0: return None
            means=np.stack([np.bincount(idx,weights=weights[group]*z[group],minlength=24)/denom for z in y.T],axis=1)
            groups.append(refmean-target@means)
        return np.stack([*groups,groups[1]-groups[0]])
    # Sum cell sizes before releasing only the smallest count, not cell-level data.
    minimum=min(int(np.bincount((cell+v)[m].astype(int),minlength=24).min())
                for v in [P,both] for m in [mid&N,mid&~N])
    assert minimum>0
    obs=estimates(w)
    # Paired re-fitting of both survey logits for the parental outcome.
    # Both keep the same units and use each replicate's own reference distribution.
    def setup(rule):
        Z=X.copy();Z[:,12]=rule
        centre=np.r_[0,np.average(Z[:,1:],weights=w,axis=0)]
        scale=np.r_[1,np.sqrt(np.average((Z[:,1:]-centre[1:])**2,weights=w,axis=0))]
        z=(Z-centre)/scale
        b=np.zeros(z.shape[1]);b[0]=-2.5
        def estimate(v):
            par=b.copy()
            for it in range(40):
                prob=expit(z@par);score=z.T@(v*(y[:,0]-prob))
                if np.abs(score).max()<1e-5:break
                step=np.linalg.solve(z.T@((v*prob*(1-prob))[:,None]*z),score)
                shift=z@step
                par+=step/max(1.,np.max(np.abs(shift))/4)
            else:raise RuntimeError('Unconverged replicate')
            baseline=z@par-X[:,1]*(par[1]/scale[1])-X[:,2]*(par[2]/scale[2])
            return par,float(np.average(expit(baseline+par[2]/scale[2])-expit(baseline),weights=v))
        b,point=estimate(w)
        return point,estimate
    value1,f1=setup(P);value2,f2=setup(both)
    rng=np.random.default_rng(68593)
    mult=np.zeros((replicates,len(data['fullframe'])))
    for ix in data['stratum_indices']:
        h=len(ix)
        mult[:,ix]=rng.multinomial(h-1,np.ones(h)/h,size=replicates)*h/(h-1)
    logits=[];direct=[]
    for i,vec in enumerate(mult):
        v=w*vec[data['idx']]
        v=v/v.mean()
        result=estimates(v)
        if result is not None:direct.append(result)
        v1=f1(v)[1];v2=f2(v)[1];logits.append([v1,v2,v2-v1])
        if (i+1)%100==0: print(i+1,'pairs of refits completed',flush=True)
    return {'replicates':replicates,'seed':68593,'logit_points':[value1,value2,value2-value1],
            'logit_intervals':np.quantile(logits,[.025,.975],axis=0).T.tolist(),
            'direct_midlife_records':int(mid.sum()),'minimum_cell_n':minimum,
            'direct_nonempty_replicates':len(direct),'direct_points':obs.tolist(),
            'direct_intervals':np.quantile(direct,[.025,.975],axis=0).transpose(1,2,0).tolist(),
            'order':'Own, either, paired change. Direct results use columns parents, friends. Proportions.'}

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for label in ['cohort','design','fit','output']:parser.add_argument('--'+label,required=True,type=Path)
    parser.add_argument('--replicates',type=int,default=1000)
    a=parser.parse_args()
    result=run(a.cohort,a.design,a.fit,a.replicates)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
