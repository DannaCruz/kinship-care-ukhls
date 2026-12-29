"""Check the paired change after calibrating observed partners to all partnered records.
The bootstrap re-estimates the calibration in each replicate. Output is aggregate.
"""
import argparse, json
from pathlib import Path
import numpy as np
from scipy.special import expit
from concurrent.futures import ProcessPoolExecutor
from data_model import load_data, link_parents

def prepare(cohort,design,fit):
    a=load_data(cohort,design,fit,'parents')
    d=link_parents(a['d'])
    x,w,y=a['X'],a['w'],a['y']
    n=d.no_linked_partner.eq(1).to_numpy()
    m=d.other_pidp.notna().to_numpy()
    keep=m|n
    age=d.age_dv.to_numpy()
    c=4*np.digitize(age,[40,50,60,70])+2*d.female_recorded.to_numpy(int)+x[:,12].astype(int)
    frame=a['fullframe']
    regions=[z.index.to_numpy() for _,z in frame.groupby('design_strata')]
    assert len(np.unique(c[m]))==20
    out={}
    for name,mask in [('matched',m),('unmatched',~keep)]:
        out[name]=dict(n=int(mask.sum()),**{k:float(np.average(var[mask],weights=w[mask]))
                    for k,var in [('age',age),('female',x[:,3]),('own_parent',x[:,12]),('parent_care',y)]})
    xx=x[keep].copy()
    both=xx.copy()
    both[:,12]=np.maximum(both[:,12],d.loc[keep,'other_parent_presence'].fillna(0).to_numpy())
    y=y[keep]
    def design_matrix(z):
        mean=z.mean(0);mean[0]=0.
        scale=z.std(0);scale[0]=1.
        Z=(z-mean)/scale
        def estimate(v,start):
            b=start.copy()
            for step in range(55):
                p=expit(Z@b);u=Z.T@(v*(y-p))
                if np.abs(u).max()<1.e-5:break
                stepvec=np.linalg.solve(Z.T@((v*p*(1-p))[:,None]*Z),u)
                b+=stepvec/max(1.,np.abs(Z@stepvec).max()/4.)
            else: raise RuntimeError("logistic fit failed to converge")
            base=Z@b-z[:,1]*b[1]/scale[1]-z[:,2]*b[2]/scale[2]
            return b,float(np.average(expit(base+b[2]/scale[2])-expit(base),weights=v))
        b=estimate(np.ones(len(Z)),np.r_[-2.5,np.zeros(Z.shape[1]-1)])[0]
        return lambda v:estimate(v,b)[1]
    f,g=design_matrix(xx),design_matrix(both)
    def calibrated(weights):
        den=np.bincount(c[m],weights=weights[m],minlength=20)
        assert den.min()>0
        factors=np.bincount(c[~n],weights=weights[~n],minlength=20)/den
        new=weights.copy();new[m]*=factors[c[m]]
        v=new[keep]
        np.testing.assert_allclose(v.sum(),weights.sum(),rtol=1e-10)
        v/=v.mean()
        own=f(v);either=g(v)
        return [own,either,either-own],factors
    point,factors=calibrated(w)
    out.update(point=point,max_multiplier=float(factors.max()),
               min_matched_interviews=int(np.bincount(c[m],minlength=20).min()))
    return out,calibrated,w,regions,a['idx'],len(frame)

def batch(params):
    paths,offset,reps,seed=params
    out,calibrated,w,regions,index,length=prepare(*paths)
    rng=np.random.default_rng(seed+offset)
    draws=np.zeros((reps,length))
    for ix in regions:
        h=len(ix)
        draws[:,ix]=rng.multinomial(h-1,np.ones(h)/h,size=reps)*h/(h-1)
    values=[]
    for i,z in enumerate(draws):
        values.append(calibrated(w*z[index])[0])
        if (i+1)%100==0:print('Block',offset,'pairs',i+1,flush=True)
    return out,values

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ['cohort','design','fit','output']:parser.add_argument('--'+key,required=True,type=Path)
    parser.add_argument('--workers',default=2,type=int)
    a=parser.parse_args()
    # Fixed blocks make estimates reproducible regardless of the number of workers.
    jobs=[((a.cohort,a.design,a.fit),j,250,257131) for j in range(4)]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        runs=list(pool.map(batch,jobs))
    result=runs[0][0]
    array=np.vstack([x[1] for x in runs])
    result.update(order='Respondent, expanded, paired change. Values in probability units.',
                  percentile_intervals=np.quantile(array,[.025,.975],axis=0).T.tolist(),
                  replicates=len(array),seeds=[j[3]+j[1] for j in jobs])
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2))
