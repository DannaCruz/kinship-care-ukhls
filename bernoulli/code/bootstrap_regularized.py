"""Design-bootstrap sensitivity of the penalised mode, not posterior draws."""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.special import expit,logit
from scipy.stats import skew
from data_model import load_data

def main():
    ap=argparse.ArgumentParser()
    for v in ['cohort','design','fit','output','scratch','recipient']:ap.add_argument('--'+v,required=True)
    ap.add_argument('--replicates',type=int,default=1000)
    a=ap.parse_args();O=Path(a.output);W=Path(a.scratch);O.mkdir(parents=True,exist_ok=True);W.mkdir(parents=True,exist_ok=True)
    dat=load_data(a.cohort,a.design,a.fit,a.recipient);X,y,w,names=dat['X'],dat['y'],dat['w'],dat['names'];N,P=X.shape
    center=np.r_[0,np.average(X[:,1:],weights=w,axis=0)]
    scale=np.r_[1,np.sqrt(np.average((X[:,1:]-center[1:])**2,weights=w,axis=0))]
    Z=(X-center)/scale;T=np.diag(1/scale);T[0,1:]=-center[1:]/scale[1:]
    start=np.linalg.solve(T,dat['b']);sd=np.array([2.5 if n.startswith('age_basis') else 1.5 for n in names]);sd[0]=2.
    mu=np.zeros(P);mu[0]=logit(.12);Pi=np.diag(1/sd**2);prior_hessian=T.T@Pi@T
    def refit(ww):
        ww=ww*N/ww.sum();g=start.copy()
        for it in range(70):
            eta=Z@g;q=expit(eta);delta=T@g-mu
            grad=Z.T@(ww*(q-y))+T.T@Pi@delta
            err=float(np.abs(grad).max())
            if err<1e-5:return T@g,err,it,True
            H=Z.T@((ww*q*(1-q))[:,None]*Z)+prior_hessian
            step=np.linalg.solve(H,grad);loss=np.sum(ww*(np.logaddexp(0,eta)-y*eta))+.5*delta@Pi@delta
            alpha=1.
            for _ in range(25):
                new=g-alpha*step;en=Z@new;dn=T@new-mu
                nl=np.sum(ww*(np.logaddexp(0,en)-y*en))+.5*dn@Pi@dn
                if nl<=loss+1e-8:break
                alpha*=.5
            g=new
        return T@g,err,it,False
    original,err,it,ok=refit(w);assert ok
    rng=np.random.default_rng(20261228);B=a.replicates;mult=np.zeros((B,len(dat['fullframe'])))
    for ix in dat['stratum_indices']:
        n=len(ix);mult[:,ix]=rng.multinomial(n-1,np.repeat(1/n,n),size=B)*n/(n-1)
    same=dat['d'].group.eq('same_sex').to_numpy();units=np.unique(dat['idx'][same&(y==1)])
    boot=[];success=[];gradients=[];zero_events=[];started=time.monotonic()
    for k in range(B):
        bb,err,it,ok=refit(w*mult[k,dat['idx']]);boot.append(bb);success.append(ok);gradients.append(err);zero_events.append(not np.any(mult[k,units]>0))
        if (k+1)%100==0:print(a.recipient,k+1,'/',B,'seconds',round(time.monotonic()-started),flush=True)
    boot=np.array(boot);success=np.array(success);assert success.all(),int((~success).sum())
    np.savez(W/'bootstrap_map.npz',beta=boot,names=names,zero_events=zero_events)
    terms=[]
    for j,n in enumerate(names):
        terms.append(dict(term=n,mode=float(original[j]),percentile_or=np.exp(np.quantile(boot[:,j],[.025,.5,.975])).tolist(),sd=float(boot[:,j].std(ddof=1)),skewness=float(skew(boot[:,j]))))
    loo=[]
    for unit in units:
        bb,err,it,ok=refit(w*(dat['idx']!=unit));assert ok
        loo.append({n:float(np.exp(bb[names.index(n)])) for n in ['same_sex','no_linked_partner']})
    out=dict(recipient=a.recipient,replicates=B,successful=int(success.sum()),zero_event_replicates=int(sum(zero_events)),
             max_gradient=float(max(gradients)),terms=terms,leave_event_psu_out=loo,
             note='Stratified Rao-Wu bootstrap of the posterior mode under the weighted working likelihood and original priors. Quantiles are sampling-sensitivity summaries, not posterior intervals or demonstrated coverage. Each replicate weight is renormalised to the same person-wave total.')
    out['zero_event_same_sex_mode_or']=np.exp(boot[np.array(zero_events),names.index('same_sex')]).tolist()
    (O/'bootstrap_map.json').write_text(json.dumps(out,indent=2));print('DONE',a.recipient,flush=True)

if __name__=='__main__':main()
