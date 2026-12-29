"""Direct weighted Bernoulli NUTS and Williams--Savitsky-type design adjustment.

The Bernoulli product is a working likelihood, not a joint longitudinal model.
All repeat interviews remain together in the PSU score covariance. No random
effects or independence-based population intervals are claimed.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
from scipy.special import expit, logit
from scipy.optimize import minimize
from scipy.linalg import cholesky, solve_triangular
from scipy.stats import skew
import pymc as pm
import pytensor.tensor as pt
from pytensor.graph.op import Op
import arviz as az
from data_model import load_data, design_matrices


class LogisticCache:
    def __init__(self,X,y,w):
        self.X,self.y,self.w=X,y,w
        self.last=None
    def evaluate(self,b):
        if self.last is None or not np.array_equal(b,self.last):
            eta=self.X@b
            self.value=np.array(np.sum(self.w*(self.y*eta-np.logaddexp(0,eta))))
            self.gradient=self.X.T@(self.w*(self.y-expit(eta)))
            self.last=b.copy()
        return self.value,self.gradient

class LogisticGrad(Op):
    itypes=[pt.dvector];otypes=[pt.dvector]
    def __init__(self,cache):self.cache=cache
    def perform(self,node,inputs,outputs):outputs[0][0]=self.cache.evaluate(inputs[0])[1].copy()

class LogisticLogp(Op):
    itypes=[pt.dvector];otypes=[pt.dscalar]
    def __init__(self,cache):self.cache=cache;self.g=LogisticGrad(cache)
    def perform(self,node,inputs,outputs):outputs[0][0]=self.cache.evaluate(inputs[0])[0].copy()
    def grad(self,inputs,grads):return [grads[0]*self.g(inputs[0])]

def summarize(draws,names):
    ans=[]
    for j,name in enumerate(names):
        x=draws[:,j];q=np.quantile(x,[.025,.5,.975]);oq=np.exp(q)
        ans.append(dict(term=name,mean=float(x.mean()),sd=float(x.std(ddof=1)),
                        beta_quantiles=q.tolist(),or_quantiles=oq.tolist(),
                        probability_positive=float((x>0).mean()),skewness=float(skew(x))))
    return ans

def diagnostics(idata,var):
    ss=az.summary(idata,var_names=[var],kind='diagnostics')
    return dict(max_rhat=float(az.rhat(idata,var_names=[var])[var].max()),
                min_ess_bulk=float(ss.ess_bulk.min()),min_ess_tail=float(ss.ess_tail.min()),
                divergences=int(idata.sample_stats.diverging.sum()),
                max_tree_depth=int(idata.sample_stats.tree_depth.max()),
                bfmi=az.bfmi(idata).tolist())

def main():
    ap=argparse.ArgumentParser()
    for name in ['cohort','design','fit','output','scratch']:ap.add_argument('--'+name,required=True)
    ap.add_argument('--recipient',choices=['parents','friends','any'],required=True)
    ap.add_argument('--domain',choices=['full','own','either'],default='full')
    ap.add_argument('--group-sd',type=float,default=1.5)
    ap.add_argument('--draws',type=int,default=1500);ap.add_argument('--tune',type=int,default=1500)
    ap.add_argument('--seed',type=int,default=20261230)
    a=ap.parse_args();O=Path(a.output);W=Path(a.scratch)
    O.mkdir(parents=True,exist_ok=True);W.mkdir(parents=True,exist_ok=True)
    data=load_data(a.cohort,a.design,a.fit,a.recipient,a.domain)
    X,y,w,names=data['X'],data['y'],data['w'],data['names'];p=X.shape[1]
    H0,V0=design_matrices(data,data['b'])
    np.testing.assert_allclose(V0,data['V'],rtol=1e-5,atol=1e-7)
    sd=np.array([2.5 if n.startswith('age_basis') else 1.5 for n in names]);sd[0]=2.
    sd[names.index('same_sex')]=sd[names.index('no_linked_partner')]=a.group_sd
    mu=np.zeros(p);mu[0]=logit(.12);precision=1/sd**2
    # Optimisation and sampling parameterisations change coordinates only.
    # The independent priors remain on the original coefficients.
    center=np.r_[0,np.average(X[:,1:],weights=w,axis=0)]
    scale=np.r_[1,np.sqrt(np.average((X[:,1:]-center[1:])**2,weights=w,axis=0))]
    Z=(X-center)/scale;T=np.diag(1/scale);T[0,1:]=-center[1:]/scale[1:]
    def objective(g):
        b=T@g;eta=Z@g;delta=b-mu
        return np.sum(w*(np.logaddexp(0,eta)-y*eta))+.5*np.sum(delta**2*precision),Z.T@(w*(expit(eta)-y))+T.T@(precision*delta)
    def hessian(g):
        q=expit(Z@g)
        return Z.T@((w*q*(1-q))[:,None]*Z)+T.T@np.diag(precision)@T
    opt=minimize(objective,np.linalg.solve(T,data['b']),jac=True,hess=hessian,method='trust-exact',options={'gtol':1e-7,'maxiter':200})
    gradient=float(np.abs(objective(opt.x)[1]).max());assert gradient<1e-4
    mode=T@opt.x
    C=T@np.linalg.inv(hessian(opt.x))@T.T;C=(C+C.T)/2;L=np.linalg.cholesky(C)
    # Whiten the likelihood matrix once to keep each exact gradient inexpensive.
    Xw=X@L;offset=X@mode
    class WhitenedCache(LogisticCache):
        def evaluate(self,z):
            if self.last is None or not np.array_equal(z,self.last):
                eta=offset+self.X@z
                self.value=np.array(np.sum(self.w*(self.y*eta-np.logaddexp(0,eta))))
                self.gradient=self.X.T@(self.w*(self.y-expit(eta)))
                self.last=z.copy()
            return self.value,self.gradient
    cache=WhitenedCache(Xw,y,w)
    # Verify the custom likelihood's gradient in all sampling coordinates.
    ztest=np.random.default_rng(a.seed).normal(0,.2,p);analytic=cache.evaluate(ztest)[1].copy();numeric=[]
    for j in range(p):
        step=np.eye(p)[j]*1e-4
        numeric.append((cache.evaluate(ztest+step)[0]-cache.evaluate(ztest-step)[0])/2e-4)
    grad_error=float(np.max(np.abs(analytic-numeric)));assert grad_error<1e-5,grad_error
    print(a.recipient,'prior SD',a.group_sd,'N',len(y),'events',int(y.sum()),'gradient check',grad_error,flush=True)
    started=time.monotonic()
    with pm.Model(coords={'term':names}) as model:
        z=pm.Flat('z',shape=p,initval=np.zeros(p))
        beta=pm.Deterministic('beta',mode+pt.dot(L,z),dims='term')
        pm.Potential('coefficient_priors',pm.logp(pm.Normal.dist(mu=mu,sigma=sd),beta).sum())
        pm.Potential('weighted_bernoulli',LogisticLogp(cache)(z))
        def progress(trace,draw):
            if draw.draw_idx%500==0:print(a.recipient,a.group_sd,'chain',draw.chain,'iteration',draw.draw_idx,flush=True)
        idata=pm.sample(draws=a.draws,tune=a.tune,chains=4,cores=4,random_seed=a.seed,
                        init='adapt_diag',target_accept=.95,progressbar=False,
                        blas_cores=1,callback=progress,mp_ctx='fork')
    idata.to_netcdf(W/'raw_posterior.nc')
    raw=idata.posterior.beta.values;flat=raw.reshape(-1,p);mean=flat.mean(0)
    H,V=design_matrices(data,mean);Hi=np.linalg.inv(H);Hi=(Hi+Hi.T)/2
    # Cholesky roots R'R; row draws transform by R2^{-1} R1.
    R2=cholesky(Hi,lower=False);R1=cholesky(V,lower=False)
    A=solve_triangular(R2,R1,lower=False)
    np.testing.assert_allclose(A.T@Hi@A,V,rtol=1e-6,atol=1e-8)
    adjusted=(flat-mean)@A+mean
    adjchain=adjusted.reshape(raw.shape)
    adjdata=az.from_dict(posterior={'beta':adjchain},coords={'term':names},dims={'beta':['term']})
    adjss=az.summary(adjdata,kind='diagnostics')
    dg=diagnostics(idata,'beta')
    dg['adjusted_max_rhat']=float(az.rhat(adjdata)['beta'].max())
    dg['adjusted_min_ess_bulk']=float(adjss.ess_bulk.min());dg['adjusted_min_ess_tail']=float(adjss.ess_tail.min())
    np.savez(W/'draws.npz',raw=raw,adjusted=adjchain,names=names,transformation=A,likelihood_cov=Hi,design_cov=V)
    # Marginal, same-covariate-distribution standardisation. Not causal.
    dd=data['d'];last=dd.wave.to_numpy()==13;ww=w[last];xx=X[last]
    chosen=adjusted[np.linspace(0,len(adjusted)-1,2000,dtype=int)]
    predictions={};values=[]
    for group in ['different_sex','same_sex','no_linked_partner']:
        xg=xx.copy();xg[:,names.index('same_sex')]=group=='same_sex';xg[:,names.index('no_linked_partner')]=group=='no_linked_partner'
        probs=[]
        for k in range(0,len(chosen),100):probs.extend((ww@expit(xg@chosen[k:k+100].T)/ww.sum()).tolist())
        values.append(np.array(probs));predictions[group]=np.quantile(probs,[.025,.5,.975]).tolist()
    predictions['same_minus_different']=np.quantile(values[1]-values[0],[.025,.5,.975]).tolist()
    same=dd.group.eq('same_sex').to_numpy()
    result=dict(domain=a.domain,recipient=a.recipient,group_prior_sd=a.group_sd,n=len(y),people=int(dd.pidp.nunique()),
                events=int(y.sum()),same_sex_records=int(same.sum()),same_sex_events=int(y[same].sum()),
                same_sex_people=int(dd.loc[same,'pidp'].nunique()),same_sex_event_people=int(dd.loc[same&(y==1),'pidp'].nunique()),
                same_sex_event_psus=int(len(np.unique(data['idx'][same&(y==1)]))),
                design_psus=len(data['fullframe']),design_strata=len(data['stratum_indices']),
                prior_mean=mu.tolist(),prior_sd=sd.tolist(),raw=summarize(flat,names),adjusted=summarize(adjusted,names),
                standardized_wave13=predictions,diagnostics=dg,gradient_check_error=grad_error,map_gradient=gradient,
                elapsed_seconds=time.monotonic()-started,chains=4,draws_per_chain=a.draws,tune=a.tune,seed=a.seed,
                design_effect={n:float(V[j,j]/Hi[j,j]) for j,n in enumerate(names)},
                note='Weighted Bernoulli pseudo-posterior with asymptotic PSU/stratum covariance adjustment. No person random effects. Adjusted draws are not an exact generative posterior. Gaussian assumptions are not imposed on raw coefficient draws, but the design correction remains asymptotic.')
    if a.domain!='full':
        for field in ('same_sex_events','same_sex_event_people','same_sex_event_psus'):
            result.pop(field,None)
    (O/'results.json').write_text(json.dumps(result,indent=2))
    print('DONE',a.recipient,a.group_sd,json.dumps(dg),flush=True)

if __name__=='__main__':main()
