"""Exact prior-density importance ratios on the raw Bernoulli NUTS draws.
The design adjustment is recomputed at each reweighted posterior mean.
Report overlap diagnostics; do not use this shortcut when overlap is poor.
"""
import argparse,json
from pathlib import Path
import numpy as np
import arviz as az
from scipy.special import logsumexp
from scipy.linalg import cholesky,solve_triangular
from data_model import load_data,design_matrices

def quantile(x,w,q):
    ix=np.argsort(x);xx=x[ix];ww=w[ix]
    pos=np.cumsum(ww)-.5*ww
    return np.interp(q,pos/ww.sum(),xx)

def main():
    ap=argparse.ArgumentParser()
    for name in ['cohort','design','fit','recipient','draws','output']:ap.add_argument('--'+name,required=True)
    a=ap.parse_args();data=load_data(a.cohort,a.design,a.fit,a.recipient);names=data['names']
    raw=np.load(a.draws)['raw'];b=raw.reshape(-1,len(names));js=[names.index('same_sex'),names.index('no_linked_partner')]
    results=[]
    for sd in [.5,1.5,3.]:
        lw=-.5*np.sum(b[:,js]**2,axis=1)*(1/sd**2-1/1.5**2)
        # PSIS is a diagnostic here: summaries use unsmoothed exact ratios.
        if sd==1.5:k=None
        else:_,k=az.psislw(lw)
        w=np.exp(lw-logsumexp(lw));ess=1/(w@w)
        assert ess>len(w)*.5 and (k is None or k<.5),(sd,ess,k)
        mean=w@b;H,V=design_matrices(data,mean);Hi=np.linalg.inv(H);Hi=(Hi+Hi.T)/2
        A=solve_triangular(cholesky(Hi,lower=False),cholesky(V,lower=False),lower=False)
        adjusted=(b-mean)@A+mean
        terms=[]
        for j in js:
            terms.append(dict(term=names[j],or_quantiles=np.exp(quantile(adjusted[:,j],w,[.025,.5,.975])).tolist(),
                              probability_positive=float(np.clip(w@(adjusted[:,j]>0),0,1)),
                              raw_or_quantiles=np.exp(quantile(b[:,j],w,[.025,.5,.975])).tolist()))
        results.append(dict(group_prior_sd=sd,pareto_k=None if k is None else float(k),weight_ess=float(ess),
                            total_draws=len(w),terms=terms))
    out={'recipient':a.recipient,'scenarios':results,'note':'Importance reweighting changes only the two partnership-coefficient priors. Weight ESS measures overlap, not MCMC effective sample size. Design transform recomputed per scenario; no additional MCMC fits or coverage claims. Sign probabilities are finite-draw estimates; an empirical zero or one is not mathematical certainty.'}
    Path(a.output).write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))

if __name__=='__main__':main()
