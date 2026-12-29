"""Survey-weighted logistic estimating equations, design covariance and Gaussian-summary Bayesian update.
No respondent records are written to the output directory.
"""
from pathlib import Path
import argparse,json
import numpy as np,pandas as pd
from scipy.special import expit,logit
from scipy.optimize import minimize
from scipy.interpolate import BSpline
from scipy.stats import norm

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--recipient',choices=['parents','friends'],required=True);ap.add_argument('--cohort',required=True);ap.add_argument('--design',required=True);ap.add_argument('--output',required=True);ap.add_argument('--scratch',required=True);a=ap.parse_args();O=Path(a.output);O.mkdir(parents=True,exist_ok=True);W=Path(a.scratch);W.mkdir(parents=True,exist_ok=True)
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
 results={};stored={};rng=np.random.default_rng(20261228)
 target=1 if a.recipient=='parents' else 5
 d['any_care_original']=d.aidxhh.copy()
 complete=d.naidxhh.ge(1)&d.aidhu1.isin(range(1,7))&((d.naidxhh==1)|d.aidhu2.isin(range(1,7)))
 d['eligible_recipient']=(d.aidxhh==2)|((d.aidxhh==1)&complete)
 d['target_reported']=d[['aidhu1','aidhu2']].eq(target).any(axis=1)
 d['aidxhh']=np.where(d.eligible_recipient,np.where((d.any_care_original==1)&d.target_reported,1,2),-9)
 for name,features,minwave in [('primary',common+kin+change,5),('limited_two',common+kin+change,5),('first_only',common+kin+change,5),('without_first_transition',common+kin+change,7)]:
  dd=d[(d.wave>=minwave)&d.aidxhh.isin([1,2])].copy()
  if name=='limited_two':dd=dd[(dd.any_care_original==2)|dd.naidxhh.le(2)].copy()
  if name=='first_only':dd['aidxhh']=np.where((dd.any_care_original==1)&dd.aidhu1.eq(target),1,2)
  features=[v for v in features if dd[v].nunique()>1 and v!=f'wave_{minwave}'];names=['intercept']+features;X=np.column_stack([np.ones(len(dd)),dd[features].to_numpy(float)]);y=(dd.aidxhh==1).to_numpy(float);w=dd.weight.to_numpy(float);w=w/w.mean();n,p=X.shape;assert np.linalg.matrix_rank(X)==p,(name,'rank deficient')
  center=np.r_[0,np.average(X[:,1:],weights=w,axis=0)];scale=np.r_[1,np.sqrt(np.average((X[:,1:]-center[1:])**2,weights=w,axis=0))];Z=(X-center)/scale
  def fun(b):
   eta=Z@b;q=expit(eta);return np.sum(w*(np.logaddexp(0,eta)-y*eta)),Z.T@(w*(q-y))
  def hess(b):
   q=expit(Z@b);return Z.T@((w*q*(1-q))[:,None]*Z)
  opt=minimize(fun,np.r_[logit(np.average(y,weights=w)),np.zeros(p-1)],jac=True,hess=hess,method='trust-exact',options={'gtol':1e-7,'maxiter':200});grad=float(np.max(np.abs(fun(opt.x)[1])));assert grad<1e-4,(name,opt.message,grad)
  T=np.diag(1/scale);T[0,1:]=-center[1:]/scale[1:];b=T@opt.x;q=expit(Z@opt.x);Hz=hess(opt.x);Hinv=np.linalg.inv(Hz)
  scores=np.zeros((len(fullframe),p));idx=np.array([lookup[x] for x in zip(dd.design_strata,dd.design_psu)]);np.add.at(scores,idx,Z*(w*(y-q))[:,None]);J=np.zeros((p,p))
  for ix in stratum_indices:
   ss=scores[ix];ss=ss-ss.mean(0);J+=len(ix)/(len(ix)-1)*ss.T@ss
  V=T@Hinv@J@Hinv@T.T;V=(V+V.T)/2;print(name,'condition',np.linalg.cond(Hz),'cov eigen',np.linalg.eigvalsh(V).min(),flush=True);assert np.linalg.eigvalsh(V).min()>0
  sd=np.array([2.5 if v.startswith('age_basis') else 1.5 for v in names]);sd[0]=2.;prior=np.zeros(p);prior[0]=logit(.12)
  def posterior(mult=1):
   precision=np.diag(1/(sd*mult)**2);iv=np.linalg.inv(V);C=np.linalg.inv(iv+precision);C=(C+C.T)/2;m=C@(iv@b+precision@prior);return m,C
  m,C=posterior();mwide,Cwide=posterior(2);se=np.sqrt(np.diag(C));co=[]
  for j,v in enumerate(names):
   co.append(dict(term=v,beta=float(m[j]),lower=float(m[j]-1.96*se[j]),upper=float(m[j]+1.96*se[j]),odds_ratio=float(np.exp(m[j])),or_lower=float(np.exp(m[j]-1.96*se[j])),or_upper=float(np.exp(m[j]+1.96*se[j])),probability_positive=float(norm.cdf(m[j]/se[j])),design_mle=float(b[j]),design_se=float(np.sqrt(V[j,j]))))
  counts=[dict(wave=int(wv),group=g,n=len(z),events=int((z.aidxhh==1).sum()),zero_kin=int(z.zero_kin.sum())) for (wv,g),z in dd.groupby(['wave','group'])]
  item={'n':n,'people':int(dd.pidp.nunique()),'events':int(y.sum()),'recipient':a.recipient,'distinct_event_people':int(dd.loc[y==1,'pidp'].nunique()),'same_sex_event_people':int(dd.loc[(y==1)&(dd.group=='same_sex'),'pidp'].nunique()),'terms':co,'group_counts':counts,'diagnostics':{'max_gradient':grad,'information_condition_scaled':float(np.linalg.cond(Hz)),'design_cov_min_eigenvalue':float(np.linalg.eigvalsh(V).min()),'design_psus':len(fullframe),'design_strata':len(stratum_indices),'rank':int(np.linalg.matrix_rank(Z)),'parameters':p,'weighted_brier_in_sample':float(np.average((y-q)**2,weights=w)),'weight_kish_personwaves_not_independent_n':float(w.sum()**2/(w@w))},'prior_sensitivity_same_sex':{'mean':float(mwide[names.index('same_sex')]),'sd':float(np.sqrt(Cwide[names.index('same_sex'),names.index('same_sex')]))}}
  # Common-distribution adjusted probabilities at wave 13; descriptive standardization, not causal interventions.
  last=dd.wave==13;XX=X[last].copy();ww=w[last];draws=rng.multivariate_normal(m,C,size=4000);probs=[]
  for group in ['different_sex','same_sex','no_linked_partner']:
   xx=XX.copy();xx[:,names.index('same_sex')]=group=='same_sex';xx[:,names.index('no_linked_partner')]=group=='no_linked_partner';vv=[]
   for start in range(0,len(draws),100):vv.extend((ww@expit(xx@draws[start:start+100].T)/ww.sum()).tolist())
   probs.append(np.array(vv))
  def summ(v):
   qs=np.quantile(v,[.025,.5,.975]);return {'lower':float(qs[0]),'median':float(qs[1]),'upper':float(qs[2])}
  item['standardized_wave13']={g:summ(v) for g,v in zip(['different_sex','same_sex','no_linked_partner'],probs)};item['risk_difference_same_minus_different']=summ(probs[1]-probs[0]);item['risk_difference_same_minus_different']['probability_positive']=float(norm.cdf(m[names.index('same_sex')]/np.sqrt(C[names.index('same_sex'),names.index('same_sex')])));results[name]=item
  np.savez(W/(name+'.npz'),beta_mle=b,design_cov=V,posterior_mean=m,posterior_cov=C,names=np.array(names));print(name,json.dumps({'same_sex':co[names.index('same_sex')],'difference':item['risk_difference_same_minus_different']}),flush=True)
 (O/'resultados.json').write_text(json.dumps(results,indent=2));audit={'source_personwaves':len(d),'eligible_lag_personwaves':int((d.wave>=5).sum()),'excluded_outcome_or_recipient_unknown_lag':int(((d.wave>=5)&~d.aidxhh.isin([1,2])).sum()),'age_min':float(d.age_dv.min()),'age_max':float(d.age_dv.max()),'posterior_method':'Exact Gaussian update conditional on asymptotic design-normal likelihood for survey logistic coefficient estimates; not full Bernoulli MCMC.','primary_waves':[5,7,9,11,13],'zero_composition':'Fractions and entropy set to zero with explicit zero-subtotal indicator; transformation zero outside both-positive state with previous-zero and both-positive flags.','group_effect':'Common association across waves; no interaction with kin indicators estimated.'};(O/'auditoria.json').write_text(json.dumps(audit,indent=2))
if __name__=='__main__':main()
