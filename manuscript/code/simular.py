from pathlib import Path
import argparse,json,time
import numpy as np,pandas as pd
from scipy.special import expit,logit
from scipy.stats import skew,norm
ap=argparse.ArgumentParser();ap.add_argument('--cohort',required=True);ap.add_argument('--design',required=True);ap.add_argument('--fit',required=True);ap.add_argument('--recipient',choices=['parents','friends'],required=True);ap.add_argument('--output',required=True);ap.add_argument('--scratch',required=True);ap.add_argument('--replicates',type=int,default=1000);a=ap.parse_args();O=Path(a.output);W=Path(a.scratch);O.mkdir(exist_ok=True,parents=True);W.mkdir(exist_ok=True,parents=True)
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
center=np.r_[0,np.average(X[:,1:],weights=w,axis=0)];scale=np.r_[1,np.sqrt(np.average((X[:,1:]-center[1:])**2,weights=w,axis=0))];Z=(X-center)/scale;T=np.diag(1/scale);T[0,1:]=-center[1:]/scale[1:];start=np.linalg.solve(T,b)
idx=np.array([lookup[x] for x in zip(d.design_strata,d.design_psu)]);j=names.index('same_sex');j2=names.index('no_linked_partner');same=d.group.eq('same_sex').to_numpy();event_units=np.unique(idx[same&(y==1)])
def refit(ww):
 ww=ww*(N/ww.sum());coef=start.copy()
 for it in range(60):
  eta=Z@coef;q=expit(eta);grad=Z.T@(ww*(q-y));error=float(np.abs(grad).max())
  if error<1e-5:return T@coef,error,it,True
  H=Z.T@((ww*q*(1-q))[:,None]*Z)
  try:step=np.linalg.solve(H,grad)
  except np.linalg.LinAlgError:return T@coef,error,it,False
  loss=np.sum(ww*(np.logaddexp(0,eta)-y*eta));alpha=1.
  for ls in range(25):
   new=coef-alpha*step;en=Z@new;nl=np.sum(ww*(np.logaddexp(0,en)-y*en))
   if nl<=loss+1e-8:break
   alpha*=.5
  coef=new
 return T@coef,error,it,False

# Illustrative fixed-covariate coverage stress test, not a fitted model of dependence.
rng=np.random.default_rng(20261229);person_codes=pd.factorize(d.pidp)[0];npeople=person_codes.max()+1;old_y=y.copy();all_results=[]
sd=np.array([2.5 if v.startswith('age_basis') else 1.5 for v in names]);sd[0]=2;prior=np.zeros(P);prior[0]=logit(.12);ip=np.diag(1/sd**2)
for true_or in [1.,1.5]:
 truth=b.copy();truth[j]=np.log(true_or);prob=expit(X@truth);threshold=norm.ppf(prob);reps=[]
 for k in range(a.replicates):
  latent=np.sqrt(.05)*rng.normal(size=len(fullframe))[idx]+np.sqrt(.30)*rng.normal(size=npeople)[person_codes]+np.sqrt(.65)*rng.normal(size=N)
  y=(latent<threshold).astype(float);bb,err,it,ok=refit(w)
  item={'converged':bool(ok),'same_sex_event_people':int(np.unique(person_codes[same&(y==1)]).size)}
  if ok:
   q=expit(X@bb);H=Z.T@((w*q*(1-q))[:,None]*Z);hi=np.linalg.inv(H);sc=np.zeros((len(fullframe),P));np.add.at(sc,idx,Z*(w*(y-q))[:,None]);J=np.zeros((P,P))
   for ix in stratum_indices:
    ss=sc[ix]-sc[ix].mean(0);J+=len(ix)/(len(ix)-1)*ss.T@ss
   vv=T@hi@J@hi@T.T;vv=(vv+vv.T)/2
   if np.linalg.eigvalsh(vv).min()<=0:item['converged']=False
   else:
    iv=np.linalg.inv(vv);C=np.linalg.inv(iv+ip);m=C@(iv@bb+ip@prior)
    for z in [j,j2]:
     lo,up=m[z]+np.array([-1.96,1.96])*np.sqrt(C[z,z]);item[names[z]]={'covered':bool(lo<=truth[z]<=up),'posterior_mean':float(m[z]),'interval_width':float(up-lo)}
  reps.append(item)
  if (k+1)%50==0:print(a.recipient,'true OR',true_or,'simulation',k+1,flush=True)
 good=[v for v in reps if v['converged']];res={'true_same_sex_or':true_or,'replicates':a.replicates,'successful':len(good),'failed':a.replicates-len(good),'same_sex_event_people_quantiles':np.quantile([x['same_sex_event_people'] for x in reps],[0,.025,.5,.975,1]).tolist(),'terms':{}}
 for z in [j,j2]:
  cov=np.mean([v[names[z]]['covered'] for v in good]);res['terms'][names[z]]={'coverage_successful':float(cov),'monte_carlo_se':float(np.sqrt(cov*(1-cov)/len(good))),'coverage_count_over_all_attempts':float(sum(v[names[z]]['covered'] for v in good)/a.replicates),'posterior_mean_bias':float(np.mean([v[names[z]]['posterior_mean'] for v in good])-truth[z])}
 all_results.append(res)
(O/'simulation.json').write_text(json.dumps({'recipient':a.recipient,'dependence_latent_psu_variance':.05,'dependence_latent_person_variance':.30,'independent_latent_variance':.65,'sampling':'Fixed observed covariates, weights, PSU/strata and eligibility; synthetic Gaussian-copula Bernoulli responses with exact logistic marginal probabilities. Dependence parameters chosen for a stress scenario, not estimated. Not real-world coverage or validation of selection assumptions.','scenarios':all_results},indent=2));print('SIM DONE',a.recipient,flush=True)
