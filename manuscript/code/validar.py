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
bb,err,it,ok=refit(w);assert ok and np.max(np.abs(bb-b))<1e-4
rng=np.random.default_rng(20261228);B=a.replicates;mult=np.zeros((B,len(fullframe)))
for ix in stratum_indices:
 n=len(ix);mult[:,ix]=rng.multinomial(n-1,np.repeat(1/n,n),size=B)*n/(n-1)
boot=[];status=[];event_counts=[];t0=time.monotonic()
for k in range(B):
 ww=w*mult[k,idx];bb,err,it,ok=refit(ww);boot.append(bb);status.append({'replicate':k,'converged':bool(ok),'gradient':err,'iterations':it});event_counts.append(int((mult[k,event_units]>0).sum()))
 if (k+1)%50==0:print(a.recipient,k+1,'/',B,'elapsed',round(time.monotonic()-t0),'failures',sum(not v['converged'] for v in status),flush=True)
boot=np.array(boot);success=np.array([x['converged'] for x in status]);np.savez(W/'bootstrap.npz',coefficients=boot,success=success,names=names,event_psu_counts=event_counts)
loo=[]
for unit in event_units:
 bb,err,it,ok=refit(w*(idx!=unit));loo.append({'converged':bool(ok),'same_beta':float(bb[j]),'no_linked_beta':float(bb[j2]),'same_beta_change':float(bb[j]-b[j]),'gradient':err})
# Save summaries only; no PSU or person identifiers exported.
res={'recipient':a.recipient,'N':N,'B':B,'successful_replicates':int(success.sum()),'failed_replicates':int((~success).sum()),'same_sex_event_people':int(d.loc[same&(y==1),'pidp'].nunique()),'same_sex_event_psus':len(event_units),'bootstrap_event_psu_count_quantiles':np.quantile(event_counts,[0,.025,.5,.975,1]).tolist(),'original_refit_max_difference':float(np.max(np.abs(refit(w)[0]-b))),'coefficients':[],'loo_event_psus':loo,'note':'Conditional design bootstrap. Not empirical coverage against known truth and not posterior draws. Percentile intervals are design confidence intervals, not Bayesian credible intervals.'}
for i,name in enumerate(names):
 bs=boot[success,i];q=np.quantile(bs,[.025,.5,.975]);se=float(bs.std(ddof=1));res['coefficients'].append({'term':name,'mle':float(b[i]),'sandwich_se':float(np.sqrt(V[i,i])),'bootstrap_se':se,'se_ratio':se/np.sqrt(V[i,i]),'bootstrap_bias':float(bs.mean()-b[i]),'skewness':float(skew(bs)),'percentile_beta':q.tolist(),'percentile_or':np.exp(q).tolist(),'design_normal_or':np.exp(b[i]+np.array([-1.96,0,1.96])*np.sqrt(V[i,i])).tolist()})
# Prior sensitivity changes only partnership log-odds prior SDs: .5, 1.5 and 3.
res['prior_sensitivity']={}
for label,group_sd in [('skeptical',.5),('default',1.5),('diffuse',3.)]:
 sd=np.array([2.5 if v.startswith('age_basis') else 1.5 for v in names]);sd[0]=2;sd[j]=sd[j2]=group_sd;prior=np.zeros(P);prior[0]=logit(.12);iv=np.linalg.inv(V);ip=np.diag(1/sd**2);C=np.linalg.inv(iv+ip);m=C@(iv@b+ip@prior)
 res['prior_sensitivity'][label]={names[z]:{'or_interval':np.exp(m[z]+np.array([-1.96,0,1.96])*np.sqrt(C[z,z])).tolist(),'probability_positive':float(norm.cdf(m[z]/np.sqrt(C[z,z])))} for z in [j,j2]}
(O/'validation.json').write_text(json.dumps(res,indent=2));(W/'replicate_status.json').write_text(json.dumps(status,indent=2));print('DONE',a.recipient,flush=True)

regular=success&(np.array(event_counts)>0)
res['numerically_converged_replicates']=res['successful_replicates']
res['zero_event_boundary_replicates']=int((np.array(event_counts)==0).sum())
res['regular_replicates']=int(regular.sum())
res['raw_full_sd_warning']='Any all-zero target-event subgroup implies no finite unpenalized subgroup estimate. Raw numerical SD including such replicates is not a valid finite-MLE SD.'
for i,name in enumerate(names):
 bs=boot[regular,i];res['coefficients'][i]['regular_bootstrap_se']=float(bs.std(ddof=1));res['coefficients'][i]['regular_se_ratio']=float(bs.std(ddof=1)/np.sqrt(V[i,i]));res['coefficients'][i]['regular_skewness']=float(skew(bs))
# For the target group, represent zero-event boundary estimates as negative infinity for quantiles only.
bs=boot[:,j].copy();bs[np.array(event_counts)==0]=-np.inf
res['same_sex_boundary_inclusive_percentile_or']=np.exp(np.quantile(bs,[.025,.5,.975])).tolist()
(O/'validation.json').write_text(json.dumps(res,indent=2))
