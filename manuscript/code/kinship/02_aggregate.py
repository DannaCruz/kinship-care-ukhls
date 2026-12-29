from pathlib import Path
import pandas as pd,numpy as np,json
from scipy.special import logit
R=Path.cwd();W=R/'work';O=R/'results'
p=pd.read_pickle(W/'cohort.pkl');groups=['different_sex','same_sex','no_linked_partner'];waves=[3,5,7,9,11,13];ys=['parent_presence','siblings','children','grandchildren']
# Fixed standard: weighted baseline age composition of the retained cohort.
b=p[p.wave==3];target=b.groupby('ageband').weight.sum().reindex(range(3)).to_numpy();target=target/target.sum()
ps=pd.read_pickle(W/'design_frame.pkl')[['design_strata','design_psu']].sort_values(['design_strata','design_psu']).reset_index(drop=True)
lookup={(s,u):i for i,(s,u) in enumerate(ps.itertuples(index=False,name=None))}
u=np.array([lookup[x] for x in zip(p.design_strata,p.design_psu)])
c=np.array([groups.index(g)*18+waves.index(int(w))*3+int(a) for g,w,a in zip(p.group,p.wave,p.ageband)])
arr=np.zeros((len(ps),54,5));weights=p.weight.to_numpy()
np.add.at(arr,(u,c,0),weights)
for k,y in enumerate(ys):np.add.at(arr,(u,c,k+1),weights*p[y].to_numpy())
base=arr.sum(axis=0);means=(base[:,1:]/base[:,0,None]).reshape(3,6,3,4);mean=(means*target[None,None,:,None]).sum(axis=2)
def transform(x):
 out=np.log1p(x);out[...,0]=logit(x[...,0]);return out
assert np.all(mean>0) and np.all((mean[...,0]>0)&(mean[...,0]<1))
# Rao-Wu rescaled bootstrap with shared PSU draws across every wave/group/outcome.
rng=np.random.default_rng(41921);B=1500;mult=np.zeros((B,len(ps)));singleton=[]
for st,sub in ps.groupby('design_strata'):
 ix=sub.index.to_numpy();n=len(ix)
 if n==1:mult[:,ix]=rng.poisson(1,size=(B,1));singleton.append(int(st))
 else:mult[:,ix]=rng.multinomial(n-1,np.ones(n)/n,size=B)*n/(n-1)
rep=(mult@arr.reshape(len(ps),-1)).reshape(B,54,5)
assert np.all(rep[:,:,0]>0),'Empty bootstrap age cell'
rep=(rep[:,:,1:]/rep[:,:,0,None]).reshape(B,3,6,3,4)
rep=(rep*target[None,None,None,:,None]).sum(axis=3)
assert np.all(rep>=0) and np.all((rep[...,0]>0)&(rep[...,0]<1))
z=transform(mean).reshape(-1);zr=transform(rep).reshape(B,-1);cov=np.cov(zr,rowvar=False)
# Small diagonal regularization for numerical conditioning, explicitly recorded.
ridge=1e-6*float(np.median(np.diag(cov)));cov+=np.eye(72)*ridge
np.savez(W/'aggregates.npz',mean=mean,z=z,cov=cov,rep=rep,target_age=target)
records=[]
for gi,g in enumerate(groups):
 for ti,w in enumerate(waves):
  d=p[(p.group==g)&(p.wave==w)];ww=d.weight.to_numpy()
  records.append({'group':g,'wave':w,'n':len(d),'kish_n':float(ww.sum()**2/(ww@ww)),'psus':int(d.design_psu.nunique()),'mean':mean[gi,ti].tolist(),'bootstrap_se':rep[:,gi,ti].std(axis=0,ddof=1).tolist()})
audit={'groups':groups,'waves':waves,'outcomes':ys,'people':int(p.pidp.nunique()),'age_standard_baseline':target.tolist(),'age_bands':['16-39','40-59','60+'],'PSUs':len(ps),'strata':int(ps.design_strata.nunique()),'singleton_strata_count':len(singleton),'singleton_method':'Independent Poisson(1) multiplier for genuine singleton PSUs; sensitivity required, not certainty units','bootstrap_replicates':B,'covariance_ridge':ridge,'covariance_min_eigenvalue':float(np.linalg.eigvalsh(cov)[0]),'records':records,'complete_case_limitation':'Longitudinal weights do not additionally adjust item nonresponse; target restricted to balanced complete observed histories.'}
(O/'design_audit.json').write_text(json.dumps(audit,indent=2));print(json.dumps({k:v for k,v in audit.items() if k!='records'},indent=2));print([r for r in records if r['group']=='same_sex'])
