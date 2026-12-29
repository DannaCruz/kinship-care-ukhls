from pathlib import Path
import argparse,json
import numpy as np,pymc as pm,pytensor.tensor as pt,arviz as az
R=Path.cwd();W=R/'work';O=R/'results'
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--name',default='main');ap.add_argument('--train',type=int,default=6);ap.add_argument('--draws',type=int,default=1500);ap.add_argument('--tune',type=int,default=1500);ap.add_argument('--independent',action='store_true');args=ap.parse_args()
 d=np.load(W/'aggregates.npz');obs=d['z'];cov=d['cov'];ix=np.array([g*24+t*4+k for g in range(3) for t in range(args.train) for k in range(4)])
 with pm.Model() as model:
  alpha=pm.Normal('alpha',np.array([0.,-2.,-2.,-2.]),np.array([1.5,1.,1.,1.]),shape=4)
  beta=pm.Normal('beta',0,1,shape=(2,4));center=pt.concatenate([alpha[None,:],alpha[None,:]+beta],axis=0)
  if args.independent:A=pt.zeros((4,4))
  else:
   raw=pm.Normal('A_raw',0,np.eye(4)*.35+.15,shape=(4,4));A=pm.Deterministic('A',.95*raw/pt.sqrt(1+pt.sum(raw**2)))
  L,corr,std=pm.LKJCholeskyCov('innovation',n=4,eta=2,sd_dist=pm.HalfNormal.dist(.3),compute_corr=True)
  state=[pm.Normal('eta0',center,.5,shape=(3,4),initval=np.column_stack([d['z'].reshape(3,6,4)[:,0,0],np.log(d['mean'][:,0,1:]/(20-d['mean'][:,0,1:]))]))]
  innov_raw=pm.Normal('innov_raw',0,1,shape=(5,3,4))
  for t in range(1,6):
   mu=center+(state[-1]-center)@A.T
   state.append(mu+innov_raw[t-1]@L.T)
  eta=pm.Deterministic('eta',pt.stack(state,axis=1))
  transformed=pm.Deterministic('transformed',pt.concatenate([eta[:,:,:1],pt.log1p(20*pm.math.sigmoid(eta[:,:,1:]))],axis=2))
  mean=pm.Deterministic('mean',pt.concatenate([pm.math.sigmoid(eta[:,:,:1]),20*pm.math.sigmoid(eta[:,:,1:])],axis=2))
  pm.MvNormal('survey_estimate',mu=transformed.reshape((-1,))[ix],chol=np.linalg.cholesky(cov[np.ix_(ix,ix)]),observed=obs[ix])
  prior=pm.sample_prior_predictive(draws=300,random_seed=412)
  def progress(trace,draw):
   if draw.draw_idx % 500 == 0: print(f'chain {draw.chain}: iteration {draw.draw_idx}, tuning={draw.tuning}',flush=True)
  fit=pm.sample(args.draws,tune=args.tune,chains=4,cores=4,random_seed=421,target_accept=.98,progressbar=False,compute_convergence_checks=True,blas_cores=1,callback=progress)
 fit.to_netcdf(W/(args.name+'.nc'));prior.to_netcdf(W/(args.name+'_prior.nc'))
 names=['alpha','beta','innovation_stds','innovation_corr','eta']+([] if args.independent else ['A'])
 ss=az.summary(fit,var_names=names,kind='diagnostics')
 diag={'max_rhat':max(float(x.max()) for x in az.rhat(fit,var_names=names).data_vars.values()),'min_ess_bulk':float(ss.ess_bulk.min()),'min_ess_tail':float(ss.ess_tail.min()),'divergences':int(fit.sample_stats.diverging.sum()),'max_tree_depth':int(fit.sample_stats.tree_depth.max()),'bfmi':az.bfmi(fit).tolist(),'draws_per_chain':args.draws,'tune':args.tune,'chains':4,'train_waves':args.train,'independent':args.independent}
 (O/(args.name+'_diagnostics.json')).write_text(json.dumps(diag,indent=2));print(json.dumps(diag,indent=2))
if __name__=='__main__':main()
