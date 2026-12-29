from pathlib import Path
import numpy as np,arviz as az,json
from scipy.special import expit
R=Path.cwd();W=R/'work';O=R/'results'
d=np.load(W/'aggregates.npz');fit=az.from_netcdf(W/'holdout.nc')
a=fit.posterior['transformed'].stack(s=('chain','draw')).transpose('s',...).values.reshape(-1,72)
tr=np.array([g*24+t*4+k for g in range(3) for t in range(5) for k in range(4)]);te=np.setdiff1d(np.arange(72),tr)
V=d['cov'];B=np.linalg.solve(V[np.ix_(tr,tr)],V[np.ix_(tr,te)]).T
C=V[np.ix_(te,te)]-B@V[np.ix_(tr,te)];C=(C+C.T)/2
# Condition the correlated survey-estimation error on training residuals.
mu=a[:,te]+(d['z'][tr][None,:]-a[:,tr])@B.T
rng=np.random.default_rng(991);pred=mu+rng.normal(size=mu.shape)@np.linalg.cholesky(C).T
q=np.quantile(pred,[.05,.5,.95],axis=0);y=d['z'][te];score=(q[2]-q[0])+20*np.maximum(q[0]-y,0)+20*np.maximum(y-q[2],0)
persist=d['z'].reshape(3,6,4)[:,-2,:].reshape(-1)
records=[]
for j,idx in enumerate(te):
 records.append({'group':int(idx//24),'outcome':int(idx%4),'observed_transformed':float(y[j]),'median_transformed':float(q[1,j]),'lower90_transformed':float(q[0,j]),'upper90_transformed':float(q[2,j]),'covered90':bool(q[0,j]<=y[j]<=q[2,j]),'absolute_error':float(abs(y[j]-q[1,j])),'persistence_error':float(abs(y[j]-persist[j])),'interval_score90':float(score[j])})
out={'coverage90':float(((y>=q[0])&(y<=q[2])).mean()),'mae_transformed':float(np.mean(abs(q[1]-y))),'persistence_mae_transformed':float(np.mean(abs(persist-y))),'records':records,'scope':'Retrospective conditional terminal-wave check. Cohort, weights, and design covariance use final-wave information; not a real-time or independent validation. Errors are on mixed transformed scales, so report each outcome separately.'}
(O/'validation.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
