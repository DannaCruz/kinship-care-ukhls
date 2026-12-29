from pathlib import Path
import json,numpy as np,arviz as az
from scipy.special import expit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path.cwd();W=R/'work';O=R/'results'
a=json.loads((O/'design_audit.json').read_text());d=np.load(W/'aggregates.npz');fit=az.from_netcdf(W/'main.nc')
def vals(f,v):return f.posterior[v].stack(sample=('chain','draw')).transpose('sample',...).values
means=vals(fit,'mean');theta=vals(fit,'transformed');rng=np.random.default_rng(6621)
summary=[];contr=[]
for gi,g in enumerate(a['groups']):
 for ti,w in enumerate(a['waves']):
  for k,y in enumerate(a['outcomes']):
   q=np.quantile(means[:,gi,ti,k],[.025,.5,.975]);summary.append(dict(group=g,wave=w,outcome=y,lower=float(q[0]),median=float(q[1]),upper=float(q[2])))
for ti,w in enumerate(a['waves']):
 for k,y in enumerate(a['outcomes']):
  diff=means[:,1,ti,k]-means[:,0,ti,k];q=np.quantile(diff,[.025,.5,.975]);contr.append(dict(wave=w,outcome=y,lower=float(q[0]),median=float(q[1]),upper=float(q[2]),probability_positive=float((diff>0).mean())))
# Posterior predictive discrepancy on transformed survey estimates; full covariance retained.
ix=rng.choice(len(theta),min(2000,len(theta)),replace=False);tf=theta[ix].reshape(len(ix),72);L=np.linalg.cholesky(d['cov']);rep=tf+rng.normal(size=tf.shape)@L.T
obs=d['z'];lo,hi=np.quantile(rep,[.025,.975],axis=0)
res=np.linalg.solve(L,(obs[None,:]-tf).T).T;dr=(res**2).sum(axis=1);sim=np.linalg.solve(L,(rep-tf).T).T;ds=(sim**2).sum(axis=1)
checks={'in_sample_95_predictive_coverage':float(((obs>=lo)&(obs<=hi)).mean()),'posterior_predictive_mahalanobis_p':float((ds>=dr).mean()),'note':'In-sample posterior predictive checks, not out-of-sample calibration.'}
if 'A' in fit.posterior:
 aa=vals(fit,'A');rho=np.max(np.abs(np.linalg.eigvals(aa)),axis=1);checks['rho_median']=float(np.median(rho));checks['rho_max']=float(rho.max())
prior=az.from_netcdf(W/'main_prior.nc').prior['mean'].values
checks['prior_predictive_mean_quantiles']=np.quantile(prior,[.025,.5,.975],axis=(0,1,2,3)).tolist()
(O/'posterior_summaries.json').write_text(json.dumps(summary,indent=2));(O/'contrasts_same_minus_different.json').write_text(json.dumps(contr,indent=2));(O/'predictive_checks.json').write_text(json.dumps(checks,indent=2))
fig,axs=plt.subplots(2,2,figsize=(10,7));colors=['#3b6e8f','#c45d36','#6b7960'];names=['Pareja de distinto sexo','Pareja del mismo sexo','Sin pareja conviviente enlazada'];titles=['Presencia parental fuera del hogar','Hermanos fuera del hogar','Hijos fuera del hogar','Nietos fuera del hogar']
for k,ax in enumerate(axs.ravel()):
 for gi in range(3):
  q=np.quantile(means[:,gi,:,k],[.025,.5,.975],axis=0);ax.plot(a['waves'],q[1],color=colors[gi],label=names[gi]);ax.fill_between(a['waves'],q[0],q[2],alpha=.15,color=colors[gi]);ax.scatter(a['waves'],d['mean'][gi,:,k],color=colors[gi],s=12)
 ax.set_title(titles[k],fontsize=10);ax.set_xticks(a['waves']);ax.set_xlabel('Ola');ax.set_ylabel('Proporción' if k==0 else 'Número medio');ax.spines[['top','right']].set_visible(False)
handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,fontsize=8);fig.suptitle('Parentesco no conviviente: modelo bayesiano agregado',fontsize=13);fig.tight_layout(rect=[0,.06,1,.96]);fig.savefig(O/'trayectorias.png',dpi=180);plt.close(fig)
print(json.dumps(checks,indent=2));print('Final-wave contrasts:',contr[-4:])
