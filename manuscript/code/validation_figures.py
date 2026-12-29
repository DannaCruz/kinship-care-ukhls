from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];V=R/'results/validation';rows=[]
for k in ['parents','friends']:
 r=json.load(open(V/k/'validation.json'));bay=json.load(open(R/'results'/k/'resultados.json'))['primary'];sim=json.load(open(V/k/'simulation.json'))
 for term in ['same_sex','no_linked_partner']:
  c=next(c for c in r['coefficients'] if c['term']==term);b=next(c for c in bay['terms'] if c['term']==term);q=r['same_sex_boundary_inclusive_percentile_or'] if term=='same_sex' else c['percentile_or'];rows.append((k,term,c,b,q))
fig,ax=plt.subplots(figsize=(9,4.8));fig.subplots_adjust(left=.40,right=.96,top=.93,bottom=.24)
for i,(k,t,c,b,q) in enumerate(rows):
 y=3-i;ax.errorbar(b['odds_ratio'],y+.12,xerr=[[b['odds_ratio']-b['or_lower']],[b['or_upper']-b['odds_ratio']]],fmt='o',color='#347896',capsize=3,label='Gaussian Bayesian 95% CrI' if i==0 else None)
 ax.errorbar(q[1],y-.12,xerr=[[q[1]-q[0]],[q[2]-q[1]]],fmt='s',color='#C36C39',capsize=3,label='Design bootstrap 95% percentile CI' if i==0 else None)
ax.set_yticks(range(4),['Parents/in-laws: same-sex','Parents/in-laws: no linked partner','Friends/neighbours: same-sex','Friends/neighbours: no linked partner'][::-1]);ax.set_xscale('log');ax.minorticks_off();ax.set_xticks([.4,.7,1,1.5,2,2.5],['0.4','0.7','1','1.5','2','2.5']);ax.axvline(1,color='gray',ls='--');ax.set_xlabel('Odds ratio; reference: different-sex partnership');ax.spines[['top','right']].set_visible(False);fig.legend(loc='lower center',ncol=1,fontsize=10);fig.savefig(R/'figures/validation.png',dpi=220);plt.close(fig)
s=r'\begin{table}[htbp]\centering\caption{Bayesian and design-bootstrap intervals for partnership contrasts.}\label{tab:validation}\begin{tabular}{p{.39\textwidth}p{.25\textwidth}p{.24\textwidth}}\toprule Outcome and contrast & Bayesian OR [95\% CrI] & Bootstrap 95\% CI\\\midrule'+'\n'
for k,t,c,b,q in rows:
 label=('Parents/in-laws' if k=='parents' else 'Friends/neighbours')+('; same-sex' if t=='same_sex' else '; no linked partner');s+=f"{label} & {b['odds_ratio']:.2f} [{b['or_lower']:.2f}, {b['or_upper']:.2f}] & [{q[0]:.2f}, {q[2]:.2f}]"+r'\\'+'\n'
s+=r'\bottomrule\end{tabular}\par\medskip\noindent Reference: different-sex partnership. The 1,000-replicate bootstrap intervals concern the unpenalised estimator and are not posterior credible intervals. One friend/neighbour replicate had no target events in the same-sex subgroup; its boundary OR was represented as zero when calculating quantiles.\end{table}';(R/'tables/validation.tex').write_text(s)
s=r'\begin{table}[htbp]\centering\caption{Illustrative coverage stress test for nominal 95\% posterior intervals.}\label{tab:simulation}\begin{tabular}{lrrr}\toprule Outcome & True same-sex OR & Same-sex coverage & No-linked coverage\\\midrule'+'\n'
for k in ['parents','friends']:
 for sc in json.load(open(V/k/'simulation.json'))['scenarios']:
  s+=f"{k.capitalize()} & {sc['true_same_sex_or']:.1f} & {100*sc['terms']['same_sex']['coverage_successful']:.1f}\\% & {100*sc['terms']['no_linked_partner']['coverage_successful']:.1f}\\%"+r'\\'+'\n'
s+=r'\bottomrule\end{tabular}\par\medskip\noindent Each cell uses 200 simulations with fixed observed covariates and design variables. Monte Carlo standard errors for coverage are about 1.4--1.9 percentage points. Chosen latent dependence parameters are not estimates from the data; results do not establish real-world coverage.\end{table}';(R/'tables/simulation.tex').write_text(s)
