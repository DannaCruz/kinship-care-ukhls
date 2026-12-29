"""Regenerate primary-response tables and figures from aggregate results."""
from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];B=R.parent/'bernoulli/results';F=R/'figures';T=R/'tables'
def read(p):return json.loads(p.read_text())
def term(rows,n):return next(t for t in rows if t['term']==n)
def fmt(q):return f'{q[1]:.2f} [{q[0]:.2f}, {q[2]:.2f}]'
new={r:read(B/r/'default/results.json') for r in ['parents','friends']}
old={r:read(B/'previous'/f'{r}.json') for r in new}
boot={r:read(B/r/'default/bootstrap_map.json') for r in new}
priors={r:read(B/r/'default/prior_sensitivity.json') for r in new}
head=r'\begin{table}[htbp]\centering\caption{Selected recipient-model associations from design-adjusted Bernoulli samples.}\label{tab:primaryrecipients}\begin{tabular}{p{.48\textwidth}rr}\toprule Contrast & Parents/in-laws & Friends/neighbours\\\midrule'+'\n'
terms=[('same_sex','Same-sex vs. different-sex partnership',1),('no_linked_partner','No linked partner vs. different-sex',1),('parent_presence','Parental presence outside household',1),('log_size','Doubling $1+S$',np.log(2)),('desc_fraction','Descendant share: +0.10',.1),('entropy','Three-category entropy: +0.10',.1),('transformation','Compositional change: +0.10',.1)]
for n,label,scale in terms:
 q=[np.exp(np.array(term(new[r]['adjusted'],n)['beta_quantiles'])*scale) for r in new]
 head+=label+' & '+' & '.join(map(fmt,q))+r'\\'+'\n'
head+=r'\bottomrule\end{tabular}\par\medskip\noindent Odds ratios and equal-tail 95\% design-adjusted intervals. Both models use 59,645 observations and include all listed indicators, age, recorded sex, wave and zero-domain flags. Outcomes refer to recorded relationships among the first two recipients. Intervals are exploratory and pointwise.\end{table}'
(T/'primary_recipients.tex').write_text(head)
s=r'\begin{table}[htbp]\centering\caption{Partnership contrasts under the two estimation procedures.}\label{tab:methodcomparison}\begin{tabular}{p{.42\textwidth}rr}\toprule Outcome and contrast & Gaussian summary & Bernoulli with design\\\midrule'+'\n'
for r in new:
 for n,l in [('same_sex','same-sex'),('no_linked_partner','no linked partner')]:
  o=term(old[r]['terms'],n);oq=[o['or_lower'],o['odds_ratio'],o['or_upper']];q=term(new[r]['adjusted'],n)['or_quantiles']
  s+=('Parents/in-laws' if r=='parents' else 'Friends/neighbours')+'; '+l+' & '+fmt(oq)+' & '+fmt(q)+r'\\'+'\n'
s+=r'\bottomrule\end{tabular}\par\medskip\noindent Reference: different-sex co-residential partnership. Entries are OR medians and 95\% intervals. The first procedure applies priors to a design-normal coefficient summary; the second applies priors to the weighted Bernoulli likelihood before adjusting draws for design.\end{table}';(T/'method_comparison.tex').write_text(s)
s=r'\begin{table}[htbp]\centering\caption{Diagnostics for recipient-specific Bernoulli models.}\label{tab:nutsdiagnostics}\begin{tabular}{lrr}\toprule Diagnostic & Parents/in-laws & Friends/neighbours\\\midrule'+'\n'
for key,l in [('max_rhat',r'Maximum raw $\widehat R$'),('adjusted_max_rhat',r'Maximum adjusted $\widehat R$'),('min_ess_bulk','Minimum raw bulk ESS'),('min_ess_tail','Minimum raw tail ESS'),('adjusted_min_ess_bulk','Minimum adjusted bulk ESS'),('adjusted_min_ess_tail','Minimum adjusted tail ESS'),('divergences','Divergent transitions'),('max_tree_depth','Maximum tree depth')]:
 vals=[new[r]['diagnostics'][key] for r in new];s+=l+' & '+' & '.join(f'{v:.4f}' if 'rhat' in key else f'{v:.0f}' for v in vals)+r'\\'+'\n'
s+=r'\bottomrule\end{tabular}\par\medskip\noindent Four chains with 1,500 retained draws each. ESS can exceed the number of retained draws because of negative autocorrelation. Numerical diagnostics are not coverage tests.\end{table}';(T/'nuts_diagnostics.tex').write_text(s)
s=r'\begin{table}[htbp]\centering\caption{Same-sex partnership contrast under alternative partnership priors.}\label{tab:nutspriors}\begin{tabular}{lrrr}\toprule Outcome & Prior SD & Adjusted OR [95\% interval] & Weight ESS\\\midrule'+'\n'
for r in new:
 for sc in priors[r]['scenarios']:
  s+=('Parents/in-laws' if r=='parents' else 'Friends/neighbours')+f" & {sc['group_prior_sd']:g} & {fmt(term(sc['terms'],'same_sex')['or_quantiles'])} & {sc['weight_ess']:.0f}"+r'\\'+'\n'
s+=r'\bottomrule\end{tabular}\par\medskip\noindent Priors are centred on zero on the log-odds scale. Only the two partnership coefficients change; other priors are fixed. Weight ESS concerns importance overlap rather than MCMC precision.\end{table}';(T/'nuts_priors.tex').write_text(s)
s=r'\begin{table}[htbp]\centering\caption{Penalised-mode design bootstrap and event-PSU influence checks.}\label{tab:regularizedbootstrap}\begin{tabular}{p{.40\textwidth}rr}\toprule Outcome and contrast & Bootstrap OR interval & Deletion OR range\\\midrule'+'\n'
for r in new:
 for n,l in [('same_sex','same-sex'),('no_linked_partner','no linked partner')]:
  q=term(boot[r]['terms'],n)['percentile_or'];lo=min(x[n] for x in boot[r]['leave_event_psu_out']);hi=max(x[n] for x in boot[r]['leave_event_psu_out'])
  s+=('Parents/in-laws' if r=='parents' else 'Friends/neighbours')+'; '+l+f' & [{q[0]:.2f}, {q[2]:.2f}] & [{lo:.3f}, {hi:.3f}]'+r'\\'+'\n'
s+=r'\bottomrule\end{tabular}\par\medskip\noindent Percentile intervals from 1,000 design-bootstrap mode refits per outcome. Deletion ranges remove each event-containing PSU in turn. These are sampling-sensitivity summaries, not posterior intervals.\end{table}';(T/'regularized_bootstrap.tex').write_text(s)
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(1,2,figsize=(10,4.5),sharey=True);fig.subplots_adjust(left=.28,right=.98,bottom=.19,top=.88,wspace=.14)
for ax,r,title in zip(axs,new,['Parents or parents-in-law','Friends or neighbours']):
 for i,(g,c) in enumerate(zip(['different_sex','same_sex','no_linked_partner'],['#347896','#C36C39','#677C67'])):
  q=np.array(new[r]['standardized_wave13'][g])*100;ax.errorbar(q[1],2-i,xerr=[[q[1]-q[0]],[q[2]-q[1]]],fmt='o',capsize=4,color=c)
 ax.set_title(title);ax.set_xlabel('Adjusted probability (%)');ax.set_ylim(-.6,2.6);ax.set_xlim(0,11 if r=='parents' else 4);ax.grid(axis='x',alpha=.15)
axs[0].set_yticks([2,1,0],['Different-sex partnership','Same-sex partnership','No linked co-residential\npartner']);fig.savefig(F/'primary_probabilities.png',dpi=320);plt.close(fig)
