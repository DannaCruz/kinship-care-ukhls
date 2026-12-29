"""Generate comparison artifacts from saved aggregate outputs."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text())
def term(rows,name):return next(r for r in rows if r['term']==name)
def fmt(q):return f'{q[1]:.2f} [{q[0]:.2f}, {q[2]:.2f}]'
rows=[];comparison={};priorrows=[];diagnosticrows=[];bootrows=[]
for recipient in ['parents','friends']:
    new=read(R/f'results/{recipient}/default/results.json')
    old=read(R/f'results/previous/{recipient}.json')
    boot=read(R/f'results/{recipient}/default/bootstrap_map.json')
    sens=read(R/f'results/{recipient}/default/prior_sensitivity.json')
    comparison[recipient]={'new':new,'previous':old,'bootstrap_map':boot,'prior_sensitivity':sens}
    for name in ['same_sex','no_linked_partner']:
        o=term(old['terms'],name);oq=[o['or_lower'],o['odds_ratio'],o['or_upper']]
        raw=term(new['raw'],name)['or_quantiles'];adj=term(new['adjusted'],name)['or_quantiles']
        rows.append((recipient,name,oq,raw,adj))
        bt=term(boot['terms'],name);loo=[item[name] for item in boot['leave_event_psu_out']]
        bootrows.append((recipient,name,bt['percentile_or'],min(loo),max(loo)))
    for sc in sens['scenarios']:
        priorrows.append((recipient,sc['group_prior_sd'],term(sc['terms'],'same_sex')['or_quantiles'],sc['pareto_k'],sc['weight_ess']))
    dg=new['diagnostics'];diagnosticrows.append((recipient,dg))
fig,ax=plt.subplots(figsize=(9.5,5.0));fig.subplots_adjust(left=.36,bottom=.25,right=.97,top=.92)
fig.suptitle('Comparación de estimaciones e intervalos del 95 %',fontsize=13,y=.99)
colors=['#537584','#AAA69D','#C16B34'];labels=['Anterior: aproximación normal','Bernoulli NUTS, sin corregir diseño','Bernoulli NUTS, corregido por diseño']
for i,(r,n,oq,raw,adj) in enumerate(rows):
    for k,q in enumerate([oq,raw,adj]):
        ax.errorbar(q[1],3-i+(1-k)*.20,xerr=[[q[1]-q[0]],[q[2]-q[1]]],fmt=['o','^','s'][k],color=colors[k],capsize=3,label=labels[k] if i==0 else None)
ax.set_yticks(range(4),['Padres/suegros: mismo sexo','Padres/suegros: sin pareja enlazada','Amigos/vecinos: mismo sexo','Amigos/vecinos: sin pareja enlazada'][::-1]);ax.set_xscale('log');ax.minorticks_off();ax.set_xticks([.4,.7,1,1.5,2,2.5],['0,4','0,7','1','1,5','2','2,5']);ax.axvline(1,color='gray',ls='--');ax.set_xlabel('Odds ratio; referencia: pareja de distinto sexo');ax.spines[['top','right']].set_visible(False);fig.legend(loc='lower center',fontsize=9);fig.savefig(R/'figures/comparacion.png',dpi=220);plt.close(fig)

lines=['# Comparación del modelo de cuidados sobre las respuestas','',
'Se ajustaron dos pseudoposteriores Bernoulli ponderadas mediante NUTS, una por receptor. Se mantiene la misma cohorte de 59.645 observaciones y 12.002 personas y los mismos indicadores. La corrección por estratos y PSU incorpora la dependencia de las entrevistas repetidas. No se ha ajustado un modelo de efectos aleatorios individuales ni una posterior generativa completa del muestreo.','',
'## Estimaciones de asociación','',
'Intervalos del 95 %. La columna sin corrección se muestra para explicar el impacto del diseño; no debe usarse sola para inferencia poblacional. Los intervalos corregidos se obtienen de muestras transformadas y conservan un fundamento asintótico.','',
'| Resultado y comparación | Anterior | Bernoulli sin corrección | Bernoulli con diseño |','|---|---:|---:|---:|']
for r,n,oq,raw,adj in rows:
    label=('Padres/suegros' if r=='parents' else 'Amigos/vecinos')+'; '+('mismo sexo' if n=='same_sex' else 'sin pareja enlazada')
    lines.append(f'| {label} | {fmt(oq)} | {fmt(raw)} | {fmt(adj)} |')
lines+=['','**Resultado central:** los contrastes de parejas del mismo sexo siguen incluyendo OR=1 con ambos procedimientos. El contraste sin pareja enlazada conserva menores odds de cuidados parentales y mayores odds de cuidados a amigos/vecinos. La sensibilidad a los tres priors no cambia estas conclusiones. El nuevo modelo representa directamente las respuestas, pero no convierte la imprecisión en evidencia de igualdad ni de diferencia.','','Referencia: pareja conviviente de distinto sexo. OR no es razón de probabilidades ni efecto causal. La categoría sin pareja enlazada no identifica necesariamente personas solteras.','',
'## Diagnósticos de muestreo','',
'Cada modelo utiliza cuatro cadenas, 1.500 iteraciones de adaptación y 1.500 muestras retenidas por cadena.','',
'| Receptor | R-hat máximo crudo / corregido | ESS mínimo cuerpo / cola, crudo | ESS mínimo cuerpo / cola, corregido | Divergencias | BFMI mínimo |','|---|---:|---:|---:|---:|---:|']
for r,d in diagnosticrows:
    lines.append(f"| {r} | {d['max_rhat']:.4f} / {d['adjusted_max_rhat']:.4f} | {d['min_ess_bulk']:.0f} / {d['min_ess_tail']:.0f} | {d['adjusted_min_ess_bulk']:.0f} / {d['adjusted_min_ess_tail']:.0f} | {d['divergences']} | {min(d['bfmi']):.2f} |")
lines+=['','La convergencia computacional no demuestra validez del modelo, cobertura del grupo pequeño ni ausencia de sesgo de selección.','',
'## Sensibilidad al prior del grupo pequeño','',
'Se cambian únicamente los priors de los dos coeficientes de pareja. Se usan razones exactas de densidad para reponderar las cadenas y se recalcula la corrección del diseño; no son seis ajustes MCMC independientes.','',
'| Receptor | Desviación previa | OR mismo sexo, con diseño | Pareto k | ESS de pesos |','|---|---:|---:|---:|---:|']
for r,sd,q,k,ess in priorrows:lines.append(f"| {r} | {sd:g} | {fmt(q)} | {'—' if k is None else f'{k:.3f}'} | {ess:.0f} |")
lines+=['','El ESS de pesos evalúa solapamiento entre priors y no reemplaza el ESS de MCMC.','',
'## Remuestreo e influencia','',
'Se reajustó la moda penalizada en 1.000 réplicas de diseño por resultado. Estos intervalos percentiles describen sensibilidad de muestreo del estimador; no son intervalos creíbles.','',
'| Receptor y contraste | Mediana e intervalo bootstrap de la moda | Rango OR al retirar una PSU con eventos |','|---|---:|---:|']
for r,n,q,lo,hi in bootrows:lines.append(f'| {r}; {n} | {fmt(q)} | {lo:.2f}–{hi:.2f} |')
for r in ['parents','friends']:
    b=comparison[r]['bootstrap_map'];lines.append(f"\n{r}: {b['successful']}/{b['replicates']} reajustes convergentes; {b['zero_event_replicates']} réplicas sin eventos del grupo pequeño, conservadas en el análisis con la regularización.")
lines+=['','## Alcance','',
'El uso directo de Bernoulli evita sustituir de entrada la verosimilitud por una normal. Los priors propios permiten estimaciones finitas en réplicas sin eventos del grupo pequeño. Sin embargo, la corrección del diseño sigue siendo asintótica; no puede eliminar toda la incertidumbre por escasez de casos. Los resultados de la simulación de cobertura de la versión anterior NO validan automáticamente este nuevo procedimiento.','',
'Se conserva la clasificación por sexo registrado de parejas convivientes: no identifica todas las personas LGBTQ+, ni familias elegidas. No se modifican las restricciones de la cohorte completa, los primeros dos receptores registrados, ni los cuidados fuera del hogar. La ampliación bayesiana no aporta evidencia causal ni demuestra equivalencia entre grupos.','',
'Fuente del ajuste de diseño: Williams y Savitsky (2021), https://doi.org/10.1111/insr.12376. Detalles de implementación y comprobaciones: METODO_Y_COMPROBACIONES.md.']
(R/'COMPARACION.md').write_text('\n'.join(lines)+'\n')
(R/'results/comparison.json').write_text(json.dumps({'rows':[dict(recipient=r,term=n,old=o,raw=b,adjusted=c) for r,n,o,b,c in rows]},indent=2))

# Standalone English LaTeX addendum for the existing Overleaf workflow.
tex=r'''\documentclass[12pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage[T1]{fontenc}\usepackage{lmodern,amsmath,booktabs,graphicx,hyperref}
\begin{document}
\title{Direct Bernoulli modelling of recipient-specific care: comparison with the Gaussian-summary analysis}
\author{}\date{}\maketitle
\section{Scope and model}
This supplement compares two inferential procedures on the same 59,645 person-wave observations from 12,002 people. Two outcomes are analysed separately: reporting care to a parent or parent-in-law and reporting care to a friend or neighbour among the first two non-residential recipients. Covariates, outcome eligibility, longitudinal weights and partnership definitions are unchanged.

For each outcome, the working mean is $p_{it}=\operatorname{logit}^{-1}(X_{it}\beta)$ and the weighted pseudo-posterior is
\[
 \pi_w(\beta\mid y)\propto\pi(\beta)\prod_{it}
 \{p_{it}^{y_{it}}(1-p_{it})^{1-y_{it}}\}^{\widetilde w_{it}},
 \qquad \sum_{it}\widetilde w_{it}=n.
\]
The priors match the earlier analysis on the original coefficient scales. The intercept has prior $N(\operatorname{logit}(.12),2^2)$, age-basis coefficients $N(0,2.5^2)$ and other coefficients $N(0,1.5^2)$. Four NUTS chains each use 1,500 warm-up iterations and 1,500 retained draws. Whitening changes computation, not the priors.

The Bernoulli product is a working likelihood, not a claim of independent repeated interviews. The model retains the earlier marginal interpretation and does not add person-specific random effects. At the raw posterior mean, we compute likelihood information $H$ and the stratified PSU score covariance $J$, including zero-contribution PSUs and the within-stratum finite-sample factor. All interviews of a person remain in one PSU. With $V=H^{-1}JH^{-1}$, upper triangular roots satisfy $R_1'R_1=V$ and $R_2'R_2=H^{-1}$. Row draws are adjusted as
\[
 \beta^{a(s)}=(\beta^{(s)}-\bar\beta)R_2^{-1}R_1+\bar\beta.
\]
This follows the scale-and-shape adjustment of Williams and Savitsky (2021), with analytic stratified-PSU score covariance. The correction remains asymptotic. Adjusted samples are not an exact generative posterior for selection and response, and their empirical covariance need not equal $V$ exactly under finite prior information and non-normality. Unlike the previous Gaussian-summary procedure, the prior acts before design adjustment. The two approaches are not algebraically equivalent.
\section{Comparison}
\begin{table}[ht]\centering\small
\begin{tabular}{llccc}\toprule
Outcome & Contrast & Previous & Raw NUTS & Adjusted NUTS\\\midrule
'''
for r,n,o,b,c in rows:
    label='Parents/in-laws' if r=='parents' else 'Friends/neighbours';name='Same-sex' if n=='same_sex' else 'No linked partner'
    tex+=f'{label} & {name} & {fmt(o)} & {fmt(b)} & {fmt(c)}'+r'\\'+'\n'
tex+=r'''\bottomrule\end{tabular}
\caption{Odds ratios and 95\% intervals. Reference: different-sex co-residential partnership. Raw NUTS intervals do not correct for complex-design dependence. Adjusted NUTS intervals use the transformed samples.}\end{table}
Both same-sex partnership contrasts retain intervals spanning one. The no-linked-partner category retains lower odds of parental/in-law care and higher odds of friend/neighbour care. Thus direct Bernoulli modelling does not alter the substantive uncertainty about the small group.
\section{Diagnostics and prior sensitivity}
'''
for r,d in diagnosticrows:
    tex+=f"For {r}, the maximum raw/adjusted $\\widehat R$ was {d['max_rhat']:.4f}/{d['adjusted_max_rhat']:.4f}; minimum raw bulk/tail ESS was {d['min_ess_bulk']:.0f}/{d['min_ess_tail']:.0f}, with {d['divergences']} divergences. Minimum adjusted bulk/tail ESS was {d['adjusted_min_ess_bulk']:.0f}/{d['adjusted_min_ess_tail']:.0f}.\n\n"
tex+=r'''Partnership-prior standard deviations of 0.5, 1.5 and 3 are examined through exact prior-density importance ratios on raw NUTS samples, recomputing the design adjustment. Importance-weight effective sample sizes describe overlap, not MCMC precision.
\begin{table}[ht]\centering
\begin{tabular}{lrrr}\toprule Outcome & Prior SD & Same-sex OR, adjusted & Weight ESS\\\midrule
'''
for r,sd,q,k,ess in priorrows:tex+=f'{r} & {sd:g} & {fmt(q)} & {ess:.0f}'+r'\\'+'\n'
tex+=r'''\bottomrule\end{tabular}\caption{Sensitivity to priors on the two partnership coefficients.}\end{table}
\section{Design resampling and limitations}
One thousand stratified Rao--Wu bootstrap refits per outcome examine the penalised mode. Each replicate preserves whole PSUs and renormalises weights. These percentile intervals describe sampling sensitivity of a regularised estimator, not posterior intervals or demonstrated coverage.
\begin{table}[ht]\centering\small
\begin{tabular}{llcc}\toprule Outcome & Contrast & Bootstrap mode OR & Event-PSU deletion range\\\midrule
'''
for r,n,q,lo,hi in bootrows:
    name='Same-sex' if n=='same_sex' else 'No linked partner'
    tex+=f'{r} & {name} & {fmt(q)} & {lo:.2f}--{hi:.2f}'+r'\\'+'\n'
tex+=r'''\bottomrule\end{tabular}\caption{Additional sensitivity checks. Deletion ranges concern refitted modes, not credible intervals.}\end{table}
Proper priors keep penalised estimates finite even in a replicate without subgroup target events. They do not increase the number of observed caregivers. The small-group comparison rests on 32 distinct same-sex-partnered people with parent/in-law events and ten with friend/neighbour events. A covariance correction cannot guarantee small-sample coverage. The previous procedure's coverage simulations do not validate the new procedure automatically. No out-of-sample prediction or generative longitudinal calibration is claimed.

Balanced-cohort selection, recipient missingness and the two-recipient reporting limit remain. Partners' recorded sex does not measure all LGBTQ+ identities or chosen family. Associations do not establish causal effects, care substitution or subgroup equivalence.
\paragraph{Methodological reference.} Williams, M. R., and Savitsky, T. D. (2021). Uncertainty Estimation for Pseudo-Bayesian Inference Under Complex Sampling. \emph{International Statistical Review} 89(1):72--107. \url{https://doi.org/10.1111/insr.12376}.
\end{document}
'''
(R/'comparacion_overleaf.tex').write_text(tex)
