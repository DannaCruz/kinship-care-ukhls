from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];O=R/'results';data={k:json.load(open(O/k/'resultados.json')) for k in ['parents','friends']}
terms=[('same_sex','Same-sex vs. different-sex partnership',1),('no_linked_partner','No linked vs. different-sex partnership',1),('parent_presence','Parental presence outside household',1),('log_size','Doubling 1 + kin subtotal',np.log(2)),('desc_fraction','Descendant share: +0.10',.1),('entropy','Three-category entropy: +0.10',.1),('transformation','Compositional change: +0.10',.1)]
fig,axs=plt.subplots(1,2,figsize=(11,4.8),sharey=True);fig.subplots_adjust(left=.35,right=.98,top=.88,bottom=.18,wspace=.14)
s=r'\begin{table}[htbp]\centering\caption{Recipient-specific care models: adjusted odds ratios and 95\% credible intervals.}\label{tab:recipients}\begin{tabular}{p{.44\textwidth}p{.24\textwidth}p{.24\textwidth}}\toprule Contrast & Parents/in-laws & Friends/neighbours\\\midrule'+'\n'
for i,(term,label,scale) in enumerate(terms):
 vals=[]
 for ax,k,c in zip(axs,['parents','friends'],['#347896','#C36C39']):
  t=next(t for t in data[k]['primary']['terms'] if t['term']==term);lo,md,hi=np.exp(np.array([t['lower'],t['beta'],t['upper']])*scale);vals.append(f'{md:.2f} [{lo:.2f}, {hi:.2f}]');ax.errorbar(md,6-i,xerr=[[md-lo],[hi-md]],fmt='o',capsize=3,color=c)
 s+=label.replace(' + ',' $+$ ')+' & '+' & '.join(vals)+r'\\'+'\n'
for ax,title in zip(axs,['Parents or parents-in-law','Friends or neighbours']):
 ax.axvline(1,color='gray',ls='--');ax.set_xscale('log');ax.set_xlim(.4,20);ax.set_xticks([.5,1,2,5,10,20],['0.5','1','2','5','10','20']);ax.set_title(title);ax.set_xlabel('Adjusted odds ratio');ax.spines[['top','right']].set_visible(False)
axs[0].set_yticks(range(7),[t[1] for t in terms][::-1]);fig.savefig(R/'figures/recipients.png',dpi=220);fig.savefig(O/'receptores.png',dpi=220);plt.close(fig)
s+=r'\bottomrule\end{tabular}\par\medskip\noindent Both models use 59,645 person-wave observations and all listed indicators, age, recorded sex, wave and zero-composition state flags. Outcomes refer to a relationship reported among the first two recipients, not necessarily all recipients. These are exploratory pointwise intervals, without multiplicity adjustment.\end{table}';(R/'tables/recipients.tex').write_text(s)
s=r'\begin{table}[htbp]\centering\caption{Gaussian-summary recipient-definition and transition sensitivities.}\label{tab:recipients-sensitivity}\begin{tabular}{p{.36\textwidth}p{.25\textwidth}p{.25\textwidth}}\toprule Model and comparison & Parents/in-laws & Friends/neighbours\\\midrule'+'\n'
for spec,label in [('primary','Primary'),('limited_two','At most two recipients'),('first_only','First recipient only'),('without_first_transition','Exclude initial transition')]:
 for term,group in [('same_sex','Same-sex'),('no_linked_partner','No linked partner')]:
  vv=[]
  for k in ['parents','friends']:
   t=next(t for t in data[k][spec]['terms'] if t['term']==term);vv.append(f"{t['odds_ratio']:.2f} [{t['or_lower']:.2f}, {t['or_upper']:.2f}]")
  s+=label+'; '+group+' & '+' & '.join(vv)+r'\\'+'\n'
s+=r'\bottomrule\end{tabular}\par\medskip\noindent Reference: different-sex co-residential partnership. Restricting the number of recipients changes the analysis population; first-only coding changes the outcome.\end{table}';(R/'tables/recipients_sensitivity.tex').write_text(s)
text='''# Modelos por receptor: resultados y alcance

Se ajustaron dos modelos logísticos marginales, con actualización bayesiana normal de los coeficientes y covarianza sandwich por PSU/estrato. Se mantuvieron edad flexible, sexo registrado, ola, configuración de pareja, presencia parental, log(1+subtotal), fracción descendiente, diversidad, transformación y banderas de composición indefinida. No se estimaron nuevos efectos aleatorios ni una posterior Bernoulli por MCMC.

## Población y codificación

59.645 observaciones; 12.002 personas. Denominador: toda la muestra elegible, no solo cuidadores. Quienes no prestan cuidados tienen resultado cero. Entre cuidadores, se requiere número de receptores conocido, primera relación válida y segunda válida cuando corresponda, con códigos 1–6. Se excluyen códigos 97 «otro» y faltantes: 330 observaciones adicionales respecto al modelo de cualquier cuidado, además de sus 35 faltantes originales. Para más de dos receptores, el resultado mide exclusivamente si se reporta el tipo entre los dos registrados; no demuestra ausencia de ese cuidado en receptores posteriores. Los dos resultados pueden coexistir y se modelan por separado.

Resultado padres/suegros: 4.928 eventos persona-ola, 2.398 personas; 32 personas con pareja del mismo sexo presentan eventos. Resultado amigos/vecinos: 1.622 eventos, 1.070 personas; solo 10 personas del grupo con pareja del mismo sexo. No confundir eventos repetidos con tamaño independiente.

## Resultados principales

| Asociación | Padres/suegros OR [95 %] | Amigos/vecinos OR [95 %] |
|---|---:|---:|
'''
for term,label,scale in terms:
 vv=[]
 for k in ['parents','friends']:
  t=next(t for t in data[k]['primary']['terms'] if t['term']==term);v=np.exp(np.array([t['beta'],t['lower'],t['upper']])*scale);vv.append(f'{v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]')
 text+='| '+label+' | '+' | '.join(vv)+' |\n'
text+='''
La comparación sin pareja conviviente enlazada frente a pareja de distinto sexo tiene asociaciones en sentidos opuestos según receptor. No identifica sustitución de familiares por amigos ni un efecto causal de no convivir con pareja. «Sin pareja enlazada» no equivale a soltería. La comparación mismo/distinto sexo sigue siendo imprecisa: no se prueba igualdad.

La asociación muy grande entre presencia parental y cuidado de padres/suegros refleja en parte la disponibilidad de posibles receptores; no es prueba independiente de un mecanismo ni de que el progenitor observado sea el cuidado. El predictor no mide disponibilidad de suegros. Amigos/vecinos no equivale a familia elegida.

Los indicadores no son todos nulos en esta extensión: la fracción descendiente se asocia positivamente con reportar padres/suegros, y la transformación se asocia negativamente con reportar amigos/vecinos, condicionando en las demás variables. Son hallazgos exploratorios contemporáneos, no causales. Sus unidades importan: +0,10 de fracción descendiente corresponde a OR aproximado 1,04; +0,10 de transformación, a OR aproximado 0,95. No se aplicó ajuste por multiplicidad.

## Sensibilidades y diagnóstico

Se ajustaron ambos resultados restringiendo a uno/dos receptores (59.298 observaciones), usando solo el primer receptor y excluyendo la transición inicial. La imprecisión de la comparación mismo/distinto sexo y los sentidos de la comparación sin pareja enlazada se mantienen. Se calculó también una sensibilidad a priors dos veces más amplios. Todas las matrices tienen rango completo y covarianzas positivas, con gradientes de optimización por debajo de 1e-4. Esto no valida la aproximación normal para las 10 personas del subgrupo pequeño, ni elimina selección por observación completa, confusión o errores de medida. No se completó un bootstrap de reajustes ni validación predictiva.

La asociación de presencia parental con amigos/vecinos es menos robusta: al excluir la primera transición su intervalo incluye OR=1. No usarla como resultado principal.

## Aporte a la convocatoria

El eje pasa de «quién cuida más» a «hacia qué relaciones se dirige el cuidado registrado», conectado con estructura familiar y diferencias entre configuraciones de pareja. Responde principalmente a la pregunta 3 y aporta evidencia para la 4, sin afirmar identificación de parentesco ficticio o familias elegidas. La pregunta 7 recibe un aporte complementario de operacionalización; no se ha demostrado innovación metodológica.

## Reproducibilidad

`ajustar_receptores.py` acepta --recipient parents/friends, --cohort (la base enlazada por revisar.py), --design (design_frame.pkl), --output y --scratch. Los JSON incluyen todos los coeficientes y especificaciones, sin microdatos. La extracción está en el paquete del manuscrito. La actualización conserva el modelo de cualquier cuidado como contexto y no reemplaza los resultados antiguos sin documentarlo.
'''
(O/'RESULTADOS_RECEPTORES.md').write_text(text)
