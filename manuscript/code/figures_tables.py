from pathlib import Path
import json,numpy as np,argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];ap=argparse.ArgumentParser();ap.add_argument('--results',default=str(R/'results'));ap.add_argument('--output',default=str(R));args=ap.parse_args();S=Path(args.results);O=Path(args.output);O.mkdir(parents=True,exist_ok=True);F=O/'figures';T=O/'tables';F.mkdir(exist_ok=True);T.mkdir(exist_ok=True)
r=json.load(open(S/'cuidados/resultados.json' if (S/'cuidados/resultados.json').exists() else S/'resultados.json'));kin=json.load(open(S/'posterior_summaries.json'));ind=json.load(open(S/'estimaciones.json'))
groups=['different_sex','same_sex','no_linked_partner'];labels=['Different-sex partnership','Same-sex partnership','No linked co-residential partner'];colors=['#347896','#C36C39','#677C67'];waves=[3,5,7,9,11,13]
plt.rcParams.update({'font.size':11,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(2,2,figsize=(9,7))
for ax,k,title in zip(axs.ravel(),['parent_presence','siblings','children','grandchildren'],['Parental presence','Siblings','Children','Grandchildren']):
 for g,l,c in zip(groups,labels,colors):
  rr=[next(x for x in kin if x['group']==g and x['wave']==w and x['outcome']==k) for w in waves];md=[x['median'] for x in rr];lo=[x['lower'] for x in rr];hi=[x['upper'] for x in rr];ax.plot(waves,md,label=l,color=c);ax.fill_between(waves,lo,hi,alpha=.16,color=c)
 ax.set_title(title);ax.set_xticks(waves);ax.set_xlabel('Survey wave');ax.set_ylabel('Probability' if k=='parent_presence' else 'Mean count')
h,l=axs[0,0].get_legend_handles_labels();fig.legend(h,l,loc='lower center',ncol=1,fontsize=10);fig.tight_layout(rect=[0,.12,1,1]);fig.savefig(F/'kinship.png',dpi=320);plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4));fig.subplots_adjust(left=.37,right=.97,top=.96,bottom=.2)
for i,(g,l,c) in enumerate(zip(groups,labels,colors)):
 q=r['primary']['standardized_wave13'][g];lo,md,hi=np.array([q[k] for k in ['lower','median','upper']])*100;ax.errorbar(md,2-i,xerr=[[md-lo],[hi-md]],fmt='o',capsize=4,color=c,lw=2)
ax.set_yticks([2,1,0],['Different-sex partnership','Same-sex partnership','No linked co-residential\npartner']);ax.set_ylim(-.6,2.6);ax.set_xlim(0,20);ax.set_xlabel('Adjusted probability of care provision (%)');ax.grid(axis='x',alpha=.15);fig.savefig(F/'care.png',dpi=320);plt.close(fig)
def fmt(q,scale=1):return f"{q['median']*scale:.2f} [{q['lower']*scale:.2f}, {q['upper']*scale:.2f}]"
s=r'\begin{table}[htbp]\centering\caption{Non-residential kinship at wave 13: posterior medians and 95\% credible intervals.}\label{tab:kin}\setlength{\tabcolsep}{4pt}'+'\n'+r'\begin{tabular}{p{.25\textwidth}p{.22\textwidth}p{.22\textwidth}p{.22\textwidth}}\toprule Indicator & Different-sex & Same-sex & No linked partner\\\midrule'+'\n'
for k,label in [('parent_presence','Parental presence'),('siblings','Siblings'),('children','Children'),('grandchildren','Grandchildren')]:
 vals=[fmt(next(x for x in kin if x['outcome']==k and x['group']==g and x['wave']==13)) for g in groups];s+=label+' & '+' & '.join(vals)+r'\\'+'\n'
for k,label in [('subtotal_hermanos_hijos_nietos','Three-category subtotal'),('fraccion_horizontal','Sibling share'),('diversidad_tres_categorias','Three-category entropy')]:
 vals=[fmt(next(x for x in ind if x['indicator']==k and x['group']==g and x['wave']==13)) for g in groups];s+=label+' & '+' & '.join(vals)+r'\\'+'\n'
s+=r'\bottomrule\end{tabular}\par\medskip\noindent Parental presence and sibling share are proportions. The subtotal excludes parents and co-resident relatives. Groups are defined by linked partners\textquotesingle{} recorded sex.\end{table}'
(T/'kin.tex').write_text(s)
terms={x['term']:x for x in r['primary']['terms']};s=r'\begin{table}[htbp]\centering\caption{Gaussian-summary any-care benchmark: adjusted associations.}\label{tab:care}\begin{tabular}{p{.60\textwidth}rr}\toprule Contrast & OR & 95\% CrI\\\midrule'+'\n'
for k,label,scale in [('same_sex','Same-sex vs. different-sex partnership',1),('no_linked_partner','No linked partner vs. different-sex',1),('parent_presence','Non-residential parental presence',1),('log_size','Doubling $1+S$',np.log(2)),('desc_fraction','Descendant share: +0.10',.1),('entropy','Three-category entropy: +0.10',.1),('transformation','Compositional change: +0.10',.1)]:
 q=terms[k];lo,md,hi=np.exp(np.array([q['lower'],q['beta'],q['upper']])*scale);s+=f'{label} & {md:.2f} & [{lo:.2f}, {hi:.2f}]'+r'\\'+'\n'
s+=r'\bottomrule\end{tabular}\par\medskip\noindent OR: odds ratio; CrI: credible interval under the Gaussian design-summary approximation. Ratios are not causal effects or probability ratios.\end{table}';(T/'care.tex').write_text(s)
s=r'\begin{table}[htbp]\centering\caption{Gaussian-summary any-care sensitivity specifications.}\label{tab:sensitivity}\begin{tabular}{p{.60\textwidth}rr}\toprule Specification & OR & 95\% CrI\\\midrule'+'\n'
for k,label in [('base','Age, recorded sex, and wave'),('structure','Adds kinship levels and composition'),('primary','Adds compositional change'),('without_first_transition','Excludes transition from wave 3 to 5')]:
 q=next(x for x in r[k]['terms'] if x['term']=='same_sex');s+=f"{label} & {q['odds_ratio']:.2f} & [{q['or_lower']:.2f}, {q['or_upper']:.2f}]"+r'\\'+'\n'
s+=r'\bottomrule\end{tabular}\end{table}';(T/'sensitivity.tex').write_text(s)
