"""Rebuild all manuscript tables and both plots using aggregate JSON files only."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
M=Path(__file__).resolve().parents[1]
B=M.parent/'bernoulli/results'
T=M/'tables'; F=M/'figures'
T.mkdir(exist_ok=True); F.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text())
d=read(B/'paired.json')
def table(label,caption,header,rows,note,fmt=None):
    fmt=fmt or 'l'+'r'*(len(header)-1)
    head=r'\begin{table}[!htbp]\centering\singlespacing'+'\n'+r'\caption{'+caption+r'}\label{tab:'+label+r'}\par\medskip'+'\n'
    head+=r'\setlength{\tabcolsep}{3pt}\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}'+fmt+'@{}}'+r'\toprule'+'\n'
    head+=' & '.join(header)+r'\\\midrule'+'\n'
    for row in rows:
        head+=(row if isinstance(row,str) else ' & '.join(row)+r'\\[2pt]')+'\n'
    head+=r'\bottomrule\end{tabular*}\par\medskip\raggedright '+note+r'\end{table}'+'\n'
    (T/(label+'.tex')).write_text(head)
def interval(q,digits=2,scale=1):
    a,b,c=(f'{x*scale:.{digits}f}' for x in q)
    return f'{a} [{b}, {c}]'
def posterior(q,digits=2):
    return interval([q[1],q[0],q[2]],digits)
outcomes=['any','parents','friends']
rows=[]
for k,name in [('different','Different-sex'),('same','Same-sex'),('no_link','No linked partner')]:
    item=d['provision_by_group'][k]
    rows.append([name,f"{item['people']:,}",f"{item['n']:,}"]+[f"{100*item[x+'_rate'][0]:.2f}" for x in outcomes])
table('sample','Care outside the household by partnership group, United Kingdom, 2013--2023',
 ['Partner','People','Interviews','Any','Parent','Friend'],rows,
 r'Counts are unweighted. The final three columns give weighted percentages of interviews with any care, care for a parent or parent-in-law, and care for a friend or neighbour. People may contribute to several groups. The two recipient categories can overlap. Source is Understanding Society, waves 5, 7, 9, 11 and 13.')
rows=[]
for k,name in [('neither','Neither'),('partner_only','Partner only'),('own_only','Respondent only'),('both','Both')]:
    x=d['availability'][k]
    rows.append([name,f"{x['n']:,}",f"{x['events']:,}",interval(x['rate'],1,100),f"{100*x['event_share'][0]:.1f}"])
table('roster','Parental or in-law care by who reported a parent living elsewhere, 12,032 matched couple-waves',
 ['Parent reported by','Interviews','Reports','Care rate (\\%)','Share (\\%)'],rows,
 r'Each partner contributes one interview per couple-wave. Reports count interviews mentioning care to a parent or parent-in-law. Rates are weighted within rows, with 95\% design-based confidence intervals. Shares give the weighted distribution of all 2,261 reports across rows. Rounding can affect totals.')
def estimates(domain,term,targets=outcomes,factor=1):
    ans=[]
    for x in targets:
        sub=B/x/'default' if domain=='full' else B/'linked'/domain/x
        z=read(sub/'results.json')
        q=next(row['or_quantiles'] for row in z['adjusted'] if row['term']==term)
        ans.append(posterior(np.array(q)**factor))
    return ans
rows=[]
for rule,label,g in [('full','Full, own','no_linked_partner'),('own','Paired, own','no_linked_partner'),('either','Paired, either','no_linked_partner'),('full','Full, own','same_sex')]:
    if not rows or g=='same_sex':
        if rows: rows.append(r'\midrule')
        rows.append(r'\multicolumn{4}{@{}l}{\emph{'+('Same-sex partner' if g=='same_sex' else 'No linked partner')+r' versus different-sex partner}}\\[3pt]')
    rows.append([label]+estimates(rule,g))
table('odds','Adjusted odds ratios for reporting care outside the household',
 ['Sample, roster','Any care','Parent or in-law','Friend or neighbour'],rows,
 r'Entries are medians and central 95\% intervals from the design-adjusted Bayesian models. Full denotes 59,645 interviews. Paired denotes 41,839 interviews including all those without a linked partner. Own uses the respondent only. Either adds the matched partner where applicable. All fits include the same-sex group. Its contrast is shown for the full sample because of sparse outcomes.')
rows=[]
for key,name,factor in [('parent_presence','Parent present',1),('log_size','Twice $(1+S_i)$',np.log(2)),('desc_fraction','Descendant share, $+0.1$',.1),('entropy','Entropy, $+0.1$',.1),('transformation','Change, $+0.1$',.1)]:
    rows.append([name]+estimates('full',key,['parents','friends'],factor))
table('indicators','Conditional associations of kin measures with recipient-specific care in the full sample',
 ['Measure','Parent or in-law','Friend or neighbour'],rows,
 r'Adjusted odds ratios and central 95\% intervals from 59,645 interviews. $S_i$ counts siblings, children and grandchildren living elsewhere. Presence compares any own parent with none. Share, entropy and change refer to increases of 0.1 where defined. The coefficients describe conditional associations. Composition measures can vary jointly in observed families.')
kin=read(M/'results/posterior_summaries.json'); ind=read(M/'results/estimaciones.json')
groups=['different_sex','same_sex','no_linked_partner']
labels=['Different-sex','Same-sex','No linked partner']
def series(g,k):
    return sorted([r for r in kin+ind if r.get('outcome',r.get('indicator'))==k and r['group']==g],key=lambda x:x['wave'])
rows=[]
for k,name in [('parent_presence','Parent present'),('siblings','Siblings'),('children','Children'),('grandchildren','Grandchildren'),('subtotal_hermanos_hijos_nietos','Subtotal'),('fraccion_horizontal','Sibling share'),('fraccion_descendiente','Descendant share'),('diversidad_tres_categorias','Entropy'),('transformacion_entre_olas','Change')]:
    row=[name]
    for g in groups:
        z=series(g,k)[-1]; assert z['wave']==13
        row.append(interval([z['median'],z['lower'],z['upper']]))
    rows.append(row)
table('structure','Age-standardised non-resident kin measures at wave 13, United Kingdom, 2021--2023',
      ['Measure']+labels,rows,
      r'Posterior medians and 95\% credible intervals. The subtotal includes siblings, children and grandchildren. Parental presence is a separate proportion. Shares, entropy and total variation from wave 11 are functions of the three mean counts in each draw. Groups refer to co-resident partners.')
rows=[]
for k,name in [('linked','Main comparison'),('partner_roster_only','Partner roster only'),('two_recipients','At most two recipients'),('first_only','First recipient only'),('no_initial_interval','Omit wave 5'),('different_vs_no_link','Two groups only'),('flexible','Interactions'),('age40_69','Ages 40--69')]:
    v=d['models'][k];rows.append([name,f"{v['records']:,}"]+[interval(v[t]['change'],2,1000).replace('-',r'$-$') for t in outcomes[1:]])
table('checks','Paired change in the standardised care gap per 1,000 interviews under alternative specifications',
 ['Specification','Records','Parent or in-law','Friend or neighbour'],rows,
 r'Each row compares the expanded and respondent-only rules on identical interviews within that row. Brackets give 95\% design-based confidence intervals. Positive changes move the gap towards more reports without a linked partner. The first-recipient restriction changes the outcome. The interaction terms allow the association with parental presence to vary with age and the absence of a linked partner.')
rows=[]
for rec,label in [('parents','Parent or in-law'),('friends','Friend or neighbour')]:
    z=read(B/rec/'default/prior_sensitivity.json')
    for scen in z['scenarios']:
        q=next(t['or_quantiles'] for t in scen['terms'] if t['term']=='same_sex')
        rows.append([label,f"{scen['group_prior_sd']:.1f}",posterior(q),f"{scen['weight_ess']:,.0f}"])
table('priors','Prior sensitivity for same-sex versus different-sex partnerships in the full care sample',
      ['Recipient','Prior scale','Odds ratio','Effective draws'],rows,
      r'The prior scale is the standard deviation of each partnership coefficient on the log-odds scale. Brackets contain central 95\% design-adjusted intervals. Effective draws measure importance-weight overlap out of 6,000 draws.')
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.right':False,'axes.spines.top':False,
 'axes.spines.left':False,'axes.edgecolor':'#94a1ab','text.color':'#122b43','xtick.color':'#35495a','ytick.color':'#35495a',
 'font.size':12,'axes.labelcolor':'#122b43','axes.axisbelow':True,'axes.titleweight':'bold','axes.titlelocation':'left',
 'xtick.major.size':0,'ytick.major.size':0,'figure.facecolor':'white','savefig.dpi':400})
navy,teal,ochre='#193d6b','#00796e','#a44c13'
fig,axes=plt.subplots(2,1,figsize=(6.48,5.92))
for ax,k,title,lim,ticks in zip(axes,['parent_presence','fraccion_horizontal'],['A   Share reporting a parent living elsewhere','B   Siblings as a share of counted relatives'],[(.37,.91),(.37,.91)],[[.4,.5,.6,.7,.8,.9]]*2):
    for j,g in enumerate(groups):
        data=series(g,k);xx=[r['wave'] for r in data]
        col=[navy,ochre,teal][j]
        ax.fill_between(xx,[x['lower'] for x in data],[x['upper'] for x in data],color=col,alpha=.13,lw=0)
        ax.plot(xx,[x['median'] for x in data],label=labels[j],color=col,marker=['o','s','^'][j],ms=5.8,lw=1.8,linestyle=['-','--','-.'][j],mec='white',mew=.55)
    ax.set(xlim=(2.8,13.2),ylim=lim,xticks=xx,yticks=ticks,yticklabels=[f"{x:.0%}" for x in ticks])
    ax.set_title(title,fontsize=12,pad=9)
    ax.grid(axis='y',color='#dae1e7',lw=.7)
axes[1].set_xlabel('Survey wave')
axes[0].tick_params(labelbottom=False)
axes[0].legend(loc='lower center',bbox_to_anchor=(.46,1.19),ncol=3,frameon=False,handlelength=1.8,handletextpad=.35,columnspacing=1.0,fontsize=12)
fig.subplots_adjust(left=.105,right=.975,top=.83,bottom=.14,hspace=.39)
fig.savefig(F/'structure.png')
plt.close(fig)
fig=plt.figure(figsize=(6.48,5.6))
ax=fig.add_axes([.32,.16,.475,.798])
data=d['models']['linked']
for j,(k,name) in enumerate([('parents','Parent or parent-in-law'),('friends','Friend or neighbour'),('any','Any care')]):
    base=10.8-4.1*j
    ax.text(-.655,base+.81,name,transform=ax.get_yaxis_transform(),fontweight='bold',fontsize=12,va='center')
    for a,(rule,label,col,mark) in enumerate([('own','Respondent',navy,'o'),('either','Either partner',teal,'s'),('change','Paired change',ochre,'D')]):
        y=base-a*.9
        v=np.array(data[k]['change'] if a==2 else data[k][rule]['rd'])*1000
        ax.hlines(y,v[1],v[2],color=col,lw=2,zorder=3)
        ax.scatter(v[0],y,color=col,marker=mark,s=49,zorder=4,edgecolors='white',linewidths=.6)
        ax.text(-.655,y,label,transform=ax.get_yaxis_transform(),va='center',color=col,fontsize=12)
        ax.text(1.28,y,f'{v[0]:+.1f}'.replace('-','−'),transform=ax.get_yaxis_transform(),va='center',ha='right',color=col,fontsize=12,fontweight='bold')
    if j<2:ax.axhline(base-2.53,color='#d5dfe7',xmin=-.655,xmax=1.3,clip_on=False,lw=.8)
ax.set(xlim=(-25,36),ylim=(.06,12),xticks=list(range(-20,36,10)),yticks=[])
ax.grid(axis='x',color='#e0e6eb',linewidth=.65)
ax.axvline(0,lw=1.25,color='#566577',ls='--',zorder=0)
fig.text(.5,.038,'Difference per 1,000 interviews',fontsize=12,ha='center')
fig.savefig(F/'gaps.png')
plt.close(fig)
print('Generated seven tables and two figures from aggregate estimates.')
