"""Trace and marginal-density inspection for the small-group coefficient."""
from pathlib import Path
import argparse,json
import numpy as np
from scipy.stats import gaussian_kde,norm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ap=argparse.ArgumentParser();ap.add_argument('--scratch',required=True);ap.add_argument('--project',required=True);a=ap.parse_args()
W=Path(a.scratch);R=Path(a.project)
fig,axs=plt.subplots(2,2,figsize=(11,6.7));fig.subplots_adjust(left=.09,right=.98,top=.91,bottom=.17,wspace=.25,hspace=.40)
for i,r in enumerate(['parents','friends']):
    saved=np.load(W/r/'default/draws.npz');j=saved['names'].tolist().index('same_sex')
    raw=saved['raw'][:,:,j];adj=saved['adjusted'][:,:,j].reshape(-1)
    old=json.loads((R/f'results/previous/{r}.json').read_text());ot=next(t for t in old['terms'] if t['term']=='same_sex');mu=ot['beta'];sd=(ot['upper']-ot['lower'])/(2*1.96)
    x=np.linspace(min(np.quantile(adj,.001),mu-3*sd),max(np.quantile(adj,.999),mu+3*sd),350)
    for k in range(4):axs[i,0].plot(raw[k],lw=.4,alpha=.7,label=f'Cadena {k+1}' if i==0 else None)
    axs[i,0].set_title(('Padres/suegros' if r=='parents' else 'Amigos/vecinos')+': cadenas crudas')
    axs[i,0].set_xlabel('Muestra retenida');axs[i,0].set_ylabel('Coeficiente de mismo sexo (log OR)')
    axs[i,1].plot(x,norm.pdf(x,mu,sd),color='#537584',ls='--',label='Anterior: normal' if i==0 else None)
    axs[i,1].plot(x,gaussian_kde(raw.reshape(-1))(x),color='#AAA69D',label='Bernoulli cruda' if i==0 else None)
    axs[i,1].plot(x,gaussian_kde(adj)(x),color='#C16B34',label='Bernoulli con diseño' if i==0 else None)
    axs[i,1].axvline(0,color='gray',lw=.7);axs[i,1].set_xlabel('Coeficiente de mismo sexo (log OR)');axs[i,1].set_ylabel('Densidad');axs[i,1].set_title('Distribución del coeficiente')
    for ax in axs[i]:ax.spines[['top','right']].set_visible(False)
handles,labels=axs[0,1].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,fontsize=9)
fig.savefig(R/'figures/cadenas_y_densidades.png',dpi=180);plt.close(fig)
