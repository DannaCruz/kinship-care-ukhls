from pathlib import Path
import json, argparse
import numpy as np
import arviz as az
p=argparse.ArgumentParser();p.add_argument('--posterior',required=True);p.add_argument('--output',required=True);a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
f=az.from_netcdf(a.posterior);m=f.posterior['mean'].stack(sample=('chain','draw')).transpose('sample',...).values
c=m[...,1:];s=c.sum(-1);p=c/s[...,None]
ind={'subtotal_hermanos_hijos_nietos':s,'fraccion_descendiente':p[...,1:].sum(-1),'fraccion_horizontal':p[...,0],'diversidad_tres_categorias':-(p*np.log(p)).sum(-1),'presencia_parental':m[...,0]}
change=.5*np.abs(np.diff(p,axis=2)).sum(-1)
assert np.all(s>0) and np.allclose(p.sum(-1),1)
assert np.all((change>=0)&(change<=1))
assert np.all(ind['diversidad_tres_categorias']<=np.log(3)+1e-12)
groups=['different_sex','same_sex','no_linked_partner'];waves=[3,5,7,9,11,13];rows=[];diff=[]
for name,v in list(ind.items())+[('transformacion_entre_olas',change)]:
 ws=waves[1:] if name=='transformacion_entre_olas' else waves
 for t,w in enumerate(ws):
  for g,group in enumerate(groups):
   q=np.quantile(v[:,g,t],[.025,.5,.975]);rows.append(dict(indicator=name,group=group,wave=w,lower=q[0],median=q[1],upper=q[2]))
  q=np.quantile(v[:,1,t]-v[:,0,t],[.025,.5,.975]);diff.append(dict(indicator=name,wave=w,lower=q[0],median=q[1],upper=q[2]))
(out/'estimaciones.json').write_text(json.dumps(rows,indent=2));(out/'contrastes.json').write_text(json.dumps(diff,indent=2))
print(json.dumps([r for r in rows if r['wave']==13],indent=2))
