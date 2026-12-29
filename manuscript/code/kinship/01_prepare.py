from pathlib import Path
import io,zipfile,json,re
import pandas as pd,numpy as np,pymupdf
import argparse
ap=argparse.ArgumentParser();ap.add_argument('--zip',required=True);args=ap.parse_args()
ROOT=Path.cwd();W=ROOT/'work';O=ROOT/'results';W.mkdir(exist_ok=True);O.mkdir(exist_ok=True)
out=[];qa=[]
with zipfile.ZipFile(args.zip) as z:
 def read(w,f,cols):
  n=next(n for n in z.namelist() if n.endswith('/ukhls/'+w+'_'+f+'.dta'))
  return pd.read_stata(io.BytesIO(z.read(n)),columns=cols,convert_categoricals=False)
 for wave in [3,5,7,9,11,13]:
  w='abcdefghijklmnop'[wave-1]
  roots=['hidp','sex_dv','age_dv','ppid','lvrel1','lvrel2','lvrel3','lvrel4','lvrel5','nrels3','nrels4','nrels5']
  d=read(w,'indresp',['pidp']+[w+'_'+v for v in roots]).rename(columns={w+'_'+v:v for v in roots})
  d=d[d.age_dv>=16].copy()
  a=read(w,'indall',['pidp']+[w+'_'+v for v in ['hidp','sex_dv','age_dv','ppid']]).rename(columns={'pidp':'partner_id',w+'_hidp':'partner_hh',w+'_sex_dv':'partner_sex',w+'_age_dv':'partner_age',w+'_ppid':'partner_back'})
  d=d.merge(a,left_on='ppid',right_on='partner_id',how='left',validate='many_to_one')
  linked=(d.ppid>0)&(d.partner_age>=16)&(d.partner_hh==d.hidp)&(d.partner_back==d.pidp)&d.sex_dv.isin([1,2])&d.partner_sex.isin([1,2])
  d['group']='unresolved';d.loc[d.ppid==-8,'group']='no_linked_partner'
  d.loc[linked&(d.sex_dv==d.partner_sex),'group']='same_sex';d.loc[linked&(d.sex_dv!=d.partner_sex),'group']='different_sex';d['wave']=wave
  cols=['pidp']+[w+'_'+v for v in ['lvrel9','lvrel10','psu','strata','intdaty_dv','intdatm_dv']]
  if wave==13:cols+=['m_indinub_lw']
  x=read(w,'indresp',cols).rename(columns={c:c[2:] for c in cols if c!='pidp'})
  d=d.merge(x,on='pidp',validate='one_to_one')
  ego=read(w,'egoalt',['pidp','apidp',w+'_relationship_dv'])
  validpair=ego.loc[ego[w+'_relationship_dv'].isin([1,2,3]),['pidp','apidp']].drop_duplicates()
  keys=set(zip(validpair.pidp,validpair.apidp));pair=d.group.isin(['same_sex','different_sex'])
  verified=np.array([(i,j) in keys for i,j in zip(d.pidp,d.ppid)])
  q={'wave':wave,'partner_link_disagrees_egoalt':int((pair&~verified).sum())}
  d.loc[pair&~verified,'group']='unresolved'
  v=d[['lvrel1','lvrel2','lvrel9','lvrel10']]
  d['parent_presence']=np.where((v==1).any(axis=1),1,np.where(v.isin([0,1]).all(axis=1),0,np.nan))
  for k,name in [(4,'siblings'),(3,'children'),(5,'grandchildren')]:
   d[name]=d['nrels'+str(k)].where(d['nrels'+str(k)]>=0)
   d.loc[d['lvrel'+str(k)]==0,name]=0
   d[name]=d[name].clip(upper=20)  # Common reporting cap; no observed value in this cohort exceeds 20.
   q[name+'_contradictory_zero_route']=int(((d['lvrel'+str(k)]==0)&(d['nrels'+str(k)]>0)).sum())
  n=next(n for n in z.namelist() if n.endswith(f'6614_wave{wave}_questionnaires.pdf'))
  doc=pymupdf.open(stream=z.read(n),filetype='pdf');text='\n'.join(pg.get_text() for pg in doc)
  # Save questionnaire evidence without exposing respondent records.
  indices=[m.start() for m in re.finditer('(?i)(?:familynetworks[^\n]*[.]lvrel|familynetworks[^\n]*[.]nrels)',text)]
  (W/f'questionnaire_{wave}_excerpts.txt').write_text('\n\n'.join(text[max(0,i-120):i+2500] for i in indices))
  q['questionnaire_excerpt_hits']=len(indices);qa.append(q);out.append(d)
 n=next(n for n in z.namelist() if n.endswith('/ukhls/xwaveid.dta'))
 frame=pd.read_stata(io.BytesIO(z.read(n)),columns=['psu','strata'],convert_categoricals=False).drop_duplicates()
 frame=frame[(frame.psu>0)&(frame.strata>0)]
 frame.rename(columns={'psu':'design_psu','strata':'design_strata'}).to_pickle(W/'design_frame.pkl')
p=pd.concat(out,ignore_index=True)
weight=p[p.wave==13][['pidp','indinub_lw','psu','strata']].rename(columns={'indinub_lw':'weight','psu':'design_psu','strata':'design_strata'})
p=p.drop(columns=['indinub_lw']).merge(weight,on='pidp',how='inner',validate='many_to_one')
p=p[(p.weight>0)&(p.design_psu>0)&(p.design_strata>0)]
ys=['parent_presence','siblings','children','grandchildren']
valid=p[ys].notna().all(axis=1)&(p.group!='unresolved')
ids=p.loc[valid].groupby('pidp').wave.nunique();ids=ids[ids==6].index
p=p[p.pidp.isin(ids)].copy();p['ageband']=pd.cut(p.age_dv,[15,39,59,150],labels=False)
p.to_pickle(W/'cohort.pkl')
qa={'checks':qa,'balanced_people':int(p.pidp.nunique()),'rows':len(p),'same_sex_ever':int(p.loc[p.group=='same_sex','pidp'].nunique()),'groups':p.groupby(['wave','group'],observed=True).size().to_dict().__str__(),'age_cells':p.groupby(['wave','group','ageband'],observed=True).size().to_dict().__str__()}
(O/'preparation_audit.json').write_text(json.dumps(qa,indent=2));print(json.dumps(qa,indent=2))
