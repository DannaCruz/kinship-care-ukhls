from pathlib import Path
import argparse,zipfile,io,json,re
import pandas as pd,numpy as np,pymupdf
ap=argparse.ArgumentParser();ap.add_argument('--zip',required=True);ap.add_argument('--cohort',required=True);ap.add_argument('--output',required=True);ap.add_argument('--scratch',required=True);a=ap.parse_args();O=Path(a.output);W=Path(a.scratch);O.mkdir(exist_ok=True,parents=True);W.mkdir(exist_ok=True,parents=True);p=pd.read_pickle(a.cohort);rows=[];labels={};evidence=[]
with zipfile.ZipFile(a.zip) as z:
 for w,l in zip([3,5,7,9,11,13],'cegikm'):
  name=next(n for n in z.namelist() if n.endswith('/ukhls/'+l+'_indresp.dta'));raw=z.read(name);cols=['pidp']+[l+'_'+x for x in ['naidxhh','aidhu1','aidhu2']]
  reader=pd.io.stata.StataReader(io.BytesIO(raw));labels[str(w)]={k:{str(kk):vv for kk,vv in v.items()} for k,v in reader.value_labels().items() if k in cols}
  d=pd.read_stata(io.BytesIO(raw),columns=cols,convert_categoricals=False).rename(columns={l+'_'+x:x for x in ['naidxhh','aidhu1','aidhu2']});rows.append(p[p.wave==w].merge(d,on='pidp',validate='one_to_one'))
  qname=next(n for n in z.namelist() if n.endswith(f'6614_wave{w}_questionnaires.pdf'));doc=pymupdf.open(stream=z.read(qname),filetype='pdf');hit=[]
  for i,page in enumerate(doc):
   text=page.get_text()
   if re.search(r'Who is the (first|second) person that you look after',text,re.I):hit.append({'page':i+1,'text':text})
  evidence.append({'wave':w,'file':qname,'matches':hit})
allp=pd.concat(rows);allp.to_pickle(W/'cohort_recipients.pkl');(W/'questionnaire_evidence.json').write_text(json.dumps(evidence,indent=2));(O/'value_labels.json').write_text(json.dumps(labels,indent=2))
valid=[1,2,3,4,5,6,97];kincodes=[1,2,3,4];nonkin=[5,6];reports=[]
for scope,dd in [('waves_5_to_13',allp[allp.wave>=5])]+[(f'wave_{w}',allp[allp.wave==w]) for w in [3,5,7,9,11,13]]:
 for g,d in dd.groupby('group'):
  care=d[d.aidxhh==1].copy();b=care[['aidhu1','aidhu2']];n=len(care)
  rec={'scope':scope,'group':g,'all_personwaves':len(d),'care_personwaves':n,'distinct_caregivers':int(care.pidp.nunique()),'count_more_than_two':int((care.naidxhh>2).sum()),'count_unknown':int((care.naidxhh<1).sum()),'first_recipient_missing':int((~care.aidhu1.isin(valid)).sum()),'second_missing_when_required':int(((care.naidxhh>1)&~care.aidhu2.isin(valid)).sum()),'recipient_categories':{}}
  for label,codes in [('parent_or_parent_in_law',[1]),('grandparent',[2]),('aunt_or_uncle',[3]),('other_relative',[4]),('friend_or_neighbour',[5]),('voluntary_organisation_client',[6]),('other_unspecified',[97]),('any_identified_kin',kincodes),('any_identified_nonkin',nonkin)]:
   yes=b.isin(codes).any(axis=1);rec['recipient_categories'][label]={'personwaves_with_report':int(yes.sum()),'distinct_people_with_report':int(care.loc[yes,'pidp'].nunique()),'weighted_share_of_care_personwaves':float(np.average(yes,weights=care.weight)) if n else None}
  rec['relationship_codes_first']={str(k):int(v) for k,v in care.aidhu1.value_counts().items()};rec['relationship_codes_second']={str(k):int(v) for k,v in care.aidhu2.value_counts().items()};rec['both_kin_and_nonkin_reported']=int((b.isin(kincodes).any(axis=1)&b.isin(nonkin).any(axis=1)).sum());reports.append(rec)
(O/'counts.json').write_text(json.dumps(reports,indent=2))
audit={'n_personwaves':len(allp),'n_people':int(allp.pidp.nunique()),'questionnaire_pages':{str(x['wave']):[p['page'] for p in x['matches']] for x in evidence},'relationships_reported_among_no_care':int(((allp.aidxhh==2)&allp[['aidhu1','aidhu2']].isin(valid).any(axis=1)).sum()),'second_relationship_with_count_one':int(((allp.aidxhh==1)&(allp.naidxhh==1)&allp.aidhu2.isin(valid)).sum())};(O/'audit.json').write_text(json.dumps(audit,indent=2));print(json.dumps(audit));print(json.dumps([r for r in reports if r['scope']=='waves_5_to_13'],indent=2))

care=allp[(allp.wave>=5)&(allp.aidxhh==1)].copy()
care['complete_two']=care.naidxhh.isin([1,2])&care.aidhu1.isin(valid)&((care.naidxhh==1)|care.aidhu2.isin(valid))
quality=[]
for g,d in care.groupby('group'):
 quality.append({'group':g,'care_personwaves':len(d),'complete_one_or_two':int(d.complete_two.sum()),'people_complete_one_or_two':int(d.loc[d.complete_two,'pidp'].nunique()),'unknown_count':int((~d.naidxhh.between(1,97)).sum()),'other_code':int(d[['aidhu1','aidhu2']].eq(97).any(axis=1).sum())})
(O/'quality.json').write_text(json.dumps(quality,indent=2))
