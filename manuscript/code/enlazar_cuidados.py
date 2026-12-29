from pathlib import Path
import argparse,zipfile,io,json
import pandas as pd
p=argparse.ArgumentParser();p.add_argument('--zip',required=True);p.add_argument('--cohort',required=True);p.add_argument('--output',required=True);a=p.parse_args();cohort=pd.read_pickle(a.cohort);rows=[]
with zipfile.ZipFile(a.zip) as z:
 for w,l in zip([3,5,7,9,11,13],'cegikm'):
  name=next(n for n in z.namelist() if n.endswith('/ukhls/'+l+'_indresp.dta'));cols=['pidp',l+'_aidxhh',l+'_aidhh',l+'_aidhrs'];d=pd.read_stata(io.BytesIO(z.read(name)),columns=cols,convert_categoricals=False);d.columns=['pidp','aidxhh','aidhh','aidhrs'];rows.append(cohort[cohort.wave==w].merge(d,on='pidp',validate='one_to_one'))
out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);pd.concat(rows).to_pickle(out)
