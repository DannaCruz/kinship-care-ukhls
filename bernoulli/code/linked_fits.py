"""Fit each linked-domain model. Pass private calculation paths explicitly."""
from pathlib import Path
from argparse import ArgumentParser
import subprocess,sys

def main():
    ap=ArgumentParser()
    for key in ['cohort','design','fit-root','output','scratch']:
        ap.add_argument('--'+key,required=True,type=Path)
    ap.add_argument('--domain',choices=['own','either','both'],default='both')
    a=ap.parse_args()
    for rule in (['own','either'] if a.domain=='both' else [a.domain]):
        for j,outcome in enumerate(['parents','friends','any']):
            fit='friends' if outcome=='friends' else 'parents'
            args=[sys.executable,Path(__file__).with_name('fit_responses.py'),
                  '--cohort',a.cohort,'--design',a.design,'--fit',a.fit_root/fit/'primary.npz',
                  '--output',a.output/rule/outcome,'--scratch',a.scratch/rule/outcome,
                  '--domain',rule,'--recipient',outcome,
                  '--seed',str(25010+10*int(rule=='either')+j)]
            subprocess.run(args,check=True)
if __name__=='__main__':
    main()
