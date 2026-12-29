"""Check the headline estimates and model diagnostics without licensed inputs."""
from pathlib import Path
import json, math
R=Path(__file__).resolve().parents[1]
B=R/'bernoulli/results'
M=R/'manuscript/results'
def read(path):return json.loads(path.read_text())
d=read(B/'paired.json')
assert d['full']==dict(n=59645,people=12002,any=7892,parents=4928,friends=1622)
assert d['linked']['n']==41839 and d['linked']['people']==9156
assert d['pair_waves']*2==d['matched']['n']==24064
assert d['pairs']==2456 and d['changing_group']==1457
assert sum(z['n'] for z in d['availability'].values())==24064
assert sum(z['events'] for z in d['availability'].values())==2261
assert d['availability']['partner_only']['events']==d['audit']['covered_unweighted']==355
assert d['audit']['mismatch_unweighted']==377
assert d['audit']['mismatch_all_linked']==559
assert sum(z['n'] for z in d['provision_by_group'].values())==59645
assert d['dual_reports']==106 and d['neither_of_two']==1448
v=d['models']['linked']
for name,vals in [('parents',[-13.58,7.26,20.84]),('friends',[13.83,12.83,-1.0]),('any',[5.26,22.46,17.2])]:
    z=v[name]
    assert [round(x*1000,2) for x in [z['own']['rd'][0],z['either']['rd'][0],z['change'][0]]]==vals
    for rule in ('own','either'):
        a,b=z[rule]['rates']
        assert math.isclose(b-a,z[rule]['rd'][0],abs_tol=1e-10)
    assert math.isclose(z['either']['rd'][0]-z['own']['rd'][0],z['change'][0],abs_tol=1e-10)
    for domain in ('full','own','either'):
        p=B/name/'default' if domain=='full' else B/'linked'/domain/name
        m=read(p/'results.json'); g=m['diagnostics']
        ref=d['full' if domain=='full' else 'linked']
        assert (m['n'],m['events'],m['people'])==(ref['n'],ref[name],ref['people'])
        assert m['chains']==4 and m['draws_per_chain']==1500 and m['tune']==1500
        assert len(m['adjusted'])==20
        assert g['divergences']==0 and min(g['min_ess_tail'],g['adjusted_min_ess_tail'])>3500
        assert max(g['max_rhat'],g['adjusted_max_rhat'])<1.004
        assert m['gradient_check_error']<1.e-5
        if domain!='full': assert 'same_sex_event_people' not in m
    if name!='any':
        sub=B/name/'default'
        assert read(sub/'bootstrap_map.json')['successful']==1000
        assert min(y['weight_ess'] for y in read(sub/'prior_sensitivity.json')['scenarios'])>5600
boot=read(B/'paired_validation.json')
assert math.isclose(boot['logit_points'][2],v['parents']['change'][0],abs_tol=1e-10)
assert boot['direct_nonempty_replicates']==999 and boot['direct_midlife_records']==26091
cal=read(B/'selection.json')
assert cal['replicates']==1000 and round(cal['point'][2]*1000,1)==21.7
assert cal['matched']['n']+cal['unmatched']['n']==41870
assert len(read(M/'posterior_summaries.json'))==72
assert sum(r['covered90'] for r in read(M/'validation.json')['records'])==8
assert read(M/'main_diagnostics.json')['divergences']==0
a=read(M/'design_audit.json')
assert (a['PSUs'],a['strata'],a['bootstrap_replicates'])==(10952,1966,1500)
print('Nine response models, dynamic summaries, paired contrasts, calibration and bootstrap outputs checked.')
