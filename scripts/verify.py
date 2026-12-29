"""Check saved numerical outputs, source syntax, PDF anonymity and packaging."""
from pathlib import Path
import ast,json,re
import pymupdf
R=Path(__file__).resolve().parents[1]
for p in R.rglob('*.py'):ast.parse(p.read_text())
for recipient in ['parents','friends']:
    d=json.loads((R/'bernoulli/results'/recipient/'default/results.json').read_text())
    assert (d['n'],d['people'])==(59645,12002)
    g=d['diagnostics'];assert max(g['max_rhat'],g['adjusted_max_rhat'])<1.01
    assert g['divergences']==0 and min(g['min_ess_tail'],g['adjusted_min_ess_tail'])>400
    assert d['gradient_check_error']<1e-5
    for n in ['same_sex','no_linked_partner']:
        q=next(t for t in d['adjusted'] if t['term']==n)['or_quantiles']
        assert 0<q[0]<q[1]<q[2]
    b=json.loads((R/'bernoulli/results'/recipient/'default/bootstrap_map.json').read_text())
    assert b['successful']==b['replicates']==1000
for p in R.rglob('*'):
    if '.git' in p.parts:continue
    assert p.suffix.lower() not in {'.sav','.dta','.pkl','.nc','.npz','.sas7bdat'},p
main=pymupdf.open(R/'artifacts/manuscript.pdf');anon=pymupdf.open(R/'artifacts/manuscript_anonymous.pdf')
text='\n'.join(p.get_text() for p in anon)
assert not any(n in text for n in ['Danna','Cruz-Reyes','Juan Sosa','dlcruzr@','jcsosam@','github.com/DannaCruz'])
assert not anon.metadata.get('author')
assert len(main)==len(anon)
# Abstract starts on the second page; inspect text separately for the 250-word rule.
abstract=(R/'manuscript/abstract.tex').read_text().split('\\noindent\\textbf{Keywords:}')[0]
abstract=re.sub(r'\\section\*\{Abstract\}|\\textbf\{(?:BACKGROUND|OBJECTIVE|METHODS|RESULTS|CONCLUSIONS|CONTRIBUTION)\}',' ',abstract)
abstract=re.sub(r'\\[A-Za-z]+|[{}]',' ',abstract)
count=len(abstract.split());assert count<=250,count
print(json.dumps({'pdf_pages':len(main),'abstract_words_approx':count,'anonymous_pdf_checked':True,'numerical_checks_passed':True,'source_microdata_present':False},indent=2))
