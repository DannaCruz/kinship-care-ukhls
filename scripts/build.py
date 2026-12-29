"""Compile both manuscript variants; keep intermediates outside the repository."""
from pathlib import Path
import subprocess,tempfile,shutil
R=Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory(prefix='kinship-tex-') as build:
    subprocess.run(['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error','-outdir='+build,'main.tex','anonymous.tex'],cwd=R/'manuscript',check=True)
    (R/'artifacts').mkdir(exist_ok=True)
    for src,dst in [('main.pdf','manuscript.pdf'),('anonymous.pdf','manuscript_anonymous.pdf')]:shutil.copy2(Path(build)/src,R/'artifacts'/dst)
