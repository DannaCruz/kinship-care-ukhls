# Kinship beyond the household and the relational destinations of care

**United Kingdom, 2011–2023**  
Danna Cruz-Reyes and Juan Sosa  
Departamento de Estadística, Facultad de Ciencias, Universidad Nacional de Colombia – Sede Bogotá, Bogotá D.C., Colombia.

Corresponding author: Danna Cruz-Reyes, dlcruzr@unal.edu.co. Juan Sosa: jcsosam@unal.edu.co.

Research manuscript and replication materials prepared for the Demographic Research special collection *Kinship Demography: Structures, Dynamics, and Inequalities*. This is a private author-review repository, not an accepted or published article. The authors reported no funding for this analysis and no competing interests.

## Read the article

- [Manuscript PDF](artifacts/manuscript.pdf)
- [Anonymised manuscript PDF](artifacts/manuscript_anonymous.pdf)
- [LaTeX source](manuscript/main.tex)
- [Data access and variable definitions](DATA_ACCESS.md)
- [Reproduction instructions](REPRODUCIBILITY.md)

The primary recipient models use weighted Bernoulli pseudo-posteriors fitted with NUTS and an asymptotic stratified-PSU covariance adjustment. The earlier Gaussian-summary analyses are retained as benchmarks. Non-residential kinship trajectories use a separate multivariate Bayesian dynamic model.

In the retained cohort, people without a linked co-residential partner have lower adjusted odds of parental/in-law care and higher odds of friend/neighbour care than those in different-sex partnerships. Same-sex partnership comparisons remain imprecise. These are associations; the data do not identify all LGBTQ+ identities, chosen family, unmet care needs or causal substitution.

## Repository contents

- `manuscript/`: article text, bibliography, figures, tables, aggregate kinship and benchmark results, original preparation/analysis scripts.
- `bernoulli/`: direct-response care-model code, aggregate results, prior sensitivity and regularised bootstrap checks.
- `artifacts/`: compiled article versions.
- `docs/`: methodological notes and version history.
- `scripts/`: build and verification utilities.

No source microdata, respondent identifiers, local analytical cohorts, raw questionnaires or confidential credentials are included. Intermediate data and chains belong in a separate execution directory and are ignored by Git.

## Build without access to microdata

Install the plotting dependencies recorded under `bernoulli/code/requirements.txt` and a TeX distribution with pdfLaTeX, BibTeX and latexmk. From the repository root:

```sh
python manuscript/code/figures_tables.py
python manuscript/code/final_figures.py
python scripts/build.py
python scripts/verify.py
```

This rebuilds the article from the saved aggregate outputs. It does not rerun the source-data analysis. For full reproduction using an authorised copy of UK Data Service SN6614, see `REPRODUCIBILITY.md`.

## Data and citation

University of Essex, Institute for Social and Economic Research (2026). *Understanding Society: Waves 1–16, 2009–2025 and Harmonised BHPS: Waves 1–18, 1991–2009*. 22nd edition. UK Data Service, SN6614. DOI: [10.5255/UKDA-SN-6614-23](https://doi.org/10.5255/UKDA-SN-6614-23).

Please cite the data independently of this repository. `CITATION.cff` describes this manuscript/code version; it has no publication DOI. No software or manuscript reuse licence has yet been selected by the authors. The third-party `DemRes.bst` retains its embedded provenance.

## Computational assistance and scope

OpenAI Codex assisted code development/execution, literature searches, drafting, LaTeX preparation and plotting code. Figures derive from numerical outputs. Author review and responsibility remain essential. Numerical convergence and the reported sensitivity checks are not proof of small-sample coverage, forecasting validity or causal identification.
