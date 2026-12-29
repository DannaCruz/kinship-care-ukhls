# Reproduction instructions

The repository contains aggregate outputs sufficient to regenerate the manuscript. Full numerical reproduction requires an authorised Stata ZIP of UK Data Service SN6614, edition 22; see `DATA_ACCESS.md`. The original execution used Python 3.13 and the package versions in `bernoulli/code/requirements.txt`, plus PyMuPDF as recorded in `manuscript/code/requirements_kinship.txt`. It used macOS and TeX Live 2025. NUTS has platform-dependent numerical variation; exact equality of Monte Carlo quantiles across platforms is not expected.

Create a fresh execution directory outside the repository. In the commands below, `PROJECT` is the absolute repository path and `DATA` is the authorised ZIP path. All `work/` and `results/` paths are relative to that execution directory. Keep the supplied result snapshots unchanged until a new run has been compared with them.

## 1. Cohort, design and aggregate kinship

```sh
python "$PROJECT/manuscript/code/kinship/01_prepare.py" --zip "$DATA"
python "$PROJECT/manuscript/code/kinship/02_aggregate.py"
python "$PROJECT/manuscript/code/kinship/03_fit.py"
python "$PROJECT/manuscript/code/kinship/04_summarize.py"
python "$PROJECT/manuscript/code/kinship/06_indicators.py" --posterior work/main.nc --output results
```

The aggregate fit uses four NUTS chains. Its output is descriptive; a bounded expected-count parameterisation is not a model of individual count distributions. To reproduce its retrospective check:

```sh
python "$PROJECT/manuscript/code/kinship/03_fit.py" --name holdout --train 5
python "$PROJECT/manuscript/code/kinship/05_validation.py"
```

## 2. Care linkage and Gaussian-summary benchmarks

```sh
python "$PROJECT/manuscript/code/enlazar_cuidados.py" --zip "$DATA" --cohort work/cohort.pkl --output work/cohort_care.pkl
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 python "$PROJECT/manuscript/code/ajustar.py" --cohort work/cohort_care.pkl --design work/design_frame.pkl --scratch work/cuidados --output results/cuidados
python "$PROJECT/manuscript/code/revisar.py" --zip "$DATA" --cohort work/cohort_care.pkl --output results/recipient_audit --scratch work/recipients
```

For `RECIPIENT=parents` and then `RECIPIENT=friends`:

```sh
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 python "$PROJECT/manuscript/code/ajustar_receptores.py" --recipient "$RECIPIENT" --cohort work/recipients/cohort_recipients.pkl --design work/design_frame.pkl --output "results/$RECIPIENT" --scratch "work/$RECIPIENT"
```

This saves the coefficient names, fitted coefficients and design covariance in `work/parents/primary.npz` and `work/friends/primary.npz`. The response-model preparation checks these against the identical analytical domain.

## 3. Primary Bernoulli response models

For each recipient:

```sh
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 python "$PROJECT/bernoulli/code/fit_responses.py" --cohort work/recipients/cohort_recipients.pkl --design work/design_frame.pkl --fit "work/$RECIPIENT/primary.npz" --recipient "$RECIPIENT" --output "results/bernoulli/$RECIPIENT/default" --scratch "work/bernoulli/$RECIPIENT/default"
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 python "$PROJECT/bernoulli/code/bootstrap_regularized.py" --cohort work/recipients/cohort_recipients.pkl --design work/design_frame.pkl --fit "work/$RECIPIENT/primary.npz" --recipient "$RECIPIENT" --output "results/bernoulli/$RECIPIENT/default" --scratch "work/bernoulli/$RECIPIENT/default"
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 python "$PROJECT/bernoulli/code/prior_sensitivity.py" --cohort work/recipients/cohort_recipients.pkl --design work/design_frame.pkl --fit "work/$RECIPIENT/primary.npz" --recipient "$RECIPIENT" --draws "work/bernoulli/$RECIPIENT/default/draws.npz" --output "results/bernoulli/$RECIPIENT/default/prior_sensitivity.json"
```

Sampling uses 1,500 warm-up and 1,500 retained iterations in each of four chains, seed 20261230. Primary weight normalisation is to the number of person-wave records. Priors match the previous coefficient-scale priors. Design correction is performed after sampling; raw intervals are not the main inferential output. Bootstrap uses 1,000 mode refits, seed 20261228. Prior sensitivity uses exact importance ratios and overlap diagnostics, not extra MCMC fits.

The Python multiprocessing implementation uses `fork` (macOS/Linux). Other operating systems require a multiprocessing adaptation or sequential chains. On the original macOS environment, PyTensor required the included `manuscript/code/kinship/clang_wrapper` to remove an obsolete linker option. Set its absolute path as `cxx` in `PYTENSOR_FLAGS` only if this compiler issue occurs; do not apply the macOS wrapper on Linux.

## 4. Earlier normal-approximation checks

For each recipient:

```sh
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 python "$PROJECT/manuscript/code/validar.py" --recipient "$RECIPIENT" --cohort work/recipients/cohort_recipients.pkl --design work/design_frame.pkl --fit "work/$RECIPIENT/primary.npz" --output "results/validation/$RECIPIENT" --scratch "work/validation/$RECIPIENT" --replicates 1000
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 python "$PROJECT/manuscript/code/simular.py" --recipient "$RECIPIENT" --cohort work/recipients/cohort_recipients.pkl --design work/design_frame.pkl --fit "work/$RECIPIENT/primary.npz" --output "results/validation/$RECIPIENT" --scratch "work/validation/$RECIPIENT" --replicates 200
```

The 800 illustrative simulation fits assess the earlier Gaussian-summary procedure only. They do not establish coverage of the adjusted Bernoulli procedure.

## 5. Saved-output map

| Article component | Saved aggregate files | Generator |
|---|---|---|
| Kinship trajectories and Table 1 | `manuscript/results/posterior_summaries.json`, `estimaciones.json` | `manuscript/code/figures_tables.py` |
| Primary care estimates, probabilities, model comparison and NUTS checks | `bernoulli/results/{parents,friends}/default/` | `manuscript/code/final_figures.py` |
| Any-care benchmark | `manuscript/results/resultados.json` | `manuscript/code/figures_tables.py` |
| Recipient-definition sensitivities | `manuscript/results/{parents,friends}/resultados.json` | `manuscript/code/recipient_figures.py` |
| Earlier design-bootstrap and simulation checks | `manuscript/results/validation/{parents,friends}/` | Analysis scripts above; described in the appendix |

After a complete fresh run, compare numerical summaries before copying the relevant aggregate outputs into a separate copy of the repository for rebuilding figures. Do not replace the any-care results with recipient-specific results: the domains and outcomes differ. The repository deliberately excludes local cohorts, draws, questionnaire extracts and source data.

## Validation scope

The supplied outputs passed gradient, matrix-covariance, MCMC convergence, prior-overlap, bootstrap convergence and PDF/packaging checks. A complete rerun of all historical MCMC fits was not performed again merely to package this final revision. No claim is made of externally validated prediction, causal identification, exhaustive selection adjustment or nominal small-subgroup coverage.
