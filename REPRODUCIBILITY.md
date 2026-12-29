# Reproducing the care and kinship analyses

## Rebuild the article exhibits from saved estimates

From the extracted package root, run the following two commands in an environment with NumPy and Matplotlib.

    python manuscript/code/submission.py
    python scripts/check_results.py

These commands require no survey microdata. They create the seven LaTeX tables in manuscript/tables and the two 400 dpi PNG files in manuscript/figures, then check the numerical summaries. The manuscript source and PDFs are distributed separately from the anonymous replication archive.

## Refit the statistical models

Obtain the Stata archive in DATA_ACCESS.md. Use Python 3.13 in a clean virtual environment, on macOS or Linux with a C++ compiler. The tested package versions are in manuscript/code/requirements_kinship.txt. From a fresh private working directory outside the package, run the following commands, replacing PROJECT and DATA with absolute paths.

    PROJECT="/absolute/path/to/extracted/package"
    DATA="/absolute/path/to/licensed-stata.zip"
    python -m pip install -r "$PROJECT/manuscript/code/requirements_kinship.txt"
    bash "$PROJECT/scripts/reproduce.sh" "$DATA"

This runs the full sequence, including the time-consuming Monte Carlo and bootstrap fits. Keep work/ and results/ in the private directory. They contain derived records, draws and extracts of the licensed questionnaires. Use the regenerated figures and tables in rebuilt/manuscript for comparison. Do not distribute the execution directory. The driver assumes a fresh working directory for each full run.

The response sampler uses multiprocessing with fork. On the original macOS installation a PyTensor linker option was incompatible with the local compiler. If that problem occurs on macOS, enable execution of manuscript/code/kinship/clang_wrapper and use its absolute path for cxx in PYTENSOR_FLAGS. The wrapper is optional. It should be omitted on Linux. All models use fixed seeds. Numerical libraries and Monte Carlo sampling can produce small differences across platforms.

## Map from reported results to scripts

- The kinship scripts numbered 01 to 06 construct the six-wave cohort, design covariance, bounded dynamic model, held-out wave check and structural measures. The summary scripts write results/posterior_summaries.json and results/estimaciones.json. These feed Figure 1 and Table 4. The earlier exploratory plot in 04_summarize.py is unused.
- The care linkage scripts add care and recipient variables. ajustar_receptores.py stores the response column ordering, an unpenalised starting fit and its design covariance in work/parents/primary.npz and work/friends/primary.npz. Its auxiliary Gaussian approximation is outside the current manuscript.
- data_model.py defines the eligible domain, covariates, partner linkage, weights and survey sandwich. The files in bernoulli/results/{any,parents,friends}/default/results.json hold full-sample fits. linked/{own,either}/{any,parents,friends}/results.json holds six further fits on identical observations. Only adjusted coefficient summaries are used for Tables 3 and 5. Any care has the same 59,645 interview domain as the recipient outcomes. Auxiliary wave-13 probability outputs are unused.
- paired_contrasts.py supplies Tables 1 and 2, Figure 2 and Table 7. In paired.json triples contain the estimate, lower bound and upper bound, in probability units. The two standardised rates are ordered different-sex partnership and no linked partner. Multiply gaps and changes by 1,000. The linked sample here includes records with no co-resident partner. The gap is no linked partner minus different-sex partnership. The change is expanded minus respondent-only. The procedure refits survey logits without priors, and differences interview contributions before PSU aggregation. This preserves covariance across rules and outcomes.
- validate_pairing.py reproduces the 1,000 paired parental bootstrap refits and direct midlife standardisation. One direct resample has an empty cell. selection.py separately recalibrates matched records to the full partnered sample in every resample. Its four fixed bootstrap blocks give 1,000 paired refits in total.
- prior_sensitivity.py reweights the full recipient chains for Table 6. bootstrap_regularized.py refits 1,000 penalised modes for each recipient. In Bayesian results, or_quantiles are ordered lower, median, upper.
- Sources, variable coding and eligibility are described in DATA_ACCESS.md. Rounding is performed only for display. Small subgroup intervals remain approximate. The retrospective wave check uses final-wave selection, weights and covariance.

The saved numerical results and the regenerated article exhibits can be checked without access to respondent data. The complete pipeline from the original restricted ZIP was not rerun from scratch for this revision. The new fits and paired checks used the existing licensed cohort and design files.
