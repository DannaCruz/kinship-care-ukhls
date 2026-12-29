#!/usr/bin/env bash
# Invoke from a fresh, private directory. No study data are bundled.
set -euo pipefail
if [ "$#" -ne 1 ]; then
    printf 'Usage: bash /path/to/scripts/reproduce.sh /absolute/path/to/licensed-stata.zip\n' >&2
    exit 2
fi
PROJECT="$(cd "$(dirname "$0")/.." && pwd)"
DATA="$1"
test -r "$DATA"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
A="$PROJECT/manuscript/code"
B="$PROJECT/bernoulli/code"
O="results/bernoulli"
mkdir -p "$O" work
python "$A/kinship/01_prepare.py" --zip "$DATA"
python "$A/kinship/02_aggregate.py"
python "$A/kinship/03_fit.py"
python "$A/kinship/04_summarize.py"
python "$A/kinship/06_indicators.py" --posterior work/main.nc --output results
python "$A/kinship/03_fit.py" --name holdout --train 5
python "$A/kinship/05_validation.py"
python "$A/enlazar_cuidados.py" --zip "$DATA" --cohort work/cohort.pkl --output work/cohort_care.pkl
python "$A/revisar.py" --zip "$DATA" --cohort work/cohort_care.pkl --output results/recipient_audit --scratch work/recipients
common=(--cohort work/recipients/cohort_recipients.pkl --design work/design_frame.pkl)
for r in parents friends; do
    python "$A/ajustar_receptores.py" "${common[@]}" --recipient "$r" --output "results/$r" --scratch "work/$r"
    args=("${common[@]}" --fit "work/$r/primary.npz" --recipient "$r")
    dest="$O/$r/default"
    tmp="work/bernoulli/$r/default"
    python "$B/fit_responses.py" "${args[@]}" --output "$dest" --scratch "$tmp"
    python "$B/bootstrap_regularized.py" "${args[@]}" --output "$dest" --scratch "$tmp"
    python "$B/prior_sensitivity.py" "${args[@]}" --draws "$tmp/draws.npz" --output "$dest/prior_sensitivity.json"
done
paired=("${common[@]}" --fit work/parents/primary.npz)
python "$B/fit_responses.py" "${paired[@]}" --recipient any --output "$O/any/default" --scratch work/bernoulli/any/default
python "$B/linked_fits.py" "${common[@]}" --fit-root work --output "$O/linked" --scratch work/bernoulli/linked
python "$B/paired_contrasts.py" "${paired[@]}" --output "$O/paired.json"
python "$B/validate_pairing.py" "${paired[@]}" --output "$O/paired_validation.json"
python "$B/selection.py" "${paired[@]}" --output "$O/selection.json"
# Build a self-contained figure/table workspace using only the required fresh summaries.
mkdir -p rebuilt/manuscript/{code,results} rebuilt/bernoulli
cp "$A/submission.py" rebuilt/manuscript/code/
cp results/{posterior_summaries,estimaciones,design_audit,main_diagnostics,validation}.json rebuilt/manuscript/results/
cp -R "$O" rebuilt/bernoulli/results
python rebuilt/manuscript/code/submission.py
printf '%s\n' 'Complete. Inspect rebuilt/manuscript/figures and rebuilt/manuscript/tables.'
