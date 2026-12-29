# Integrated repository note

Full reproduction is now documented in [../REPRODUCIBILITY.md](../REPRODUCIBILITY.md); all preparation scripts are included under `../manuscript/code/`. The standalone notes below describe the earlier comparison package.

# Cuidados: Bernoulli ponderada y comparación con el modelo anterior

Esta carpeta conserva una ampliación separada del artículo previo. No cambia silenciosamente sus resultados. Los entregables se regeneran con `code/report.py`; los modelos requieren acceso autorizado a los microdatos y a la cohorte reproducida del proyecto anterior.

## Qué incluye

- `COMPARACION.md`: comparación numérica e interpretación de sus límites.
- `METODO_Y_COMPROBACIONES.md`: especificación del modelo y de la corrección del diseño.
- `comparacion_overleaf.tex` y su PDF: suplemento metodológico en inglés que compila por sí solo.
- `figures/`: comparación y diagnóstico de cadenas.
- `results/`: resultados agregados, sin registros individuales.
- `code/`: preparación idéntica a la versión anterior, ajustes NUTS, sensibilidad y remuestreo.

No se incluyen microdatos, identificadores de personas/PSU, ni matrices individuales. Las cadenas permanecen en el directorio de ejecución `work/`; pueden reproducirse con el código y acceso autorizado.

## Reproducción

Primero reproduzca la cohorte de receptores y los ajustes originales usando el paquete `articulo_revision_validacion_overleaf.zip` entregado anteriormente. Sus instrucciones explican cómo partir del archivo Stata autorizado de UK Data Service SN6614. Para esta ampliación se requieren:

- `work/recipients/cohort_recipients.pkl`
- `work/design_frame.pkl`
- `work/parents/primary.npz` y `work/friends/primary.npz`

Instale `code/requirements.txt` en un entorno separado. Defina `PROJECT` como la ruta absoluta a esta carpeta. Trabaje en un directorio de ejecución separado de los resultados entregados, para no sobrescribir los archivos de referencia. Para cada `RECIPIENT` igual a `parents` o `friends`:

```sh
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 python "$PROJECT/code/fit_responses.py" --cohort work/recipients/cohort_recipients.pkl --design work/design_frame.pkl --fit "work/$RECIPIENT/primary.npz" --recipient "$RECIPIENT" --output "results/$RECIPIENT/default" --scratch "work/new/$RECIPIENT/default"
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 python "$PROJECT/code/bootstrap_regularized.py" --cohort work/recipients/cohort_recipients.pkl --design work/design_frame.pkl --fit "work/$RECIPIENT/primary.npz" --recipient "$RECIPIENT" --output "results/$RECIPIENT/default" --scratch "work/new/$RECIPIENT/default"
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 python "$PROJECT/code/prior_sensitivity.py" --cohort work/recipients/cohort_recipients.pkl --design work/design_frame.pkl --fit "work/$RECIPIENT/primary.npz" --recipient "$RECIPIENT" --draws "work/new/$RECIPIENT/default/draws.npz" --output "results/$RECIPIENT/default/prior_sensitivity.json"
```

La implementación paralela usa el contexto de procesos `fork`, disponible en macOS/Linux. Para otros sistemas es necesario adaptar esa parte o muestrear secuencialmente. El entorno macOS original requirió el `clang_wrapper` del paquete anterior en `PYTENSOR_FLAGS`; es un ajuste del compilador, no del modelo.

`report.py` lee los resultados contenidos en la propia carpeta del proyecto. Para regenerar informes con nuevas ejecuciones, copie sus resultados agregados a una copia del proyecto, conservando la referencia original. `plot_chains.py --scratch work/new --project "$PROJECT"` requiere las cadenas de esta ejecución. El PDF se compila con pdfLaTeX a partir de `comparacion_overleaf.tex`.

## Interpretación

El método es una pseudoposterior de Bernoulli ponderada con ajuste asintótico de covarianza de diseño. Muestrear las respuestas mediante NUTS no lo convierte en un modelo generativo completo de selección, respuesta y trayectoria individual. Los intervalos sin ajuste no se deben utilizar solos para la comparación poblacional. Consulte el método y los resultados antes de decidir qué versión presentar como principal en el artículo.
