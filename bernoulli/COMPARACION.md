# Comparación del modelo de cuidados sobre las respuestas

Se ajustaron dos pseudoposteriores Bernoulli ponderadas mediante NUTS, una por receptor. Se mantiene la misma cohorte de 59.645 observaciones y 12.002 personas y los mismos indicadores. La corrección por estratos y PSU incorpora la dependencia de las entrevistas repetidas. No se ha ajustado un modelo de efectos aleatorios individuales ni una posterior generativa completa del muestreo.

## Estimaciones de asociación

Intervalos del 95 %. La columna sin corrección se muestra para explicar el impacto del diseño; no debe usarse sola para inferencia poblacional. Los intervalos corregidos se obtienen de muestras transformadas y conservan un fundamento asintótico.

| Resultado y comparación | Anterior | Bernoulli sin corrección | Bernoulli con diseño |
|---|---:|---:|---:|
| Padres/suegros; mismo sexo | 1.16 [0.69, 1.95] | 1.14 [0.83, 1.52] | 1.14 [0.67, 1.87] |
| Padres/suegros; sin pareja enlazada | 0.78 [0.68, 0.89] | 0.77 [0.71, 0.84] | 0.77 [0.67, 0.88] |
| Amigos/vecinos; mismo sexo | 1.17 [0.60, 2.28] | 1.12 [0.55, 2.04] | 1.12 [0.53, 2.11] |
| Amigos/vecinos; sin pareja enlazada | 1.71 [1.45, 2.02] | 1.72 [1.54, 1.93] | 1.72 [1.46, 2.03] |

**Resultado central:** los contrastes de parejas del mismo sexo siguen incluyendo OR=1 con ambos procedimientos. El contraste sin pareja enlazada conserva menores odds de cuidados parentales y mayores odds de cuidados a amigos/vecinos. La sensibilidad a los tres priors no cambia estas conclusiones. El nuevo modelo representa directamente las respuestas, pero no convierte la imprecisión en evidencia de igualdad ni de diferencia.

Referencia: pareja conviviente de distinto sexo. OR no es razón de probabilidades ni efecto causal. La categoría sin pareja enlazada no identifica necesariamente personas solteras.

## Diagnósticos de muestreo

Cada modelo utiliza cuatro cadenas, 1.500 iteraciones de adaptación y 1.500 muestras retenidas por cadena.

| Receptor | R-hat máximo crudo / corregido | ESS mínimo cuerpo / cola, crudo | ESS mínimo cuerpo / cola, corregido | Divergencias | BFMI mínimo |
|---|---:|---:|---:|---:|---:|
| parents | 1.0019 / 1.0018 | 8103 / 4010 | 8061 / 3657 | 0 | 0.97 |
| friends | 1.0016 / 1.0016 | 7304 / 4079 | 7245 / 3923 | 0 | 1.00 |

La convergencia computacional no demuestra validez del modelo, cobertura del grupo pequeño ni ausencia de sesgo de selección.

## Sensibilidad al prior del grupo pequeño

Se cambian únicamente los priors de los dos coeficientes de pareja. Se usan razones exactas de densidad para reponderar las cadenas y se recalcula la corrección del diseño; no son seis ajustes MCMC independientes.

| Receptor | Desviación previa | OR mismo sexo, con diseño | Pareto k | ESS de pesos |
|---|---:|---:|---:|---:|
| parents | 0.5 | 1.13 [0.68, 1.81] | -0.202 | 5955 |
| parents | 1.5 | 1.14 [0.67, 1.87] | — | 6000 |
| parents | 3 | 1.14 [0.67, 1.87] | 0.113 | 6000 |
| friends | 0.5 | 1.09 [0.58, 1.90] | -0.214 | 5647 |
| friends | 1.5 | 1.12 [0.53, 2.11] | — | 6000 |
| friends | 3 | 1.13 [0.52, 2.13] | -0.016 | 5994 |

El ESS de pesos evalúa solapamiento entre priors y no reemplaza el ESS de MCMC.

## Remuestreo e influencia

Se reajustó la moda penalizada en 1.000 réplicas de diseño por resultado. Estos intervalos percentiles describen sensibilidad de muestreo del estimador; no son intervalos creíbles.

| Receptor y contraste | Mediana e intervalo bootstrap de la moda | Rango OR al retirar una PSU con eventos |
|---|---:|---:|
| parents; same_sex | 1.11 [0.61, 1.77] | 0.92–1.18 |
| parents; no_linked_partner | 0.77 [0.67, 0.88] | 0.77–0.77 |
| friends; same_sex | 1.16 [0.42, 2.03] | 0.93–1.11 |
| friends; no_linked_partner | 1.72 [1.45, 2.02] | 1.72–1.72 |

parents: 1000/1000 reajustes convergentes; 0 réplicas sin eventos del grupo pequeño, conservadas en el análisis con la regularización.

friends: 1000/1000 reajustes convergentes; 1 réplicas sin eventos del grupo pequeño, conservadas en el análisis con la regularización.

## Alcance

El uso directo de Bernoulli evita sustituir de entrada la verosimilitud por una normal. Los priors propios permiten estimaciones finitas en réplicas sin eventos del grupo pequeño. Sin embargo, la corrección del diseño sigue siendo asintótica; no puede eliminar toda la incertidumbre por escasez de casos. Los resultados de la simulación de cobertura de la versión anterior NO validan automáticamente este nuevo procedimiento.

Se conserva la clasificación por sexo registrado de parejas convivientes: no identifica todas las personas LGBTQ+, ni familias elegidas. No se modifican las restricciones de la cohorte completa, los primeros dos receptores registrados, ni los cuidados fuera del hogar. La ampliación bayesiana no aporta evidencia causal ni demuestra equivalencia entre grupos.

Fuente del ajuste de diseño: Williams y Savitsky (2021), https://doi.org/10.1111/insr.12376. Detalles de implementación y comprobaciones: METODO_Y_COMPROBACIONES.md.
