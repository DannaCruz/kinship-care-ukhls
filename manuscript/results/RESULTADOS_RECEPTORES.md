# Modelos por receptor: resultados y alcance

Se ajustaron dos modelos logísticos marginales, con actualización bayesiana normal de los coeficientes y covarianza sandwich por PSU/estrato. Se mantuvieron edad flexible, sexo registrado, ola, configuración de pareja, presencia parental, log(1+subtotal), fracción descendiente, diversidad, transformación y banderas de composición indefinida. No se estimaron nuevos efectos aleatorios ni una posterior Bernoulli por MCMC.

## Población y codificación

59.645 observaciones; 12.002 personas. Denominador: toda la muestra elegible, no solo cuidadores. Quienes no prestan cuidados tienen resultado cero. Entre cuidadores, se requiere número de receptores conocido, primera relación válida y segunda válida cuando corresponda, con códigos 1–6. Se excluyen códigos 97 «otro» y faltantes: 330 observaciones adicionales respecto al modelo de cualquier cuidado, además de sus 35 faltantes originales. Para más de dos receptores, el resultado mide exclusivamente si se reporta el tipo entre los dos registrados; no demuestra ausencia de ese cuidado en receptores posteriores. Los dos resultados pueden coexistir y se modelan por separado.

Resultado padres/suegros: 4.928 eventos persona-ola, 2.398 personas; 32 personas con pareja del mismo sexo presentan eventos. Resultado amigos/vecinos: 1.622 eventos, 1.070 personas; solo 10 personas del grupo con pareja del mismo sexo. No confundir eventos repetidos con tamaño independiente.

## Resultados principales

| Asociación | Padres/suegros OR [95 %] | Amigos/vecinos OR [95 %] |
|---|---:|---:|
| Same-sex vs. different-sex partnership | 1.16 [0.69, 1.95] | 1.17 [0.60, 2.28] |
| No linked vs. different-sex partnership | 0.78 [0.68, 0.89] | 1.71 [1.45, 2.02] |
| Parental presence outside household | 13.63 [11.44, 16.24] | 0.78 [0.63, 0.96] |
| Doubling 1 + kin subtotal | 0.94 [0.85, 1.04] | 0.93 [0.83, 1.05] |
| Descendant share: +0.10 | 1.04 [1.02, 1.06] | 0.98 [0.95, 1.01] |
| Three-category entropy: +0.10 | 0.99 [0.97, 1.01] | 0.99 [0.96, 1.02] |
| Compositional change: +0.10 | 1.00 [0.98, 1.03] | 0.95 [0.92, 0.99] |

La comparación sin pareja conviviente enlazada frente a pareja de distinto sexo tiene asociaciones en sentidos opuestos según receptor. No identifica sustitución de familiares por amigos ni un efecto causal de no convivir con pareja. «Sin pareja enlazada» no equivale a soltería. La comparación mismo/distinto sexo sigue siendo imprecisa: no se prueba igualdad.

La asociación muy grande entre presencia parental y cuidado de padres/suegros refleja en parte la disponibilidad de posibles receptores; no es prueba independiente de un mecanismo ni de que el progenitor observado sea el cuidado. El predictor no mide disponibilidad de suegros. Amigos/vecinos no equivale a familia elegida.

Los indicadores no son todos nulos en esta extensión: la fracción descendiente se asocia positivamente con reportar padres/suegros, y la transformación se asocia negativamente con reportar amigos/vecinos, condicionando en las demás variables. Son hallazgos exploratorios contemporáneos, no causales. Sus unidades importan: +0,10 de fracción descendiente corresponde a OR aproximado 1,04; +0,10 de transformación, a OR aproximado 0,95. No se aplicó ajuste por multiplicidad.

## Sensibilidades y diagnóstico

Se ajustaron ambos resultados restringiendo a uno/dos receptores (59.298 observaciones), usando solo el primer receptor y excluyendo la transición inicial. La imprecisión de la comparación mismo/distinto sexo y los sentidos de la comparación sin pareja enlazada se mantienen. Se calculó también una sensibilidad a priors dos veces más amplios. Todas las matrices tienen rango completo y covarianzas positivas, con gradientes de optimización por debajo de 1e-4. Esto no valida la aproximación normal para las 10 personas del subgrupo pequeño, ni elimina selección por observación completa, confusión o errores de medida. No se completó un bootstrap de reajustes ni validación predictiva.

La asociación de presencia parental con amigos/vecinos es menos robusta: al excluir la primera transición su intervalo incluye OR=1. No usarla como resultado principal.

## Aporte a la convocatoria

El eje pasa de «quién cuida más» a «hacia qué relaciones se dirige el cuidado registrado», conectado con estructura familiar y diferencias entre configuraciones de pareja. Responde principalmente a la pregunta 3 y aporta evidencia para la 4, sin afirmar identificación de parentesco ficticio o familias elegidas. La pregunta 7 recibe un aporte complementario de operacionalización; no se ha demostrado innovación metodológica.

## Reproducibilidad

`ajustar_receptores.py` acepta --recipient parents/friends, --cohort (la base enlazada por revisar.py), --design (design_frame.pkl), --output y --scratch. Los JSON incluyen todos los coeficientes y especificaciones, sin microdatos. La extracción está en el paquete del manuscrito. La actualización conserva el modelo de cualquier cuidado como contexto y no reemplaza los resultados antiguos sin documentarlo.
