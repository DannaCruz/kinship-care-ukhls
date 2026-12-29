# Modelos de cuidados directamente sobre las respuestas

## Pregunta y comparación

Se conserva la misma cohorte, los mismos resultados, covariables, pesos y categorías de pareja del análisis anterior. Se comparan dos formas de obtener inferencia sobre una media logística marginal: la actualización normal a partir de estimadores de encuesta y la pseudoposterior de Bernoulli ponderada muestreada con NUTS. No se introduce un efecto aleatorio individual: ello cambiaría la interpretación a una asociación condicionada a ese efecto y dificultaría atribuir las diferencias al método de inferencia. La dependencia entre entrevistas se incorpora en la corrección de covarianza por PSU, que conserva juntas todas las observaciones de cada persona.

## Modelo

Para cada tipo de receptor por separado, p_it = logistic(X_it beta). Se utiliza el producto de contribuciones Bernoulli elevadas a los pesos longitudinales normalizados para sumar el número de registros persona-ola. Es una verosimilitud de trabajo: no se afirma que las entrevistas repetidas sean independientes en los datos.

Los priors independientes sobre beta coinciden exactamente con los del análisis previo: intercepto Normal(logit(0,12), 2²), coeficientes de las bases de edad Normal(0, 2,5²) y restantes coeficientes Normal(0, 1,5²). La transformación de coordenadas para acelerar NUTS conserva estos priors. Se usan cuatro cadenas, 1.500 iteraciones de adaptación y 1.500 muestras retenidas por cadena.

La posterior ponderada cruda no proporciona por sí sola intervalos válidos para el diseño complejo. En su media se calculan la información H y la covarianza J de los scores sumados por PSU y centrados dentro de estratos. El marco conserva las PSU sin aportes a la cohorte. Se usa V = H⁻¹ J H⁻¹, con la corrección n_h/(n_h−1) por estrato. Todas las entrevistas de una persona comparten PSU. No se aplica corrección de población finita.

Con raíces triangulares R1'R1 = V y R2'R2 = H⁻¹, las muestras fila se transforman como (beta − media) R2⁻¹ R1 + media. Es el ajuste de forma y escala de Williams y Savitsky, usando una estimación analítica por estratos/PSU de J. Las muestras corregidas no se vuelven normales por construcción, pero el fundamento de la corrección sigue siendo asintótico. Tampoco son una posterior generativa exacta del muestreo y la respuesta. La transformación no garantiza calibración del grupo pequeño.

La covarianza empírica de las muestras puede diferir de V por el prior y la no normalidad. No se fuerza artificialmente la covarianza de las muestras a coincidir exactamente con V. El prior actúa antes de corregir el diseño; en el método anterior actuaba después de estimar V. Ambos procedimientos no son algebraicamente equivalentes.

## Comprobaciones

- Igualdad de la matriz de covarianza de diseño recalculada en el estimador anterior, con tolerancias numéricas explícitas.
- Gradiente analítico de la Bernoulli contrastado con diferencias finitas en las 20 coordenadas de muestreo.
- Identidad algebraica del ajuste de covarianza verificada numéricamente.
- Convergencia: objetivo R-hat < 1,01, ESS de cola y de cuerpo > 400, cero divergencias y revisión de BFMI y profundidad de árbol. Se revisan también las muestras transformadas.
- Sensibilidad de los dos coeficientes de pareja a desviaciones previas 0,5, 1,5 y 3. Se usan razones exactas de densidades previas sobre las muestras crudas; la corrección del diseño se recalcula. Se exige Pareto k < 0,5 y ESS de pesos > la mitad de las muestras; si falla el solapamiento, se debe volver a muestrear. Este ESS no reemplaza el ESS de MCMC.
- Mil reajustes bootstrap estratificados de la moda penalizada por receptor, conservando las PSU enteras. Su distribución evalúa sensibilidad de muestreo del estimador penalizado: no son muestras posteriores ni prueba de cobertura.
- Eliminación sucesiva de cada PSU con eventos del grupo pequeño, reajustando la moda penalizada.

No se añaden casos, se imputan resultados desconocidos ni se elige un prior para obtener significación. Las limitaciones de selección de la cohorte, medición de los primeros dos receptores y clasificación por sexo registrado de parejas se mantienen.

## Fuente metodológica

Williams, M. R., y Savitsky, T. D. (2021). Uncertainty Estimation for Pseudo-Bayesian Inference Under Complex Sampling. International Statistical Review, 89(1), 72–107. https://doi.org/10.1111/insr.12376

Versión abierta del procedimiento y algoritmo: https://arxiv.org/html/1807.11796
