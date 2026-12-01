# Formulación del Problema de Machine Learning — Titanic
 
| Decisión | Respuesta y justificación |
| :--- | :--- |
| **Tipo de problema** | Clasificación binaria supervisada porque predecimos un resultado discreto de dos clases (`0` o `1`) a partir de datos históricos etiquetados. |
| **Variable objetivo** | `Survived` (`1` = sobrevivió, `0` = no sobrevivió) porque representa el evento binario de supervivencia que queremos estimar. |
| **Unidad de análisis y momento de predicción** | Un pasajero al momento de embarcar, usando únicamente información disponible en o antes del embarque para evitar fuga temporal. |
| **Métrica principal** | `roc_auc` porque evalúa la capacidad de ordenar sobrevivientes sobre no sobrevivientes en todos los umbrales sin depender de un corte arbitrario. |
| **Métricas secundarias** | `accuracy`, `precision` y `recall` (además de `f1`) para revisar el acierto global y el balance entre falsos positivos y falsos negativos en un dataset con ~38 % de positivos. |
| **Costo de errores** | En una aseguradora, predecir que sobrevive quien no sobrevive (o subestimar riesgo) puede llevar a subvalorar exposición o siniestralidad, mientras que el error inverso puede sobreestimar cobertura o rechazar/encarecer mal un perfil. |
| **Criterio de éxito** | Superar con validación cruzada en `X_train` / `y_train` tanto el baseline ingenuo (`DummyClassifier(strategy='most_frequent')`, exactitud ≈ `0.62`) como la regla de género (`Sex == 'female'`, exactitud ≈ `0.79`) por un margen claro y consistente en `roc_auc` y métricas secundarias. |
 
## Baselines de referencia (completar con resultados exactos de CV en `X_train` / `y_train`)
- **Baseline ingenuo (`most_frequent`):** exactitud ≈ `0.62` (refleja la clase mayoritaria ~62 % de no sobrevivientes).
- **Baseline regla de género (`Sex == 'female'`):** exactitud ≈ `0.79` (registrar exactitud, precisión, recall y F1 obtenidos en el cuaderno `04_modelado.ipynb`).
 
## Selección de modelos (Paso 50)
- **Finalista 1 — `logreg`:** Modelo lineal regularizado, altamente interpretable (permite inspeccionar coeficientes y pesos de variables), rápido de entrenar y con bajo riesgo de sobreajuste frente a modelos no lineales complejos.
- **Finalista 2 — `hgb`:** Ensamble de boosting basado en histogramas, captura relaciones no lineales e interacciones (como clase, sexo, edad y tarifa) con buen desempeño en validación cruzada y control de complejidad vía profundidad y regularización `L2`.
- **Finalista 3 — `forest`:** Bosque aleatorio con `300` árboles que reduce varianza mediante promediado y ofrece una alternativa robusta no lineal antes de la evaluación final.
 
*(Completa los valores exactos de media, desviación y brecha train–validación obtenidos en el cuaderno `04_modelado.ipynb`.)*
 
## Umbral y reflexión ética (Pasos 53–54)
- **Umbral de decisión (`THRESHOLD`):** Ajustar según el balance de precisión/recall y `F1` obtenido en predicciones fuera de muestra (`cross_val_predict`) sobre `X_train` / `y_train` (sin usar `X_test`).
- **Contexto de uso y ética:** Que un modelo prediga patrones históricos del Titanic usando variables como `Sex` o `Pclass` no justifica usar demografía o estatus socioeconómico como criterios discriminatorios en decisiones aseguradoras o comerciales actuales; sirve como ejercicio metodológico de modelado, calibración y auditoría de sesgos.
 
## Ablación y decisión sobre cabina (Paso 61)
- Excluimos `HasCabin` y `TCabin` (`USE_CABIN_FEATURES = False`) porque registrar cabina puede reflejar un sesgo de supervivencia o registro posterior al evento más que un factor disponible con igual fiabilidad al embarcar, y buscamos priorizar generalización y limpieza frente a posibles artefactos.
 
## Limitaciones (Paso 63)
- **Tamaño de muestra e incertidumbre:** Con ~891 pasajeros en total (~180 en prueba), los intervalos de confianza por bootstrap tienen amplitud apreciable, por lo que diferencias pequeñas entre modelos o umbrales deben interpretarse con cautela.
- **Un solo suceso histórico y contexto:** Los datos provienen del naufragio del Titanic en 1912; los patrones reflejan condiciones y normas de evacuación históricas específicas, no leyes universales.
- **Valores faltantes:** Variables como edad o cabina tienen faltantes relevantes; aunque `GroupAgeImputer` y los imputadores del pipeline evitan fuga de datos, la imputación siempre introduce incertidumbre.
- **Variables sensibles y usos no recomendados:** `Sex` y `Pclass` tienen alto peso predictivo por el contexto histórico, pero **no** deben usarse para tomar decisiones automatizadas de riesgo, elegibilidad, crédito o seguros en personas reales hoy.
