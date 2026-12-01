# Ficha del Modelo — `titanic_model_v1`
 
## Propósito y uso previsto
Modelo de clasificación binaria supervisada para estimar la probabilidad de supervivencia (`Survived`) a partir de variables de pasajeros del dataset Titanic con fines académicos y metodológicos de ciencia de datos (validación cruzada, calibración, ablación y reproducibilidad).
 
## Datos de entrenamiento
- **Fuente:** `data/silver/titanic_silver.parquet` (generado desde Bronze en el pipeline de ingeniería de datos).
- **Huella SHA-256 y tamaño:** Registrados automáticamente en `models/titanic_model_v1.metadata.json` (`data_sha256` y `n_train`).
- **Periodo / contexto:** Evento histórico del Titanic (1912).
 
## Variables usadas y excluidas
- **Numéricas base:** `Age` (usando `AgeOriginal` al cargar para evitar fuga), `SibSp`, `Parch`, `Fare`, `Familia`.
- **Categóricas base:** `Pclass`, `Sex`, `Embarked`, `TTitulo` (o `Titulo`), `Alone`.
- **Excluidas / no usadas por defecto:** Identificadores (`PassengerId`, `Ticket`, `Name`), codificaciones ordinales arbitrarias (`NSex`, `NEmbarked`, `NCabin`, `NTitulo`), redundancias (`Person`) y cabina (`HasCabin`, `TCabin` con `USE_CABIN_FEATURES = False`).
 
## Métricas de validación, prueba y subgrupos
- Las métricas de validación cruzada en entrenamiento, la evaluación única en prueba con intervalo de confianza por bootstrap (percentiles 2.5 y 97.5) y el desempeño por subgrupos (`Sex`, `Pclass`) se documentan en `notebooks/04_modelado.ipynb` y `models/titanic_model_v1.metadata.json`.
 
## Limitaciones y usos no recomendados
- Muestra limitada (~891 filas), un único evento histórico, imputación sobre faltantes y presencia de variables sensibles (`Sex`, `Pclass`). **No** debe emplearse para decisiones reales de seguros, evaluación crediticia o asignación de servicios.
 
## Entorno y reproducción
- Versiones exactas de Python, `scikit-learn`, `pandas` y hash del artefacto guardadas en `models/titanic_model_v1.metadata.json`.
- Reproducción completa desde cero: `make install`, `make test` y `make pipeline` (generando `data/bronze`, `data/silver`, `data/gold` y `models/titanic_model_v1.joblib` + `.metadata.json`).
