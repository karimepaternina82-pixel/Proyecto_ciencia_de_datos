# Conclusiones del EDA — Caso Titanic (Enfoque Aseguradora)
 
## 1. Hallazgos principales (con cifra/tasa y n)
- **Supervivencia por clase (`stats_by_pclass.parquet`, total n = 891):**
  - **1.ª clase:** `62.96%` (`n = 216`, tarifa media `84.15`, mediana `60.29`).
  - **2.ª clase:** `47.28%` (`n = 184`, tarifa media `20.66`, mediana `14.25`).
  - **3.ª clase:** `24.24%` (`n = 491`, tarifa media `13.68`, mediana `8.05`).
- **Supervivencia por sexo y prueba $\chi^2$ (`stats_by_sex.parquet` y `chi2_sex_survival.json`):**
  - **Mujeres (`Sex = 0`):** `74.20%` de supervivencia (`n = 314`).
  - **Hombres (`Sex = 1`):** `18.89%` de supervivencia (`n = 577`).
  - **Chi-cuadrado:** $\chi^2 = 260.72$ (`260.7170`), `dof = 1`, $p\text{-valor} = 1.20 \times 10^{-58}$ (`1.1974e-58`), evidenciando una asociación estadística muy fuerte entre sexo y supervivencia.
- **Interacción clase × género (`survival_by_class_sex.parquet`, donde `0` = female y `1` = male):**
  - **1.ª clase:** mujeres `96.81%` vs. hombres `36.89%`.
  - **2.ª clase:** mujeres `92.11%` vs. hombres `15.74%`.
  - **3.ª clase:** mujeres `50.00%` vs. hombres `13.54%`.
  - La caída al pasar de 1.ª a 3.ª clase es más pronunciada en mujeres (`96.81%` a `50.00%`) que en hombres (`36.89%` a `13.54%`).
- **Tamaño de familia (`survival_by_family.parquet`):**
  - Viajar solo (`Familia = 0`, `n = 537`) tiene `30.35%` de supervivencia.
  - Familias pequeñas/medianas alcanzan los mayores niveles: `Familia = 1` (`55.28%`, `n = 161`), `Familia = 2` (`57.84%`, `n = 102`) y `Familia = 3` (`72.41%`, `n = 29`).
  - En familias grandes la supervivencia cae y el `n` es bajo: `Familia = 4` (`20.00%`, `n = 15`), `Familia = 5` (`13.64%`, `n = 22`), `Familia = 6` (`33.33%`, `n = 12`), `Familia = 7` (`0.00%`, `n = 6`) y `Familia = 10` (`0.00%`, `n = 7`). En `sns.pointplot` para `Familia >= 6`, las barras de error son amplias o poco estables por el tamaño muestral reducido (`n = 6` a `12`).
- **Atípicos por regla IQR (`outlier_summary.parquet`):**
  - **`Fare`:** `116` atípicos (`13.02%` de `891`). Su tasa de supervivencia es `68.10%` frente a `33.94%` del resto de pasajeros.
  - **`Age` (`AgeOriginal`):** `11` atípicos (`1.23%`).
  - **`Familia`:** `91` atípicos (`10.21%`).
 
## 2. Decisiones de limpieza y su sesgo
- **Imputación de `Age` por promedio según `Sex` (conservando `AgeOriginal` y `AgeImputada`):** Reduce la varianza dentro de cada sexo y concentra valores en la media condicional, lo que puede suavizar colas etarias; conservar `AgeOriginal` permite auditar y calcular atípicos de edad sin la distorsión de la imputación.
- **Consolidación de títulos (`Master -> Mr`, `TITLE_MAP`, `MAIN_TITLES` -> `Otro`):** Homogeneiza categorías poco frecuentes para evitar dispersión en codificación (`NTitulo`), pero `Master` (típicamente niños varones) queda mapeado a `Mr` en el título, por lo que para análisis etario o infantil debe usarse `Age` / `Person` y no el título consolidado.
- **Cabina faltante como `'X'` en `TCabin`:** Evita valores nulos al codificar `NCabin`, pero mezcla datos ausentes por falta de registro con ausencia real de cabina asignada (muy frecuente en 3.ª clase).
- **Cálculo de `Person` antes de imputar `Age`:** Evita contaminar la clasificación de `child` (`Age < 16`) con edades imputadas, aunque los registros con edad faltante original siguen teniendo incertidumbre sobre su edad real.
 
## 3. Confusiones detectadas y cómo se separaron
- **Puerto de embarque (`Embarked`, codificado `0`, `1`, `2`) vs. clase (`Pclass`):**
  - En bruto (`survival_by_embarked.parquet`), el puerto `1` muestra `55.36%` de supervivencia (`n = 168`), frente a `33.90%` en `0` (`n = 646`) y `38.96%` en `2` (`n = 77`).
  - Al estratificar por clase (`survival_by_embarked_class.parquet`), dentro de la misma clase las diferencias se matizan: en 1.ª clase es `58.91%` (`Embarked = 0`), `69.41%` (`Embarked = 1`) y `50.00%` (`Embarked = 2`); en 2.ª clase es `46.34%`, `52.94%` y `66.67%`; y en 3.ª clase es `18.98%`, `37.88%` y `37.50%`. Parte de la ventaja agregada del puerto `1` responde a su composición por clase.
- **Tarifa (`Fare`) vs. clase (`Pclass`):**
  - Una tarifa alta está fuertemente ligada a `Pclass = 1` (media `84.15` vs. `13.68` en `Pclass = 3`).
  - Al calcular cuartiles de tarifa **dentro de cada clase** (`add_fare_quartile` y `survival_by_fare_quartile_class.parquet`), se observa cómo varía la supervivencia entre cuartiles `0` a `3` sin mezclar el efecto base de pertenecer a 1.ª, 2.ª o 3.ª clase (por ejemplo, en 1.ª clase pasa de `46.30%` en `FareQ = 0` a `74.55%` en `FareQ = 2` y `73.58%` en `FareQ = 3`; en 2.ª clase de `34.52%` a `58.97%`; y en 3.ª clase permanece baja entre `20.00%` y `28.33%`).
 
## 4. Qué NO podemos afirmar
- **Asociación $\neq$ causalidad:** Las diferencias en tasas de supervivencia o un $p\text{-valor}$ pequeño en $\chi^2$ no demuestran causalidad directa de la variable sobre sobrevivir; en una evacuación intervienen dinámicas operativas, distribución física a bordo y factores no observados.
- **Un solo naufragio:** Todo el análisis corresponde a un único evento histórico con condiciones particulares; no debe tomarse como regla universal ni como tarifa actuarial directa sin validar en carteras o escenarios reales.
- **Datos incompletos y subgrupos pequeños:** Existen ausencias de información (como `Cabin` y edades originales faltantes) y celdas con pocos casos (especialmente familias numerosas como `Familia = 7` con `n = 6` o `Familia = 10` con `n = 7`), donde las estimaciones tienen mayor incertidumbre.
