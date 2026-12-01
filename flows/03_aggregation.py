"""Agregaciones: Silver -> Gold. Cada función devuelve una tabla lista para un informe."""
 
from __future__ import annotations
 
import json
from pathlib import Path
 
import numpy as np
import pandas as pd
from scipy import stats
 
from flows.common.logging import get_logger
from flows.common.paths import GOLD, SILVER, SILVER_NAME
 
log = get_logger(__name__)
 
 
def group_stats(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Estadísticas descriptivas agrupadas clave para la capa Gold."""
    out: dict[str, pd.DataFrame] = {}
 
    if "Pclass" in df.columns:
        out["stats_by_pclass"] = (
            df.groupby("Pclass", observed=False)
            .agg(
                passengers=("Survived", "count"),
                survival_rate=("Survived", "mean"),
                fare_mean=("Fare", "mean"),
                fare_median=("Fare", "median"),
            )
            .reset_index()
        )
 
    if "Sex" in df.columns:
        out["stats_by_sex"] = (
            df.groupby("Sex", observed=False)
            .agg(
                passengers=("Survived", "count"),
                survival_rate=("Survived", "mean"),
                age_mean=("Age", "mean"),
            )
            .reset_index()
        )
 
    return out
 
 
def chi2_sex_survival(df: pd.DataFrame) -> dict:
    """Prueba chi-cuadrado de independencia entre Sex y Survived."""
    contingency = pd.crosstab(df["Sex"], df["Survived"])
    chi2_stat, p_val, dof, _ = stats.chi2_contingency(contingency)
    return {
        "chi2": float(chi2_stat),
        "p_value": float(p_val),
        "dof": int(dof),
    }
 
 
def survival_by_class_sex(df: pd.DataFrame) -> pd.DataFrame:
    """Tasa de supervivencia con Pclass en filas y Sex en columnas."""
    table = df.pivot_table(
        values="Survived",
        index="Pclass",
        columns="Sex",
        aggfunc="mean",
        observed=False,
    )
    table = table.rename(columns=str).reset_index()
    table.columns = [str(c) for c in table.columns]
    return table
 
 
def survival_by_embarked(df: pd.DataFrame) -> pd.DataFrame:
    """Tasa y número de pasajeros por 'Embarked'."""
    return (
        df.groupby("Embarked", observed=False)["Survived"]
        .agg(["mean", "count"])
        .reset_index()
    )
 
 
def survival_by_embarked_class(df: pd.DataFrame) -> pd.DataFrame:
    """Tasa de supervivencia estratificada por Embarked (filas) y Pclass (columnas)."""
    table = df.pivot_table(
        values="Survived",
        index="Embarked",
        columns="Pclass",
        aggfunc="mean",
        observed=False,
    )
    table = table.rename(columns=str).reset_index()
    table.columns = [str(c) for c in table.columns]
    return table
 
 
def add_fare_quartile(df: pd.DataFrame) -> pd.DataFrame:
    """Crea una copia con 'FareQ' calculado en cuartiles dentro de cada Pclass."""
    out = df.copy()
    out["FareQ"] = out.groupby("Pclass", observed=False)["Fare"].transform(
        lambda s: pd.qcut(s, 4, labels=False, duplicates="drop")
    )
    return out
 
 
def survival_by_fare_quartile_class(df: pd.DataFrame) -> pd.DataFrame:
    """Tasa de supervivencia por cuartil de tarifa dentro de clase (FareQ vs Pclass)."""
    with_q = add_fare_quartile(df)
    table = with_q.pivot_table(
        values="Survived",
        index="FareQ",
        columns="Pclass",
        aggfunc="mean",
        observed=False,
    )
    table = table.rename(columns=str).reset_index()
    table.columns = [str(c) for c in table.columns]
    return table
 
 
def survival_by_family(df: pd.DataFrame) -> pd.DataFrame:
    """Tasa de supervivencia y cantidad de pasajeros por tamaño de 'Familia'."""
    return (
        df.groupby("Familia", observed=False)["Survived"]
        .agg(["mean", "count"])
        .reset_index()
    )
 
 
def outlier_mask_iqr(s: pd.Series) -> pd.Series:
    """Devuelve máscara booleana de valores atípicos según regla 1.5 * IQR."""
    clean = s.dropna()
    if clean.empty:
        return pd.Series(False, index=s.index, dtype=bool)
    q1, q3 = clean.quantile([0.25, 0.75])
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return ((s < lower) | (s > upper)).fillna(False).astype(bool)
 
 
def outlier_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Resume atípicos en Fare, AgeOriginal (o Age) y Familia, más supervivencia en atípicos de Fare."""
    age_col = "AgeOriginal" if "AgeOriginal" in df.columns else "Age"
    targets = [
        ("Fare", "Fare"),
        (age_col, "Age"),
        ("Familia", "Familia"),
    ]
 
    fare_mask = outlier_mask_iqr(df["Fare"]) if "Fare" in df.columns else pd.Series(False, index=df.index)
    fare_outlier_surv = float(df.loc[fare_mask, "Survived"].mean()) if fare_mask.any() else np.nan
    fare_non_outlier_surv = float(df.loc[~fare_mask, "Survived"].mean()) if (~fare_mask).any() else np.nan
 
    rows = []
    for col_name, label in targets:
        if col_name not in df.columns:
            continue
        mask = outlier_mask_iqr(df[col_name])
        rows.append(
            {
                "variable": label,
                "source_column": col_name,
                "outlier_count": int(mask.sum()),
                "outlier_pct": float(mask.mean() * 100),
                "fare_outlier_survival_rate": fare_outlier_surv,
                "fare_rest_survival_rate": fare_non_outlier_surv,
            }
        )
 
    return pd.DataFrame(rows)
 
 
def run(in_dir: Path | None = None, out_dir: Path = GOLD) -> Path:
    df = pd.read_parquet((in_dir or SILVER) / SILVER_NAME)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        **group_stats(df),
        "survival_by_class_sex": survival_by_class_sex(df),
        "survival_by_embarked": survival_by_embarked(df),
        "survival_by_embarked_class": survival_by_embarked_class(df),
        "survival_by_fare_quartile_class": survival_by_fare_quartile_class(df),
        "survival_by_family": survival_by_family(df),
        "outlier_summary": outlier_summary(df),
    }
    for name, table in tables.items():
        table.to_parquet(out_dir / f"{name}.parquet", index=False)
    (out_dir / "chi2_sex_survival.json").write_text(json.dumps(chi2_sex_survival(df), indent=2))
    log.info("Gold listo: %d tablas en %s", len(tables) + 1, out_dir)
    return out_dir
