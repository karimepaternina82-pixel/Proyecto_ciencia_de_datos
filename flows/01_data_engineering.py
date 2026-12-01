"""Ingeniería de datos: Bronze -> Silver."""
 
from __future__ import annotations
 
from pathlib import Path
 
import numpy as np
import pandas as pd
 
from flows.common.logging import get_logger
from flows.common.paths import (
    BRONZE,
    BRONZE_LABELED_NAME,
    SILVER,
    SILVER_FINAL_NAME,
    SILVER_NAME,
)
 
log = get_logger(__name__)
 
EXPECTED_COLUMNS = [
    "PassengerId",
    "Survived",
    "Pclass",
    "Name",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Ticket",
    "Fare",
    "Cabin",
    "Embarked",
]
 
DECKS = list("ABCDEFGTX")
TITLE_MAP = {
    "Master": "Mr",
    "the Countess": "Mrs",
    "Dona": "Mrs",
    "Mme": "Mrs",
    "Lady": "Miss",
    "Mlle": "Miss",
    "Ms": "Miss",
}
MAIN_TITLES = ["Mr", "Mrs", "Miss"]
 
 
def validate_bronze(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas en Bronze: {missing}")
    if "PassengerId" in df.columns and df["PassengerId"].duplicated().any():
        raise ValueError("Existen PassengerId duplicados en Bronze")
    return df
 
 
def cast_types(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ["Survived", "Pclass", "SibSp", "Parch"]:
        if col in out.columns:
            out[col] = out[col].astype(int)
    for col in ["Age", "Fare"]:
        if col in out.columns:
            out[col] = out[col].astype(float)
    return out
 
 
def add_person(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega 'Person': 'child' si Age < 16; si no, el valor de Sex."""
    out = df.copy()
    out["Person"] = np.where(out["Age"] < 16, "child", out["Sex"])
    return out
 
 
def add_cabin_features(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega 'TCabin' (primera letra de Cabin, 'X' si falta) y 'HasCabin' (0/1)."""
    out = df.copy()
    cabin_str = out["Cabin"].fillna("X").astype(str).str.strip()
    first_char = cabin_str.str[0].replace("", "X")
    out["TCabin"] = first_char.where(first_char.isin(DECKS), "X")
    out["HasCabin"] = out["Cabin"].notna().astype(int)
    return out
 
 
def add_family_features(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega 'Familia' = SibSp + Parch y 'Alone' ('with Family' si Familia > 0, 'Alone' si no)."""
    out = df.copy()
    out["Familia"] = out["SibSp"] + out["Parch"]
    out["Alone"] = np.where(out["Familia"] > 0, "with Family", "Alone")
    return out
 
 
def add_survivor_label(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega 'Survivor' mapeando 0 -> 'No' y 1 -> 'Yes'."""
    out = df.copy()
    out["Survivor"] = out["Survived"].map({0: "No", 1: "Yes"})
    return out
 
 
def add_title(df: pd.DataFrame) -> pd.DataFrame:
    """Extrae 'Titulo' desde 'Name'."""
    out = df.copy()
    out["Titulo"] = out["Name"].str.extract(r",\s*([^.]+)\.", expand=False).str.strip()
    return out
 
 
def consolidate_titles(df: pd.DataFrame) -> pd.DataFrame:
    """Consolida 'Titulo' usando TITLE_MAP y MAIN_TITLES ('Otro' para el resto)."""
    out = df.copy()
    mapped = out["Titulo"].replace(TITLE_MAP)
    out["Titulo"] = mapped.where(mapped.isin(MAIN_TITLES), "Otro")
    return out
 
 
def impute_embarked(df: pd.DataFrame) -> pd.DataFrame:
    """Rellena faltantes en 'Embarked' con la moda."""
    out = df.copy()
    moda = out["Embarked"].mode()[0]
    out["Embarked"] = out["Embarked"].fillna(moda)
    return out
 
 
def impute_age(df: pd.DataFrame) -> pd.DataFrame:
    """Imputa 'Age' con el promedio por 'Sex' conservando 'AgeOriginal' y marcando 'AgeImputada'."""
    out = df.copy()
    out["AgeOriginal"] = out["Age"]
    out["AgeImputada"] = out["Age"].isna()
    promedios = out.groupby("Sex")["Age"].mean()
    out["Age"] = out["Age"].fillna(out["Sex"].map(promedios))
    return out
 
 
def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Codifica Embarked, Sex, NCabin y NTitulo."""
    out = df.copy()
    out["Embarked"] = out["Embarked"].map({"S": 0, "C": 1, "Q": 2})
    out["Sex"] = out["Sex"].map({"female": 0, "male": 1})
 
    mapa_cabin = {letra: idx for idx, letra in enumerate(DECKS)}
    out["NCabin"] = out["TCabin"].map(mapa_cabin)
 
    mapa_titulo = {"Mr": 0, "Mrs": 1, "Miss": 2, "Otro": 3}
    out["NTitulo"] = out["Titulo"].map(mapa_titulo)
    return out
 
 
def drop_original_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Devuelve una COPIA sin Name, Sex, Embarked y Cabin."""
    cols_to_drop = [c for c in ["Name", "Sex", "Embarked", "Cabin"] if c in df.columns]
    return df.drop(columns=cols_to_drop).copy()
 
 
def validate_silver(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        raise ValueError("Silver quedó vacío")
    required_cols = [
        "Survived",
        "Pclass",
        "Age",
        "Fare",
        "Embarked",
        "Person",
        "Alone",
        "TCabin",
        "NCabin",
        "NTitulo",
    ]
    present_cols = [c for c in required_cols if c in df.columns]
    if present_cols:
        nulls = df[present_cols].isna().sum()
        bad = nulls[nulls > 0]
        if not bad.empty:
            raise ValueError(f"Silver contiene nulos en columnas requeridas: {bad.to_dict()}")
    return df
 
 
def build_silver(bronze: pd.DataFrame) -> pd.DataFrame:
    """Orden deliberado: Person usa la edad ORIGINAL, así que va antes de imputar."""
    return (
        bronze
        .pipe(validate_bronze)
        .pipe(cast_types)
        .pipe(add_person)
        .pipe(add_cabin_features)
        .pipe(add_family_features)
        .pipe(add_survivor_label)
        .pipe(add_title)
        .pipe(consolidate_titles)
        .pipe(impute_embarked)
        .pipe(impute_age)
        .pipe(encode_categoricals)
    )
 
 
def run(in_dir: Path = BRONZE, out_dir: Path = SILVER) -> Path:
    bronze = pd.read_csv(Path(in_dir) / BRONZE_LABELED_NAME)
    silver = validate_silver(build_silver(bronze))
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    silver.to_parquet(out_path / SILVER_NAME, index=False)
    drop_original_columns(silver).to_parquet(out_path / SILVER_FINAL_NAME, index=False)
    log.info("Silver listo: %d filas, %d columnas", *silver.shape)
    return out_path / SILVER_NAME
