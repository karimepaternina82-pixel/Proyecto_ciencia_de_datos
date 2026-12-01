"""Modelado: Silver -> modelo entrenado y guardado."""
 
from __future__ import annotations
 
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
 
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
 
from flows.common.config import settings
from flows.common.hashing import sha256_of
from flows.common.logging import get_logger
from flows.common.paths import MODELS, SILVER, SILVER_NAME
 
log = get_logger(__name__)
 
TARGET = "Survived"
NUM_FEATURES = ["Age", "SibSp", "Parch", "Fare", "Familia"]
CAT_FEATURES = ["Pclass", "Sex", "Embarked", "TTitulo", "Alone"]
CABIN_NUM = ["HasCabin"]  # features "sospechosas": se evalúan en el Paso 61
CABIN_CAT = ["TCabin"]
CANDIDATE_COLUMNS = NUM_FEATURES + CAT_FEATURES + CABIN_NUM + CABIN_CAT
PRIMARY_METRIC = "roc_auc"
SCORING = ["accuracy", "precision", "recall", "f1", "roc_auc"]
 
# --- Decisiones congeladas (resultado del cuaderno 04; justificadas en reports/problema_ml.md) ---
MODEL_NAME = "titanic_model_v1"
FINAL_ESTIMATOR = "logreg"
FINAL_PARAMS = {
    "model__C": 1.0,
    "model__penalty": "l2",
}
USE_CABIN_FEATURES = False
THRESHOLD = 0.5
 
 
def load_dataset(path: Path | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Lee Silver. Usa la edad ORIGINAL (con NaN): el modelo imputa por su cuenta."""
    df = pd.read_parquet(Path(path) if path else SILVER / SILVER_NAME)
    if "TTitulo" not in df.columns and "Titulo" in df.columns:
        df = df.assign(TTitulo=df["Titulo"])
    X = df[CANDIDATE_COLUMNS].copy()
    if "AgeOriginal" in df.columns:
        X["Age"] = df["AgeOriginal"]
    return X, df[TARGET].astype(int)
 
 
def split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float | None = None,
    random_state: int | None = None,
):
    """Devuelve X_train, X_test, y_train, y_test, estratificado por y."""
    resolved_test_size = test_size if test_size is not None else getattr(settings, "test_size", 0.2)
    resolved_seed = random_state if random_state is not None else getattr(settings, "random_state", 42)
    return train_test_split(
        X,
        y,
        test_size=resolved_test_size,
        random_state=resolved_seed,
        stratify=y,
    )
 
 
class GroupAgeImputer(BaseEstimator, TransformerMixin):
    """Rellena 'Age' con el promedio de su grupo, aprendido SOLO en fit()."""
 
    def __init__(self, group_cols=("Sex",), target="Age"):
        self.group_cols = group_cols
        self.target = target
 
    def fit(self, X, y=None):
        cols = list(self.group_cols)
        self.group_means_ = X.groupby(cols, observed=False)[self.target].mean()
        self.global_mean_ = float(X[self.target].mean())
        return self
 
    def transform(self, X):
        X = X.copy()
        cols = list(self.group_cols)
        means = self.group_means_.rename("_fill").reset_index()
        fill = X[cols].merge(means, on=cols, how="left")["_fill"].to_numpy(dtype=float)
        fill = np.where(np.isnan(fill), self.global_mean_, fill)
        X[self.target] = X[self.target].fillna(pd.Series(fill, index=X.index))
        return X
 
 
def build_pipeline(model, num_features=None, cat_features=None) -> Pipeline:
    """GroupAgeImputer -> ColumnTransformer -> modelo, todo en un Pipeline."""
    num_features = NUM_FEATURES if num_features is None else list(num_features)
    cat_features = CAT_FEATURES if cat_features is None else list(cat_features)
 
    num = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10)),
    ])
    prep = ColumnTransformer(
        [("num", num, num_features), ("cat", cat, cat_features)],
        sparse_threshold=0,
    )
    return Pipeline([
        ("age_imputer", GroupAgeImputer(group_cols=("Sex", "Pclass"))),
        ("prep", prep),
        ("model", model),
    ])
 
 
def get_candidates(random_state: int = 42) -> dict:
    """Diccionario {nombre: estimador sin entrenar}."""
    return {
        "dummy": DummyClassifier(strategy="most_frequent"),
        "logreg": LogisticRegression(max_iter=1000, random_state=random_state),
        "tree": DecisionTreeClassifier(max_depth=4, random_state=random_state),
        "forest": RandomForestClassifier(
            n_estimators=300,
            random_state=random_state,
            n_jobs=-1,
        ),
        "hgb": HistGradientBoostingClassifier(random_state=random_state),
        "knn": KNeighborsClassifier(),
    }
 
 
def cross_validate_candidates(
    X,
    y,
    num_features=None,
    cat_features=None,
    random_state=None,
    cv_folds=None,
) -> pd.DataFrame:
    """Devuelve un DataFrame con media y desviación de cada métrica por modelo."""
    resolved_seed = random_state if random_state is not None else getattr(settings, "random_state", 42)
    resolved_folds = cv_folds if cv_folds is not None else getattr(settings, "cv_folds", 5)
 
    cv = StratifiedKFold(n_splits=resolved_folds, shuffle=True, random_state=resolved_seed)
    candidates = get_candidates(resolved_seed)
    rows: list[dict] = []
 
    for name, estimator in candidates.items():
        pipe = build_pipeline(estimator, num_features=num_features, cat_features=cat_features)
        res = cross_validate(
            pipe,
            X,
            y,
            cv=cv,
            scoring=SCORING,
            return_train_score=True,
        )
        row: dict[str, object] = {"model": name}
        for metric in SCORING:
            val_scores = res[f"test_{metric}"]
            tr_scores = res[f"train_{metric}"]
            row[f"val_{metric}_mean"] = float(np.nanmean(val_scores))
            row[f"val_{metric}_std"] = float(np.nanstd(val_scores, ddof=1))
            row[f"train_{metric}_mean"] = float(np.nanmean(tr_scores))
            row[f"train_{metric}_std"] = float(np.nanstd(tr_scores, ddof=1))
            row[f"gap_{metric}"] = float(np.nanmean(tr_scores) - np.nanmean(val_scores))
        rows.append(row)
 
    df_res = pd.DataFrame(rows)
    sort_col = f"val_{PRIMARY_METRIC}_mean"
    df_res = df_res.sort_values(sort_col, ascending=False, na_position="last").reset_index(drop=True)
    log.info("CV candidatos completada (%d pliegues, métrica=%s)", resolved_folds, PRIMARY_METRIC)
    return df_res
 
 
def get_param_grids() -> dict[str, dict]:
    """Rejillas por modelo, con los nombres que espera el Pipeline (prefijo 'model__')."""
    return {
        "logreg": {
            "model__C": [0.01, 0.1, 1, 10],
            "model__penalty": ["l2"],
        },
        "forest": {
            "model__n_estimators": [200, 400],
            "model__max_depth": [4, 6, 8, None],
            "model__min_samples_leaf": [1, 3, 5],
        },
        "hgb": {
            "model__learning_rate": [0.03, 0.1],
            "model__max_depth": [2, 3, 4],
            "model__max_iter": [100, 200],
            "model__l2_regularization": [0.0, 1.0],
        },
    }
 
 
def evaluate_on_test(pipeline, X_test, y_test, threshold: float = 0.5) -> dict:
    """Devuelve exactitud, F1, ROC-AUC y el tamaño de la prueba (dict serializable a JSON)."""
    proba = pipeline.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    auc = float(roc_auc_score(y_test, proba)) if len(np.unique(y_test)) > 1 else float("nan")
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "roc_auc": auc,
        "threshold": float(threshold),
        "n_test": int(len(y_test)),
    }
 
 
def _active_feature_lists() -> tuple[list[str], list[str]]:
    num = list(NUM_FEATURES) + (list(CABIN_NUM) if USE_CABIN_FEATURES else [])
    cat = list(CAT_FEATURES) + (list(CABIN_CAT) if USE_CABIN_FEATURES else [])
    return num, cat
 
 
def train_final(X: pd.DataFrame, y: pd.Series) -> Pipeline:
    """Construye el pipeline con las decisiones congeladas y lo entrena con TODO (X, y)."""
    num_cols, cat_cols = _active_feature_lists()
    seed = getattr(settings, "random_state", 42)
    estimator = get_candidates(seed)[FINAL_ESTIMATOR]
    pipe = build_pipeline(estimator, num_features=num_cols, cat_features=cat_cols)
    if FINAL_PARAMS:
        pipe.set_params(**FINAL_PARAMS)
    return pipe.fit(X, y)
 
 
def save_model(
    pipeline: Pipeline,
    metadata: dict,
    name: str = MODEL_NAME,
    models_dir: Path = MODELS,
) -> Path:
    """Guarda el pipeline (.joblib) y un archivo de metadatos (.metadata.json)."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / f"{name}.joblib"
    joblib.dump(pipeline, model_path)
    meta = {
        **metadata,
        "name": name,
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "pandas_version": pd.__version__,
        "model_sha256": sha256_of(model_path),
    }
    (models_dir / f"{name}.metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    log.info("Modelo guardado en %s", model_path)
    return model_path
 
 
def load_model(path: Path) -> tuple[Pipeline, dict]:
    """Carga el pipeline y sus metadatos; avisa si la versión de scikit-learn cambió."""
    path = Path(path)
    pipeline = joblib.load(path)
    meta = json.loads(path.with_suffix(".metadata.json").read_text(encoding="utf-8"))
    if meta.get("sklearn_version") != sklearn.__version__:
        log.warning(
            "Modelo entrenado con scikit-learn %s; versión actual %s",
            meta.get("sklearn_version"),
            sklearn.__version__,
        )
    return pipeline, meta
 
 
def predict(pipeline: Pipeline, X: pd.DataFrame, threshold: float = THRESHOLD) -> pd.DataFrame:
    """Devuelve un DataFrame con 'proba_survive' y 'pred' (0/1) para cada fila de X."""
    proba = pipeline.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    return pd.DataFrame({"proba_survive": proba, "pred": pred}, index=X.index)
 
 
def run(in_dir: Path | None = None, models_dir: Path = MODELS) -> Path:
    """Silver -> evaluación honesta -> modelo final entrenado y guardado."""
    silver_path = (Path(in_dir) / SILVER_NAME) if in_dir is not None else (Path(SILVER) / SILVER_NAME)
    X, y = load_dataset(silver_path)
    X_tr, X_te, y_tr, y_te = split(X, y)
 
    

