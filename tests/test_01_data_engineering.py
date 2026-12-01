from pathlib import Path
import importlib
import numpy as np
import pandas as pd
import pytest
 
de = importlib.import_module("flows.01_data_engineering")
 
 
@pytest.fixture
def sample() -> pd.DataFrame:
    return pd.DataFrame({
        "PassengerId": [1, 2, 3, 4, 5, 6],
        "Survived": [0, 1, 1, 0, 1, 0],
        "Pclass": [3, 1, 3, 1, 2, 3],
        "Name": [
            "Braund, Mr. Owen Harris",
            "Cumings, Mrs. John Bradley (Florence Briggs Thayer)",
            "Heikkinen, Miss. Laina",
            "Palsson, Master. Gosta Leonard",
            "Rothes, the Countess. of (Lucy Noel Martha Dyer-Edwards)",
            "Moran, Dr. James",
        ],
        "Sex": ["male", "female", "female", "male", "female", "male"],
        "Age": [22.0, 38.0, np.nan, 2.0, 33.0, np.nan],
        "SibSp": [1, 1, 0, 3, 0, 0],
        "Parch": [0, 0, 0, 1, 0, 0],
        "Ticket": list("ABCDEF"),
        "Fare": [7.25, 71.28, 7.92, 21.07, 86.5, 8.46],
        "Cabin": [None, "C85", None, None, "B77", None],
        "Embarked": ["S", "C", "S", None, "S", "Q"],
    })
 
 
def test_validate_bronze_rejects_missing_columns(sample: pd.DataFrame) -> None:
    with pytest.raises(ValueError):
        de.validate_bronze(sample.drop(columns=["Fare"]))
 
 
def test_add_person_is_explicit_about_unknown_age(sample: pd.DataFrame) -> None:
    out = de.add_person(sample)
    assert out["Person"].tolist() == ["male", "female", "female", "child", "female", "male"]
 
 
def test_family_features(sample: pd.DataFrame) -> None:
    out = de.add_family_features(sample)
    assert out["Familia"].tolist() == [1, 1, 0, 4, 0, 0]
    assert out["Alone"].tolist() == [
        "with Family",
        "with Family",
        "Alone",
        "with Family",
        "Alone",
        "Alone",
    ]
 
 
def test_cabin_features(sample: pd.DataFrame) -> None:
    out = de.add_cabin_features(sample)
    assert out["TCabin"].tolist() == ["X", "C", "X", "X", "B", "X"]
    assert out["HasCabin"].tolist() == [0, 1, 0, 0, 1, 0]
 
 
def test_titles_are_extracted_and_consolidated(sample: pd.DataFrame) -> None:
    out = de.consolidate_titles(de.add_title(sample))
    assert out["Titulo"].tolist() == ["Mr", "Mrs", "Miss", "Mr", "Mrs", "Otro"]
 
 
def test_impute_embarked_uses_mode(sample: pd.DataFrame) -> None:
    out = de.impute_embarked(sample)
    assert out["Embarked"].isna().sum() == 0
    assert out.loc[3, "Embarked"] == "S"
 
 
def test_impute_age_by_sex_keeps_original(sample: pd.DataFrame) -> None:
    out = de.impute_age(sample)
    assert out["Age"].isna().sum() == 0
    assert out.loc[2, "Age"] == pytest.approx(35.5)
    assert out.loc[5, "Age"] == pytest.approx(12.0)
    assert out["AgeOriginal"].isna().sum() == 2
    assert out["AgeImputada"].tolist() == [False, False, True, False, False, True]
 
 
def test_functions_do_not_mutate_their_input(sample: pd.DataFrame) -> None:
    before = sample.copy(deep=True)
    for fn in (
        de.add_person,
        de.add_family_features,
        de.add_cabin_features,
        de.impute_embarked,
        de.impute_age,
    ):
        fn(sample)
    pd.testing.assert_frame_equal(sample, before)
 
 
def test_build_silver_end_to_end(sample: pd.DataFrame) -> None:
    out = de.validate_silver(de.build_silver(sample))
    assert len(out) == len(sample)
    for col in [
        "Person",
        "Alone",
        "TCabin",
        "Titulo",
        "Sex",
        "Embarked",
        "NCabin",
        "NTitulo",
        "AgeOriginal",
        "Survivor",
    ]:
        assert col in out.columns
    assert out.loc[1, "NCabin"] == de.DECKS.index("C")
 
 
def test_validate_silver_fails_on_nulls(sample: pd.DataFrame) -> None:
    out = de.build_silver(sample)
    out.loc[0, "Fare"] = np.nan
    with pytest.raises(ValueError):
        de.validate_silver(out)
 
 
def test_drop_original_columns(sample: pd.DataFrame) -> None:
    out = de.drop_original_columns(sample)
    assert not {"Name", "Sex", "Embarked", "Cabin"} & set(out.columns)
    assert "Name" in sample.columns
 
 
def test_run_generates_silver_parquets(
    sample: pd.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    csv_path = tmp_path / "train.csv"
    out_dir = tmp_path / "silver"
    sample.to_csv(csv_path, index=False)
 
    monkeypatch.setattr(de, "BRONZE", tmp_path)
    monkeypatch.setattr(de, "BRONZE_LABELED_NAME", "train.csv")
    monkeypatch.setattr(de, "SILVER", out_dir)
    monkeypatch.setattr(de, "SILVER_NAME", "titanic_silver.parquet")
    monkeypatch.setattr(de, "SILVER_FINAL_NAME", "titanic_silver_final.parquet")
 
    de.run(in_dir=tmp_path, out_dir=out_dir)
 
    assert (out_dir / "titanic_silver.parquet").exists()
    assert (out_dir / "titanic_silver_final.parquet").exists()