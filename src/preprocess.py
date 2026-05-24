import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df.rename(columns={"SeriousDlqin2yrs": "target"}, inplace=True)

    # Cap extreme outliers
    df["age"] = df["age"].clip(18, 100)
    df["MonthlyIncome"] = df["MonthlyIncome"].clip(0, 50000)
    df["NumberOfDependents"] = df["NumberOfDependents"].clip(0, 10)

    # Fill known missing columns
    df["MonthlyIncome"] = df["MonthlyIncome"].fillna(df["MonthlyIncome"].median())
    df["NumberOfDependents"] = df["NumberOfDependents"].fillna(0)

    # Fill any remaining NaNs in all numeric columns with median
    for col in df.columns:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    return df

def feature_engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["debt_ratio_income"] = df["DebtRatio"] * df["MonthlyIncome"]
    df["util_bucket"] = pd.cut(
        df["RevolvingUtilizationOfUnsecuredLines"].clip(0, None),
        bins=[0, 0.3, 0.7, 1.0, np.inf],
        labels=[0, 1, 2, 3]
    ).astype(float)
    df["util_bucket"] = df["util_bucket"].fillna(0)
    return df

def get_splits(df, test_size=0.2, random_state=42):
    X = df.drop("target", axis=1)
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    sm = SMOTE(random_state=random_state)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    return X_res, X_test, y_res, y_test

if __name__ == "__main__":
    df = load_and_clean("data/raw/cs-training.csv")
    df = feature_engineer(df)
    print(df.shape)
    print(df.isnull().sum())
    print(df["target"].value_counts())