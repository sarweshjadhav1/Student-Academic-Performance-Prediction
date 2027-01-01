import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.impute import SimpleImputer

from sklearn.compose import ColumnTransformer

from sklearn.pipeline import Pipeline


TARGET = "G3"


def preprocess_data(data):

    # Remove duplicate records

    data = data.drop_duplicates().copy()

    # Separate features and target

    X = data.drop(columns=[TARGET, "G1", "G2"])

    y = data[TARGET]

    # Identify numerical and categorical columns

    numerical_columns = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object"]
    ).columns.tolist()

    # Numerical preprocessing

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Categorical preprocessing

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Combine preprocessing

    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ])

    # Split dataset

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    print("\n========== DATA PREPROCESSING ==========")

    print("Training Records:", len(X_train))

    print("Testing Records:", len(X_test))

    print("Numerical Features:", numerical_columns)

    print("Categorical Features:", categorical_columns)

    return X_train, X_test, y_train, y_test, preprocessor