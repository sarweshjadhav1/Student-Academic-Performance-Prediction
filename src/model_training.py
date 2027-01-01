import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression

from sklearn.tree import DecisionTreeRegressor

from sklearn.model_selection import (
    cross_val_score,
    GridSearchCV
)

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"


def train_models(
    X_train,
    y_train,
    preprocessor
):

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    models = {}

    results = []

    # Linear Regression

    linear_model = Pipeline([

        ("preprocessor", preprocessor),

        ("regressor", LinearRegression())

    ])

    linear_scores = cross_val_score(

        linear_model,

        X_train,

        y_train,

        cv=5,

        scoring="neg_root_mean_squared_error"

    )

    linear_rmse = -linear_scores.mean()

    linear_model.fit(X_train, y_train)

    models["Linear Regression"] = linear_model

    results.append({

        "Model": "Linear Regression",

        "Cross Validation RMSE": linear_rmse

    })

    # Decision Tree

    tree_pipeline = Pipeline([

        ("preprocessor", preprocessor),

        ("regressor", DecisionTreeRegressor(random_state=42))

    ])

    parameters = {

        "regressor__max_depth": [3, 5, 7, 10, None],

        "regressor__min_samples_split": [2, 5, 10],

        "regressor__min_samples_leaf": [1, 2, 4]

    }

    grid_search = GridSearchCV(

        tree_pipeline,

        parameters,

        cv=5,

        scoring="neg_root_mean_squared_error",

        n_jobs=-1

    )

    grid_search.fit(X_train, y_train)

    best_tree = grid_search.best_estimator_

    tree_rmse = -grid_search.best_score_

    models["Decision Tree"] = best_tree

    results.append({

        "Model": "Decision Tree",

        "Cross Validation RMSE": tree_rmse

    })

    # Compare models

    results_df = pd.DataFrame(results)

    print("\n========== CROSS VALIDATION RESULTS ==========")

    print(results_df)

    print("\nBest Decision Tree Parameters:")

    print(grid_search.best_params_)

    # Select best model

    best_name = results_df.loc[

        results_df["Cross Validation RMSE"].idxmin(),

        "Model"

    ]

    best_model = models[best_name]

    joblib.dump(

        best_model,

        MODEL_DIR / "student_model.pkl"

    )

    print("\nSelected Model:", best_name)

    print("Model saved successfully!")

    return best_model, models, results_df