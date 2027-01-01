import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.inspection import permutation_importance


BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = BASE_DIR / "outputs" / "visualizations"


def evaluate_models(models, X_test, y_test):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    evaluation_results = []

    for name, model in models.items():

        predictions = model.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)

        mse = mean_squared_error(y_test, predictions)

        rmse = np.sqrt(mse)

        r2 = r2_score(y_test, predictions)

        print("\n==========", name, "==========")

        print("MAE:", round(mae, 2))

        print("MSE:", round(mse, 2))

        print("RMSE:", round(rmse, 2))

        print("R2 Score:", round(r2, 4))

        evaluation_results.append({

            "Model": name,

            "MAE": mae,

            "MSE": mse,

            "RMSE": rmse,

            "R2 Score": r2

        })

        # Actual vs Predicted

        plt.figure(figsize=(8, 5))

        plt.scatter(y_test, predictions, alpha=0.7)

        plt.plot([0, 20], [0, 20], linestyle="--")

        plt.xlabel("Actual Grades")

        plt.ylabel("Predicted Grades")

        plt.title(f"Actual vs Predicted - {name}")

        plt.savefig(

            OUTPUT_DIR / f"{name.replace(' ', '_')}_comparison.png"

        )

        plt.close()

        # Residual Plot

        residuals = y_test - predictions

        plt.figure(figsize=(8, 5))

        plt.scatter(predictions, residuals, alpha=0.7)

        plt.axhline(y=0, linestyle="--")

        plt.xlabel("Predicted Grades")

        plt.ylabel("Residuals")

        plt.title(f"Residual Plot - {name}")

        plt.savefig(

            OUTPUT_DIR / f"{name.replace(' ', '_')}_residuals.png"

        )

        plt.close()

        # Sample predictions

        comparison = pd.DataFrame({

            "Actual Grade": y_test.values,

            "Predicted Grade": np.round(predictions, 2)

        })

        print("\nSample Predictions:")

        print(comparison.head(10))

    # Save evaluation results

    results_df = pd.DataFrame(evaluation_results)

    results_df.to_csv(

        OUTPUT_DIR / "model_evaluation_results.csv",

        index=False

    )

    print("\nEvaluation results saved successfully!")

    return results_df


def feature_importance_analysis(model, X_test, y_test):

    result = permutation_importance(

        model,

        X_test,

        y_test,

        n_repeats=10,

        random_state=42,

        scoring="neg_root_mean_squared_error",

        n_jobs=-1

    )

    importance_df = pd.DataFrame({

        "Feature": X_test.columns,

        "Importance": result.importances_mean

    })

    importance_df = importance_df.sort_values(

        by="Importance",

        ascending=False

    )

    print("\n========== FEATURE IMPORTANCE ==========")

    print(importance_df.head(15))

    importance_df.to_csv(

        OUTPUT_DIR / "feature_importance.csv",

        index=False

    )

    plt.figure(figsize=(10, 7))

    top_features = importance_df.head(15).sort_values(

        by="Importance"

    )

    plt.barh(

        top_features["Feature"],

        top_features["Importance"]

    )

    plt.xlabel("Permutation Importance")

    plt.title("Top 15 Important Student Features")

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR / "feature_importance.png"

    )

    plt.close()

    print("\nFeature importance analysis completed!")