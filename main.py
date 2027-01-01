from src.data_loading import load_data, explore_data

from src.data_analysis import analyze_data

from src.data_preprocessing import preprocess_data

from src.model_training import train_models

from src.model_evaluation import (
    evaluate_models,
    feature_importance_analysis
)

from src.prediction import (
    get_student_input,
    predict_student_performance
)


def main():

    print("\n========================================")

    print(" STUDENT ACADEMIC PERFORMANCE PREDICTION")

    print("========================================")

    # STEP 1: Load Dataset

    data = load_data()

    if data is None:

        print("Dataset loading failed!")

        return

    explore_data(data)

    # STEP 2: Data Analysis

    analyze_data(data)

    # STEP 3: Preprocessing

    X_train, X_test, y_train, y_test, preprocessor = preprocess_data(data)

    # STEP 4: Model Training

    best_model, trained_models, results = train_models(

        X_train,

        y_train,

        preprocessor

    )

    # STEP 5: Model Evaluation

    evaluation_results = evaluate_models(

        trained_models,

        X_test,

        y_test

    )

    # STEP 6: Feature Importance

    feature_importance_analysis(

        best_model,

        X_test,

        y_test

    )

    # STEP 7: Dynamic Student Prediction

    print("\n========== NEW STUDENT PREDICTION ==========")

    student = get_student_input()

    predict_student_performance(student)

    print("\n========================================")

    print(" PROJECT EXECUTED SUCCESSFULLY!")

    print("========================================")


if __name__ == "__main__":

    main()