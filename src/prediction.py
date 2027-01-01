import joblib
import pandas as pd

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "student_model.pkl"


def get_student_input():

    print("\n========== ENTER STUDENT DETAILS ==========")

    student = {}

    categorical_features = {

        "school": ["GP", "MS"],
        "sex": ["F", "M"],
        "address": ["U", "R"],
        "famsize": ["LE3", "GT3"],
        "Pstatus": ["T", "A"],
        "Mjob": ["teacher", "health", "services", "at_home", "other"],
        "Fjob": ["teacher", "health", "services", "at_home", "other"],
        "reason": ["home", "reputation", "course", "other"],
        "guardian": ["mother", "father", "other"],
        "schoolsup": ["yes", "no"],
        "famsup": ["yes", "no"],
        "paid": ["yes", "no"],
        "activities": ["yes", "no"],
        "nursery": ["yes", "no"],
        "higher": ["yes", "no"],
        "internet": ["yes", "no"],
        "romantic": ["yes", "no"]

    }

    numerical_features = {

        "age": (15, 22),
        "Medu": (0, 4),
        "Fedu": (0, 4),
        "traveltime": (1, 4),
        "studytime": (1, 4),
        "failures": (0, 4),
        "famrel": (1, 5),
        "freetime": (1, 5),
        "goout": (1, 5),
        "Dalc": (1, 5),
        "Walc": (1, 5),
        "health": (1, 5),
        "absences": (0, 93)

    }

    for feature, options in categorical_features.items():

        while True:

            value = input(
                f"{feature} {options}: "
            ).strip()

            if value in options:

                student[feature] = value
                break

            print("Invalid input. Try again.")

    for feature, limits in numerical_features.items():

        while True:

            try:

                value = int(input(f"{feature}: "))

                if limits[0] <= value <= limits[1]:

                    student[feature] = value
                    break

                print("Value outside allowed range.")

            except ValueError:

                print("Please enter a valid integer.")

    return student


def predict_student_performance(student_details):

    model = joblib.load(MODEL_PATH)

    student_df = pd.DataFrame([student_details])

    prediction = model.predict(student_df)[0]

    prediction = max(0, min(20, prediction))

    print("\n========== PREDICTION RESULT ==========")

    print("Predicted Final Grade:", round(prediction, 2), "/ 20")

    if prediction >= 16:

        print("Performance: Excellent")

    elif prediction >= 12:

        print("Performance: Good")

    elif prediction >= 10:

        print("Performance: Average")

    else:

        print("Performance: Needs Improvement")

    return prediction


if __name__ == "__main__":

    student = get_student_input()

    predict_student_performance(student)