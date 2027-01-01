import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = BASE_DIR / "outputs" / "visualizations"


def statistical_analysis(data):

    print("\n========== STATISTICAL SUMMARY ==========")

    print(data.describe())

    print("\n========== GRADE STATISTICS ==========")

    print("Mean:", data["G3"].mean())

    print("Median:", data["G3"].median())

    print("Mode:", data["G3"].mode()[0])

    print("Standard Deviation:", data["G3"].std())

    print("Variance:", data["G3"].var())


def detect_outliers(data):

    Q1 = data["G3"].quantile(0.25)

    Q3 = data["G3"].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR

    upper_limit = Q3 + 1.5 * IQR

    outliers = data[
        (data["G3"] < lower_limit) |
        (data["G3"] > upper_limit)
    ]

    print("\n========== OUTLIER ANALYSIS ==========")

    print("Lower Limit:", lower_limit)

    print("Upper Limit:", upper_limit)

    print("Number of Outliers:", len(outliers))


def create_visualizations(data):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")

    # 1. Grade Distribution

    plt.figure(figsize=(8, 5))

    sns.histplot(data["G3"], bins=15, kde=True)

    plt.title("Distribution of Final Student Grades")

    plt.xlabel("Final Grade")

    plt.ylabel("Number of Students")

    plt.savefig(OUTPUT_DIR / "grade_distribution.png")

    plt.close()


    # 2. Study Time vs Final Grade

    plt.figure(figsize=(8, 5))

    sns.boxplot(x="studytime", y="G3", data=data)

    plt.title("Study Time vs Final Grade")

    plt.xlabel("Study Time")

    plt.ylabel("Final Grade")

    plt.savefig(OUTPUT_DIR / "studytime_vs_grade.png")

    plt.close()


    # 3. Absences vs Final Grade

    plt.figure(figsize=(8, 5))

    sns.scatterplot(
        x="absences",
        y="G3",
        data=data
    )

    plt.title("Absences vs Final Grade")

    plt.savefig(OUTPUT_DIR / "absences_vs_grade.png")

    plt.close()


    # 4. Gender Distribution

    plt.figure(figsize=(6, 5))

    sns.countplot(x="sex", data=data)

    plt.title("Gender Distribution")

    plt.savefig(OUTPUT_DIR / "gender_distribution.png")

    plt.close()


    # 5. Correlation Heatmap

    numerical_data = data.select_dtypes(include="number")

    plt.figure(figsize=(12, 8))

    sns.heatmap(
        numerical_data.corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )

    plt.title("Correlation Heatmap")

    plt.savefig(OUTPUT_DIR / "correlation_heatmap.png")

    plt.close()

    print("\nVisualizations saved successfully!")


def analyze_data(data):

    statistical_analysis(data)

    detect_outliers(data)

    create_visualizations(data)