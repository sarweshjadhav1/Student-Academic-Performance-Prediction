import pandas as pd
from pathlib import Path


# Get the project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Define dataset path
DATASET_PATH = BASE_DIR / "dataset" / "student_data.csv"


# Function to load dataset
def load_data():

    try:
        data = pd.read_csv(DATASET_PATH, sep=";")

        print("\nDataset loaded successfully!")

        return data

    except FileNotFoundError:

        print("Error: Dataset file not found!")

        return None


# Function to display dataset information
def explore_data(data):

    if data is None:
        return

    print("\n========== FIRST 5 RECORDS ==========")

    print(data.head())

    print("\n========== DATASET SHAPE ==========")

    print(data.shape)

    print("\n========== COLUMN NAMES ==========")

    print(data.columns.tolist())

    print("\n========== DATASET INFORMATION ==========")

    data.info()

    print("\n========== MISSING VALUES ==========")

    print(data.isnull().sum())


# Main execution
if __name__ == "__main__":

    student_data = load_data()

    explore_data(student_data)