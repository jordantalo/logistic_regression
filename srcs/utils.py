from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import pandas as pd

FILENAME = "./datasets/dataset_train.csv"

OUTPUT_PATH = Path(__file__).resolve().parents[1] / "graphs"
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

@dataclass
class CourseDataset:
    houses: np.ndarray
    features: np.ndarray
    df_features: pd.DataFrame
    headers: np.ndarray
    distinct_houses: list[str]
    colors: list[str] = field(default_factory=lambda: ["orange", "blue", "red", "green"])


def load_courses(filename: str) -> CourseDataset:
    df = pd.read_csv(filename, index_col="Index")
    houses = df["Hogwarts House"].to_numpy()
    numeric_df = df.select_dtypes(include="number")
    return CourseDataset(
        houses=houses,
        features=numeric_df.to_numpy(),
        df_features=numeric_df,
        headers=numeric_df.columns.to_numpy(),
        distinct_houses=get_distinct_houses(houses),
    )                                   

def get_distinct_houses(houses: np.ndarray) -> list[str]:

        distinct_houses = []
        for house in houses:
            if house not in distinct_houses:
                distinct_houses.append(house)

        return distinct_houses