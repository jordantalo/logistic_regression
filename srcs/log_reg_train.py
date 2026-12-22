import numpy as np
import pandas as pd
import math

from srcs.utils import CourseDataset, load_courses, FILENAME

ITER = 1
LEARNING_RATE = 0.1

class LogisticRegression:
    
    def __init__(self, dataset: CourseDataset):
        self.features: pd.DataFrame = dataset.df_features
        self.houses: np.ndarray = dataset.houses
        self.distinct_house: list[str] = dataset.distinct_houses
        self.iteration: int = ITER
        self.learning_rate: float = LEARNING_RATE

        self.df_selected_features: pd.DataFrame = self.features[[
            'Astronomy',
            'Herbology',
            'Divination',
            'Muggle Studies',
            'Ancient Runes',
            'History of Magic',
            'Transfiguration',
            'Charms',
            'Flying',
        ]]

        self.selected_headears: np.ndarray = self.df_selected_features.columns.to_numpy()
        self.selected_features: np.ndarray = self.df_selected_features.to_numpy()
        self.X_norm: np.ndarray = np.zeros((self.selected_features.shape[0], self.selected_features.shape[1] + 1))
        self.Thetas: np.ndarray = np.zeros(self.selected_features.shape[1] + 1)
        self.norm_param: dict[str, any] = {}

        self.norm_features()

    def norm_features(self):

        self.X_norm[:, 0] = np.ones(self.selected_features.shape[0])

        for i, header in enumerate(self.selected_headears):

            v = self.selected_features[:, i]
            mean = np.nanmean(v)
            std = np.nanstd(v)

            if std == 0.0:
                std = 1.0

            norm_v = (v - mean) / std
            self.X_norm[:, i + 1] = np.nan_to_num(norm_v, nan=0.0)

            self.norm_param[header] = (mean, std)

    def start_gradient_descent(self):

        for _ in range(self.iteration):

            self.apply_gradient()

    def f(self):
        pass

    def apply_gradient(self):
        pass





def main():
    dataset: CourseDataset = load_courses(FILENAME)
    log_reg: LogisticRegression = LogisticRegression(dataset=dataset)
    log_reg.start_gradient_descent()


if __name__ == '__main__':
    main()