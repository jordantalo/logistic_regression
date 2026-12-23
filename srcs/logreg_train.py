import numpy as np
import pandas as pd
import json

from srcs.utils import CourseDataset, load_courses, FILENAME, OUTPUT_PATH_RESULTS, WEIGHTS_FILENAME

ITER = 1000
SAVE_COST = 100
LEARNING_RATE = 0.5

class LogisticRegression:
    
    def __init__(self, dataset: CourseDataset):
        self.features: pd.DataFrame = dataset.df_features
        self.houses: np.ndarray = dataset.houses
        self.distinct_house: list[str] = dataset.distinct_houses
        self.iteration: int = ITER
        self.learning_rate: float = LEARNING_RATE
        self.df_selected_features: pd.DataFrame = dataset.df_selected_features
        self.selected_headears: np.ndarray = self.df_selected_features.columns.to_numpy()
        self.selected_features: np.ndarray = self.df_selected_features.to_numpy()
        self.X_norm: np.ndarray = np.zeros((self.selected_features.shape[0], self.selected_features.shape[1] + 1))
        self.Y_house: dict[str, any] = {}
        self.Thetas: np.ndarray = np.zeros(self.selected_features.shape[1] + 1)
        self.norm_param: list[tuple[any, any]] = []
        self.cost_history: list[float] = []
        self.final_weights: dict[str, any] = {}

        self._norm_features()
        self._prepare_Y_vectors()

    def _reset(self):
        self.Thetas = np.zeros(self.selected_features.shape[1] + 1)
        self.cost_history = []

    def _prepare_Y_vectors(self):

        for house in self.distinct_house:
            self.Y_house[house] = np.zeros(len(self.houses))

        for i, f_house in enumerate(self.houses):
            for house in self.distinct_house:
                val = 0
                if house == f_house:
                    val = 1
                self.Y_house[house][i] = val

    def _norm_features(self):

        self.X_norm[:, 0] = np.ones(self.selected_features.shape[0])

        for i in range(len(self.selected_headears)):

            v = self.selected_features[:, i]
            mean = np.nanmean(v)
            std = np.nanstd(v)

            if std == 0.0:
                std = 1.0

            norm_v = (v - mean) / std
            self.X_norm[:, i + 1] = np.nan_to_num(norm_v, nan=0.0)

            self.norm_param.append((float(mean), float(std)))

    def partial_cost(self, Y_i: float, X_norm_i: np.ndarray, Thetas: np.ndarray):
        h_xi: float = self.f(thetas=Thetas, X_norm=X_norm_i)
        partial_cost: float = Y_i * np.log(h_xi) + (1 - Y_i) * np.log(1 - h_xi)
        return partial_cost

    def f(self, thetas: np.ndarray, X_norm: np.ndarray) -> float:

        z = np.sum(thetas.T * X_norm)
        return (1 / (1 + np.exp(-z)))

    def start_gradient_descent(self):
        
        for house in self.Y_house.keys():
            Y: np.ndarray = self.Y_house[house]
        
            for i in range(self.iteration):
                save = False
                if (i % SAVE_COST == 0):
                    save = True
                self.apply_gradient(Y, save)

            self._save_house_weights(house)
            self._reset()

        self._save()

    def _save_house_weights(self, house: str):

        weights: list[float] = []

        for i in range (len(self.Thetas)):
            weights.append(self.Thetas[i])

        self.final_weights[house] = {
            "weights": weights,
            "costs": self.cost_history,
        }

    def _save(self):

        self.final_weights["norm_param"] = self.norm_param
        self.final_weights["houses"] = self.distinct_house

        with open(f"{OUTPUT_PATH_RESULTS}/{WEIGHTS_FILENAME}", 'w+', encoding="utf-8") as f:
            json.dump(self.final_weights, f, indent=2)

    def apply_gradient(self, Y: np.ndarray, save: bool):

        m: int = len(Y)
        dj_dw = np.zeros(len(self.X_norm[0]))
        cost = 0

        for i in range(m):
            h_xi = self.f(self.Thetas, self.X_norm[i])
            dj_dw += (h_xi - Y[i]) * self.X_norm[i]
            if save:
                cost += self.partial_cost(Y[i], self.X_norm[i], self.Thetas)

        dj_dw = self.learning_rate * (1 / m) * dj_dw
        self.Thetas -= dj_dw

        if save:
            self.cost_history.append(float(- (1 / m) * cost))

def main():

    try:
        dataset: CourseDataset = load_courses(FILENAME)
        log_reg: LogisticRegression = LogisticRegression(dataset=dataset)
        log_reg.start_gradient_descent()

    except Exception as e:
        print("Error: ", e)

if __name__ == '__main__':
    main()