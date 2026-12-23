import numpy as np
import pandas as pd
import json

from srcs.utils import CourseDataset, load_courses, TEST_FILENAME, OUTPUT_PATH_RESULTS, WEIGHTS_FILENAME

class TestLogReg:

    def __init__(self, dataset: CourseDataset):
        self.df_selected_features = dataset.df_selected_features
        self.selected_features: np.ndarray = self.df_selected_features.to_numpy()
        self.X_norm: np.ndarray = np.zeros((self.selected_features.shape[0], self.selected_features.shape[1] + 1))
        self.house_weights: dict[str, any] = {}
        self.predictions: list[str] = []

        self._load_weights()
        self._norm_features()

    def _norm_features(self):

        self.X_norm[:, 0] = np.ones(self.selected_features.shape[0])
    
        for i, (mean, std) in enumerate(self.house_weights["norm_param"]):
            v = self.selected_features[:, i]
            norm_v = (v - mean) / std
            self.X_norm[:, i + 1] = np.nan_to_num(norm_v, nan=0.0)

    def _load_weights(self):

        with open(f"{OUTPUT_PATH_RESULTS}/{WEIGHTS_FILENAME}", 'r') as f:
            self.house_weights = json.load(f)

        for house in self.house_weights["houses"]:

            house_weights = self.house_weights[house]
            weights = house_weights["weights"]
            weights = np.array(weights, dtype=float)
            house_weights["weights"] = weights

    def f(self, thetas: np.ndarray, X_norm: np.ndarray) -> float:
            
            z = np.sum(thetas.T * X_norm)
            return (1 / (1 + np.exp(-z)))

    def predict(self):

        for i in range(len(self.X_norm)):

            Y_max = {
                "house": "",
                "Y": 0.0,
            }

            for house in self.house_weights["houses"]:
                weights: np.ndarray = self.house_weights[house]["weights"]
                Y_predict = self.f(weights, self.X_norm[i])

                if Y_predict > Y_max["Y"]:
                    Y_max["house"] = house
                    Y_max["Y"] = Y_predict

            self.predictions.append(Y_max["house"])
            Y_max["Y"] = 0.0

    def save(self):
        df: pd.DataFrame = pd.DataFrame({'Hogwarts House': self.predictions})
        df.index.name = "Index"
        df.to_csv(f"{OUTPUT_PATH_RESULTS}/houses.csv")

def main():
    
    try:
        dataset: CourseDataset = load_courses(TEST_FILENAME)
        test_logreg = TestLogReg(dataset=dataset)
        test_logreg.predict()
        test_logreg.save()

    except Exception as e:
        print("Error: ", e)

if __name__ == '__main__':
    main()