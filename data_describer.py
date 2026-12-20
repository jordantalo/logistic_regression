import pandas as pd
import numpy as np
import math

class DataDescriber:
    
    def __init__(self, filename: str):

        self.df: pd.DataFrame = pd.read_csv(filename, index_col='Index').select_dtypes(include="number")
        self.features: np.ndarray = self.df.iloc[:, :].to_numpy(dtype=float)
        self.features_name: list[str] = list(self.df.columns.values)
        self.description: dict[str, any] = {}

        self.count: int = 0
        self.mean: float = float("nan")
        self.std: float = float("nan")
        self.min: float = float("+inf")
        self.first_quartile: float = float("nan")
        self.second_quartile: float = float("nan")
        self.third_quartile: float = float("nan")
        self.max: float = float("-inf")
        
        self._describe()

    def _describe(self):

        for i in range(self.features.shape[1]):
            feature: np.ndarray = self.features[:, i]
            feature_name: str = self.features_name[i]
            self._add_feature_description(feature, feature_name)
            self._reset()

    def _add_feature_description(self, feature: np.ndarray, feature_name: str):

        sum: float = 0.0
        values: list[float] = []
        
        for raw_val in feature:

            val = float(raw_val)

            if math.isnan(val):
                continue

            self.count += 1
            sum += val

            if val > self.max:
                self.max = val

            if val < self.min:
                self.min = val

            values.append(val)

        if self.count == 0 or self.count == 1:
            self._set_nan()
            self._save(feature_name=feature_name)
            return

        self.mean = sum / self.count

        values.sort()

        self.first_quartile = self._get_quartile(q=0.25, values=values)
        self.second_quartile = self._get_quartile(q=0.5, values=values)
        self.third_quartile = self._get_quartile(q=0.75, values=values)

        self._get_std(values)
        self._save(feature_name)

    def _get_quartile(self, q: float, values: list[float]):

        if self.count == 1:
            return (values[0])

        pos = q * (self.count - 1)
        lo = math.floor(pos)
        hi = math.ceil(pos)

        if lo == hi:
            return values[int(pos)]

        frac = pos - lo
        return values[lo] + (values[hi] - values[lo]) * frac

    def _set_nan(self):
        self.min = float("nan")
        self.max = float("nan")
        self.mean = float("nan")
        self.std = float("nan")
        self.first_quartile = float("nan")
        self.second_quartile = float("nan")
        self.third_quartile = float("nan")


    def _get_std(self, values: list[float]) -> float:

        std_sum: float = 0.0

        if self.count == 1:
            return float("nan")

        for i in range(self.count):
            xi: float = values[i]
            std_sum += (xi - self.mean) ** 2

        self.std = math.sqrt(std_sum / (self.count - 1))

    def _save(self, feature_name: str):
        
        feature_description = {
            "Count": self.count,
            "Mean": self.mean,
            "Std": self.std,
            "Min": self.min,
            "25%": self.first_quartile,
            "50%": self.second_quartile,
            "75%": self.third_quartile,
            "Max": self.max,
        }

        self.description[feature_name] = feature_description

    def _reset(self):
        self.count = 0
        self.mean = float("nan")
        self.std = float("nan")
        self.min = float("+inf")
        self.first_quartile = float("nan")
        self.second_quartile = float("nan")
        self.third_quartile = float("nan")
        self.max = float("-inf")

    def display_describe(self):

        headers = [""]
        rows = []
        my_dict: dict = self.description[self.features_name[0]]

        keys = list(my_dict.keys())
        headers.extend(self.description.keys())

        for key in keys:
            row = [key]
            row.extend([self.description[name][key] for name in self.features_name])
            row = tuple(row)
            rows.append(row)

        n_cols = min(len(headers), 7)
        is_more_cols = len(headers) > 7
        col_widths = []

        for i in range(n_cols):
            max_w = len(str(headers[i]))
            for r in rows:
                if i >= len(r):
                    continue
                item = r[i]
                cell = str(item) if isinstance(item, str) else f"{item:.3f}"
                if len(cell) > max_w:
                    max_w = len(cell)
            col_widths.append(max(max_w, 6))

        # En-tête
        for i in range(n_cols):
            w = col_widths[i]
            print(f"{str(headers[i]):>{w}}", end="  ")
        if is_more_cols:
            print(f"{'...':>{5}}", end="")
        print()

        # Lignes
        for r in rows:
            for i in range(n_cols):
                w = col_widths[i]
                item = r[i]
                if isinstance(item, str):
                    print(f"{item:>{w}}", end="  ")
                else:
                    print(f"{item:>{w}.3f}", end="  ")
            if is_more_cols:
                print(f"{'...':>{5}}", end="")
            print()