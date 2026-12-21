import numpy as np
import pandas as pd
import math

from srcs.utils import CourseDataset, load_courses, FILENAME, OUTPUT_PATH
from matplotlib import pyplot as plt

class ScatterCourse:

    def __init__(self, dataset: CourseDataset):

        self.headears: np.ndarray = dataset.headers
        self.features: np.ndarray = dataset.features
        self.houses: np.ndarray = dataset.houses
        self.distinct_house: list[str] = dataset.distinct_houses
        self.course_corr: pd.DataFrame = dataset.df_features.corr().to_numpy()
        self.colors: list[str] = dataset.colors
        self.best_corr: list[tuple[int, int, float]] = []
        self.best_candidates: list[tuple[str, str, np.ndarray, np.ndarray]] = []

    def find_similar_courses(self):
        self._find_best_corr()
        self._clean_data_for_best_candidates()
        self._plot_similar_courses()

    def _find_best_corr(self):

        for i in range(len(self.course_corr)):

            for j in range(len(self.course_corr[i])):

                if i == j:
                    break

                curr_corr = self.course_corr[i][j]
                curr_corr_abs = abs(curr_corr)
                if curr_corr_abs > 0.95:
                    self.best_corr.append((i, j, curr_corr))

    def _clean_data_for_best_candidates(self):

        for f1_idx, f2_idx, corr in self.best_corr:
            self._clean_couple(f1_idx, f2_idx, corr)

    def _clean_couple(self, f1_idx: int, f2_idx: int, corr: float):

        data_per_house = {}
        for house in self.distinct_house:
            data_per_house[house] = {
                "clean_f1": [],
                "clean_f2": [],
            }

        for i in range(len(self.features)):

            f1_item = self.features[i][f1_idx]
            f2_item = self.features[i][f2_idx]
            if math.isnan(f1_item) or math.isnan(f2_item):
                continue

            data_per_house[self.houses[i]]["clean_f1"].append(f1_item)
            data_per_house[self.houses[i]]["clean_f2"].append(f2_item)

        h1: str = self.headears[f1_idx]
        h2: str = self.headears[f2_idx]
        self.best_candidates.append((h1, h2, data_per_house, corr))

    def _plot_similar_courses(self):

        to_display = len(self.best_candidates)
        if (to_display == 0):
            return
        
        fig, axes = plt.subplots(1, to_display, figsize=(22, 10), constrained_layout=True, squeeze=False)

        for i, (h1, h2, data_per_house, corr) in enumerate(self.best_candidates):
            
            ax = axes.flat[i]
            ax.set_title(f"Scatter {h1} vs {h2}")
            ax.set_xlabel(f"{h1} scores")
            ax.set_ylabel(f"{h2} scores")
            ax.text(
                0.80,
                0.95,
                f"r = {corr:.2f}",
                transform=ax.transAxes,
                va="top",
                ha="left",
            )
            
            for i, key in enumerate(data_per_house.keys()):
                ax.scatter(
                    data_per_house[key].get("clean_f1"), 
                    data_per_house[key].get("clean_f2"),
                    label=key,
                    color=self.colors[i],
                )

        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            title="Houses",
            loc="center left",
            bbox_to_anchor=(1.01, 0.5),
            frameon=True,
        )
        plt.savefig(f"{OUTPUT_PATH}/scatter.png", dpi=150, bbox_inches="tight")


def main():
    dataset: CourseDataset = load_courses(FILENAME)
    scatter = ScatterCourse(dataset=dataset)
    scatter.find_similar_courses()

if __name__ == '__main__':
    main()
