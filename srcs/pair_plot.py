import numpy as np
import pandas as pd
import math

from srcs.utils import CourseDataset, load_courses, FILENAME, OUTPUT_PATH
from matplotlib import pyplot as plt

class PairPlot:

    def __init__(self, dataset: CourseDataset):

        self.headears: np.ndarray = dataset.headers
        self.features: np.ndarray = dataset.features
        self.houses: np.ndarray = dataset.houses
        self.distinct_house: list[str] = dataset.distinct_houses
        self.colors: list[str] = dataset.colors
        self.features_per_house: dict[str, any] = {}
        
    def reset_house_data(self):
        
        for house in self.distinct_house:
            self.features_per_house[house] = {
                "f1": [],
                "f2": [],
            }

    def create_pair_plot(self):
        
        num_of_features = self.features.shape[1]

        fig, axes = plt.subplots(
            num_of_features, 
            num_of_features, 
            figsize=(22, 10), 
            constrained_layout=True, 
            squeeze=False
        )

        for f1_idx in range(num_of_features):
            for f2_idx in range(num_of_features):
                self.reset_house_data()

                if (f2_idx > f1_idx):
                    break

                self._split_per_house(f1_idx, f2_idx)
                self._add_plot(f1_idx, f2_idx, axes)

        for idx, name in enumerate(self.headears):
            axes[0, idx].set_title(name, fontsize=9, rotation=35, ha="left", va="bottom")
            axes[idx, 0].set_ylabel(name, fontsize=9, rotation=0, ha="right", va="center")

        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            title="Houses",
            loc="center left",
            bbox_to_anchor=(1.01, 0.5),
            frameon=True,
        )
        plt.savefig(f"{OUTPUT_PATH}/pair_plot.png", dpi=150, bbox_inches="tight")

    def _add_plot(self, f1_idx: int, f2_idx: int, axes):

        for i, house in enumerate(self.features_per_house.keys()):

            v1 = self.features_per_house[house]["f1"]
            v2 = self.features_per_house[house]["f2"]
            color = self.colors[i]

            if (f1_idx == f2_idx):
                self._add_partial_hist(axes[f1_idx, f2_idx], v1, color, house)

            else:
                self._add_partial_scatter(
                    ax=axes[f1_idx, f2_idx],
                    v1=v1,
                    v2=v2,
                    color=color,
                    house=house
                )

                self._add_partial_scatter(
                    ax=axes[f2_idx, f1_idx],
                    v1=v2,
                    v2=v1,
                    color=color,
                    house=house
                )

    def _add_partial_scatter(self, ax, v1, v2, color, house):

        ax.scatter(
            v1,
            v2,
            color=color,
            label=house,
        )

    def _add_partial_hist(self, ax, v1, color, house):

        weights = 1 / len(v1) * np.ones(len(v1))

        ax.hist(
            v1,
            weights=weights,
            histtype="stepfilled",
            bins=10,
            color=color,
            edgecolor="none",
            label=house,
        )

    def _split_per_house(self, f1: int, f2: int):

        for i in range(len(self.features)):

            f1_item = self.features[i][f1]
            f2_item = self.features[i][f2]

            if math.isnan(f1_item) or math.isnan(f2_item):
                continue

            house = self.features_per_house.get(self.houses[i])
            house["f1"].append(f1_item)
            house["f2"].append(f2_item)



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
    
    try:
        dataset: CourseDataset = load_courses(FILENAME)
        scatter = PairPlot(dataset=dataset)
        scatter.create_pair_plot()

    except Exception as e:
        print("Error: ", e)

if __name__ == '__main__':
    main()
