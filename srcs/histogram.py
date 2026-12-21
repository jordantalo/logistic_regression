import pandas as pd
import numpy as np
import math

from matplotlib import pyplot as plt
from .utils import CourseDataset, load_courses, FILENAME, OUTPUT_PATH

class Histogram:

    def __init__(self, course_dataset: CourseDataset):
        
        self.colors: list[str] = course_dataset.colors
        self.houses: np.ndarray = course_dataset.houses
        self.features: np.ndarray = course_dataset.features
        self.headers: np.ndarray = course_dataset.headers
        self.distinct_houses: dict[str, any] = self._get_distinct_houses()

    def _get_distinct_houses(self) -> list[str]:

        distinct_houses = {}
        for house in self.houses:
            if house not in distinct_houses.keys():
                distinct_houses[house] = {
                    "data": [],
                    "count": 0,
                }

        return distinct_houses

    def prepare_data(self):

        row = 3
        col = 5

        fig, axes = plt.subplots(row, col, figsize=(22, 10), constrained_layout=True)
        num_fig = self.features.shape[1]
        available_slots = row * col
        empty_slots = available_slots - num_fig

        for i in range(num_fig):

            self._split_data_between_houses(self.features[:, i])
            self._plot_course_data(axes.flat[i], str(self.headers[i]))
            self.reset_data()

        for i in range(empty_slots):
            axes.flat[num_fig + i].set_visible(False)

        fig.suptitle("Score course distribution between Hogwarts houses")

        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            title="Houses",
            loc="center left",
            bbox_to_anchor=(1.01, 0.5),
            frameon=True,
        )
        plt.savefig(f"{OUTPUT_PATH}/histogram.png", dpi=150, bbox_inches="tight")

    def reset_data(self):

        for house in self.distinct_houses.keys():
            self.distinct_houses[house] = {
                "data": [],
                "count": 0,
            }

    def _split_data_between_houses(self, feature: np.ndarray):

        for i, item in enumerate(feature):
            if math.isnan(item):
                continue

            house_name = self.houses[i]
            if pd.isna(house_name):
                continue

            house_data = self.distinct_houses[str(house_name)]
            house_data["data"].append(float(item))
            house_data["count"] += 1

        for i, house in enumerate(self.distinct_houses.keys()):
            
            house_dict = self.distinct_houses[house]
            count = house_dict.get("count")
            if count == 0:
                continue
            
            house_dict["weights"] = 1 / count * np.ones(count)
            house_dict["color"] = self.colors[i]

    def _plot_course_data(self, ax: any, title: str):

        for house in self.distinct_houses.keys():

            house_dict = self.distinct_houses[house]
            ax.hist(
                house_dict["data"],
                weights=house_dict["weights"],
                histtype="stepfilled",
                bins=10,
                color=house_dict["color"],
                edgecolor="none",
                alpha=0.5,
                label=house,
            )
            ax.set_title(title)
            ax.set_ylabel('Population (%)')
            ax.set_xlabel('Student scores')

def main():

    try:
        course_dataset = load_courses(filename=FILENAME)
        histo = Histogram(course_dataset=course_dataset)
        histo.prepare_data()

    except Exception as e:
        print("Error: ", e)

if __name__ == '__main__':
    main()
