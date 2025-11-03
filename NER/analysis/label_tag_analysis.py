"""
Tool for aggregating analysis data concerning POS and DEP tags.
"""
import pandas as pd
from pathlib import Path


def main():
    file_path = Path("../data-disease/word_pos_dep_label_all.txt")

    if not file_path.exists():
        print("File not found.")
        return

    df = pd.read_csv(file_path, sep="\\t", names=["word", "pos", "dep", "label"], engine="python")

    with open("data_analysis_output/label_tag_analysis_log.txt", "w", encoding="utf-8") as log:
        log.write("=== Sample Data ===\n")
        log.write(str(df.head()) + "\n\n")

        log.write("=== Label Distribution (Counts and %) ===\n")
        label_counts = df["label"].value_counts()
        label_percent = df["label"].value_counts(normalize=True) * 100
        log.write(str(pd.concat([label_counts, label_percent.rename("percent")], axis=1)) + "\n\n")

        log.write("=== POS Tag Distribution (Counts and %) ===\n")
        pos_counts = df["pos"].value_counts()
        pos_percent = df["pos"].value_counts(normalize=True) * 100
        log.write(str(pd.concat([pos_counts, pos_percent.rename("percent")], axis=1)) + "\n\n")

        log.write("=== Dependency Label Distribution (Counts and %) ===\n")
        dep_counts = df["dep"].value_counts()
        dep_percent = df["dep"].value_counts(normalize=True) * 100
        log.write(str(pd.concat([dep_counts, dep_percent.rename("percent")], axis=1)) + "\n\n")

        log.write("=== Label by POS Tag (Counts) ===\n")
        pos_label = df.groupby(["pos", "label"]).size().unstack(fill_value=0)
        log.write(str(pos_label.sort_index()) + "\n\n")

        log.write("=== Label by POS Tag (Percent within POS) ===\n")
        pos_label_percent = pos_label.div(pos_label.sum(axis=1), axis=0) * 100
        log.write(str(pos_label_percent.round(2).sort_index()) + "\n\n")

        log.write("=== Label by Dependency (Counts) ===\n")
        dep_label = df.groupby(["dep", "label"]).size().unstack(fill_value=0)
        log.write(str(dep_label.sort_index()) + "\n\n")

        log.write("=== Label by Dependency (Percent within DEP) ===\n")
        dep_label_percent = dep_label.div(dep_label.sum(axis=1), axis=0) * 100
        log.write(str(dep_label_percent.round(2).sort_index()) + "\n\n")

        log.write("=== POS by Dependency (Counts) ===\n")
        pos_dep = df.groupby(["pos", "dep"]).size().unstack(fill_value=0)
        log.write(str(pos_dep.sort_index()) + "\n\n")

        log.write("=== POS by Dependency (Percent within POS) ===\n")
        pos_dep_percent = pos_dep.div(pos_dep.sum(axis=1), axis=0) * 100
        log.write(str(pos_dep_percent.round(2).sort_index()) + "\n\n")


if __name__ == "__main__":
    main()
