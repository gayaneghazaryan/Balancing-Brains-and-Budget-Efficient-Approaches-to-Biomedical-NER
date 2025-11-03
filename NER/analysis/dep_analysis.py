"""
Tool for analyzing the generated dependency parsing tags.
"""
from collections import Counter, defaultdict
from contextlib import redirect_stdout
import os
from pathlib import Path


def analyze_dependency_frequencies(file_path):
    """
    Count how often each dependency label appears.
    """
    dep_counter = Counter()
    with open(file_path, encoding="utf-8") as f:
        for line in f:
            if line.strip() == "":
                continue
            _, dep = line.strip().split("\t")
            dep_counter[dep] += 1
    return dep_counter


def word_per_dep(file_path):
    """
    Collect the most common words per dependency label.
    """
    dep_words = defaultdict(Counter)
    with open(file_path, encoding="utf-8") as f:
        for line in f:
            if line.strip() == "":
                continue
            word, dep = line.strip().split("\t")
            dep_words[dep][word] += 1
    return dep_words


def get_sentences(file_path):
    """
    Group tokens into sentences based on empty lines.
    """
    sentences = []
    current = []
    with open(file_path, encoding="utf-8") as f:
        for line in f:
            if line.strip() == "":
                if current:
                    sentences.append(current)
                    current = []
            else:
                current.append(line.strip().split("\t"))
        if current:
            sentences.append(current)
    return sentences


def get_dep_structures(sentences):
    """
    Extract sequences of dependency labels per sentence.
    """
    return [" ".join(dep for _, dep in sent) for sent in sentences]


def analyze_dep_sentences(sentences, name):
    dep_structs = get_dep_structures(sentences)
    dep_freq = Counter(dep for struct in dep_structs for dep in struct.split())

    print(f"\n===== Analysis for {name.upper()} =====")
    print(f"Total sentences: {len(sentences)}")
    print("Top 10 dependency labels:")
    for dep, count in dep_freq.most_common(10):
        print(f"  {dep}: {count}")
    print("Example dependency structure:")
    if dep_structs:
        print(f"  {dep_structs[0]}")


def read_dep_tagged_sentences(file_path):
    return get_sentences(file_path)


def main():
    os.makedirs("data_analysis_output", exist_ok=True)
    with open("data_analysis_output/dep_analysis_log.txt", "w", encoding="utf-8") as log_file:
        with redirect_stdout(log_file):
            base_path = Path("../data-disease")
            datasets = {
                "train": base_path / "word_dep_train.txt",
                "dev": base_path / "word_dep_dev.txt",
                "test": base_path / "word_dep_test.txt",
                "merged": base_path / "word_dep_all.txt"
            }

            for name, path in datasets.items():
                if not path.exists():
                    print(f"Skipping {name}: file not found")
                    continue
                sentences = get_sentences(path)
                analyze_dep_sentences(sentences, name)


if __name__ == "__main__":
    main()
