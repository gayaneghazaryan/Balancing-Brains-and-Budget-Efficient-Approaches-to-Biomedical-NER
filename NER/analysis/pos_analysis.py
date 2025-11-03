"""
Tool for analyzing the generated part-of-speech tags.
"""
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from pathlib import Path
import os


def read_pos_tagged_sentences(filepath):
    with open(filepath, encoding="utf-8") as f:
        raw_lines = f.read().strip().split("\n")

    sentences = []
    current = []

    for line in raw_lines:
        line = line.strip()
        if not line:
            if current:
                sentences.append(current)
                current = []
        elif '\t' in line:
            word, pos = map(str.strip, line.split('\t'))
            current.append((word, pos))

    if current:
        sentences.append(current)

    return sentences


def pos_tag_distribution(sentences):
    pos_counts = Counter()
    for sent in sentences:
        for _, pos in sent:
            pos_counts[pos] += 1
    return pos_counts


def token_pos_ambiguity(sentences):
    token_to_pos = defaultdict(set)
    for sent in sentences:
        for word, pos in sent:
            token_to_pos[word.lower()].add(pos)
    return {token: tags for token, tags in token_to_pos.items() if len(tags) > 1}


def feature_by_pos(sentences):
    feature_counts = defaultdict(lambda: defaultdict(int))
    for sent in sentences:
        for word, pos in sent:
            if word.isupper():
                feature_counts[pos]["is_upper"] += 1
            if any(c.isupper() for c in word):
                feature_counts[pos]["contains_upper"] += 1
            if word.istitle():
                feature_counts[pos]["is_title"] += 1
            if any(c.isdigit() for c in word):
                feature_counts[pos]["has_digit"] += 1
            if "-" in word:
                feature_counts[pos]["has_hyphen"] += 1
            if any(c in word for c in ".,;:!?()[]{}'\"-"):
                feature_counts[pos]["has_punctuation"] += 1
            if any(c in word for c in ".,;:!?()[]{}'\"") and "-" not in word:
                feature_counts[pos]["has_punctuation_wo_hyphen"] += 1
            feature_counts[pos]["total"] += 1
    return feature_counts


def analyze_pos_sentences(sentences, dataset_name):
    print(f"\n===== POS TAG ANALYSIS: {dataset_name.upper()} =====")

    print(f"Total sentences: {len(sentences)}")
    print(f"Total tokens: {sum(len(s) for s in sentences)}")

    dist = pos_tag_distribution(sentences)
    print("\nPOS Tag Distribution:")
    for tag, count in dist.most_common():
        print(f"  {tag}: {count}")

    ambiguity = token_pos_ambiguity(sentences)
    print(f"\nTokens with POS ambiguity: {len(ambiguity)}")
    for word, tags in list(ambiguity.items())[:20]:
        print(f"  {word}: {', '.join(sorted(tags))}")

    features = feature_by_pos(sentences)
    print("\nToken features divided by POS tag:")
    for pos in features:
        print(f"\nPOS: {pos}")
        for feat in features[pos]:
            if feat != "total":
                total = features[pos]["total"]
                count = features[pos][feat]
                pct = count / total * 100 if total > 0 else 0
                print(f"  {feat}: {count} ({pct:.1f}%)")


def main():
    os.makedirs("data_analysis_output", exist_ok=True)
    with open("data_analysis_output/pos_analysis_log.txt", "w", encoding="utf-8") as log_file:
        with redirect_stdout(log_file):
            base_path = Path("../data-disease")
            datasets = {
                "train": base_path / "word_pos_tags_train.txt",
                "dev": base_path / "word_pos_tags_dev.txt",
                "test": base_path / "word_pos_tags_test.txt"
            }

            all_sentences = []

            for name, path in datasets.items():
                sentences = read_pos_tagged_sentences(path)
                all_sentences.extend(sentences)
                analyze_pos_sentences(sentences, name)

            analyze_pos_sentences(all_sentences, "merged")


if __name__ == "__main__":
    main()
