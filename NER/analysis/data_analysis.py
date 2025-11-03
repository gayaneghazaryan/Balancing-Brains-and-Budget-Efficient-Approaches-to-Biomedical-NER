'''
Tool for analyzing the dataset, i.e. label distribution, span lengths, token features, etc.
'''
from collections import Counter, defaultdict
from contextlib import redirect_stdout
import os
import pandas as pd
from pathlib import Path


def read_sentences(filepath):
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
        elif '\t|' in line:
            word, label = map(str.strip, line.split('|'))
            current.append((word, label))

    if current:
        sentences.append(current)

    return sentences


def analyze_format(sentences):
    invalid_lines = []
    for sent in sentences:
        for word, label in sent:
            if label not in {"O", "B-DISEASE", "I-DISEASE"}:
                invalid_lines.append((word, label))
    return invalid_lines


def analyze_bio_consistency(sentences):
    invalid_bio = []
    for sent in sentences:
        previous = "O"
        for i, (word, label) in enumerate(sent):
            base = label.split("-")[0]
            if base == "I" and previous not in {"B", "I"}:
                invalid_bio.append(sent)
                break
            previous = base
    return invalid_bio


def get_label_distribution(sentences):
    labels = [label for sent in sentences for _, label in sent]
    return Counter(labels)


def compute_span_lengths(sentences):
    span_lengths = []
    for sent in sentences:
        current_length = 0
        active = False
        for _, label in sent:
            base = label.split("-")[0]
            if base == "B":
                if active and current_length > 0:
                    span_lengths.append(current_length)
                current_length = 1
                active = True
            elif base == "I" and active:
                current_length += 1
            else:
                if active and current_length > 0:
                    span_lengths.append(current_length)
                active = False
                current_length = 0
        if active and current_length > 0:
            span_lengths.append(current_length)
    return span_lengths


def token_feature_stats(sentences):
    feature_labels = defaultdict(lambda: defaultdict(int))

    for sent in sentences:
        for word, label in sent:
            base = label.split("-")[0]
            if word.isupper():
                feature_labels["is_upper"][base] += 1
            if any(c.isupper() for c in word):
                feature_labels["contains_upper"][base] += 1
            if word.istitle():
                feature_labels["is_title"][base] += 1
            if any(c.isdigit() for c in word):
                feature_labels["has_digit"][base] += 1
            if "-" in word:
                feature_labels["has_hyphen"][base] += 1
            if any(c in word for c in ".,;:!?()[]{}'\"-"):
                feature_labels["has_punctuation"][base] += 1
            if any(c in word for c in ".,;:!?()[]{}'\"") and "-" not in word:
                feature_labels["has_punctuation_wo_hyphen"][base] += 1
            feature_labels["total"][base] += 1

    return feature_labels


def find_conflicting_tokens(sentences):
    word_to_labels = defaultdict(set)
    word_counts = defaultdict(int)
    for sent in sentences:
        for word, label in sent:
            lower_word = word.lower()
            word_to_labels[lower_word].add(label.split("-")[0])
            word_counts[lower_word] += 1

    conflicts = []
    for word, labels in word_to_labels.items():
        if "O" in labels and ("B" in labels or "I" in labels):
            conflicts.append({
                "word": word,
                "labels": sorted(list(labels)),
                "count": word_counts[word]
            })

    sorted_conflicts = sorted(conflicts, key=lambda x: x["count"], reverse=True)
    return sorted_conflicts


def find_boundary_inconsistencies(sentences):
    inconsistent_tokens = defaultdict(lambda: {"in_span": 0, "precedes_span": 0, "follows_span": 0, "total": 0})

    for sent in sentences:
        for i in range(len(sent)):
            word, label = sent[i]
            base = label.split("-")[0]
            inconsistent_tokens[word]["total"] += 1

            if base in {"B", "I"}:
                inconsistent_tokens[word]["in_span"] += 1
            elif base == "O":
                if i + 1 < len(sent):
                    next_label = sent[i + 1][1].split("-")[0]
                    if next_label == "B":
                        inconsistent_tokens[word]["precedes_span"] += 1
                if i - 1 >= 0:
                    prev_label = sent[i - 1][1].split("-")[0]
                    if prev_label in {"I", "B"} and (i == len(sent) - 1 or sent[i + 1][1].split("-")[0] == "O"):
                        inconsistent_tokens[word]["follows_span"] += 1

    precede_issues = []
    follow_issues = []

    for word, counts in inconsistent_tokens.items():
        total = counts["total"]
        if counts["in_span"] > 0 and counts["precedes_span"] > 0:
            precede_issues.append({
                "word": word,
                "in_span": counts["in_span"],
                "precedes_span": counts["precedes_span"],
                "total": total,
                "in_span_pct": counts["in_span"] / total * 100,
                "precedes_span_pct": counts["precedes_span"] / total * 100
            })
        if counts["in_span"] > 0 and counts["follows_span"] > 0:
            follow_issues.append({
                "word": word,
                "in_span": counts["in_span"],
                "follows_span": counts["follows_span"],
                "total": total,
                "in_span_pct": counts["in_span"] / total * 100,
                "follows_span_pct": counts["follows_span"] / total * 100
            })

    min_count = 10

    precede_issues = [entry for entry in precede_issues if entry["total"] >= min_count]

    follow_issues = [entry for entry in follow_issues if entry["total"] >= min_count]

    precede_issues = sorted(precede_issues, key=lambda x: x["precedes_span"], reverse=True)
    follow_issues = sorted(follow_issues, key=lambda x: x["follows_span"], reverse=True)

    return precede_issues, follow_issues


def analyze_dataset(sentences, dataset_name):
    print(f"\n===== Analyzing {dataset_name.upper()} =====")

    print("Total sentences:", len(sentences))
    print("Label distribution:", get_label_distribution(sentences))

    invalid_lines = analyze_format(sentences)
    print("Invalid format lines:", len(invalid_lines))

    invalid_bio = analyze_bio_consistency(sentences)
    print("Invalid BIO sequences:", len(invalid_bio))

    spans = compute_span_lengths(sentences)
    avg_span_len = sum(spans) / len(spans) if spans else 0
    print("Average span length:", avg_span_len)

    feature_labels = token_feature_stats(sentences)
    print("\nToken features divided by labels:")
    features = [f for f in feature_labels if f != "total"]
    for feature in features:
        print(f"\nFeature: {feature}")
        for label, count in feature_labels[feature].items():
            total = feature_labels["total"][label]
            ratio = count / total if total > 0 else 0
            print(f"  Label {label}: {count} ({ratio:.2%})")

    conflicts = find_conflicting_tokens(sentences)
    precede_issues, follow_issues = find_boundary_inconsistencies(sentences)

    print("\nTokens inconsistently preceding a span:")
    for entry in precede_issues[:10]:
        print(f"  {entry['word']}: in_span={entry['in_span']} ({entry['in_span_pct']:.1f}%), "
              f"precedes_span={entry['precedes_span']} ({entry['precedes_span_pct']:.1f}%)")

    print("\nTokens inconsistently following a span:")
    for entry in follow_issues[:10]:
        print(f"  {entry['word']}: in_span={entry['in_span']} ({entry['in_span_pct']:.1f}%), "
              f"follows_span={entry['follows_span']} ({entry['follows_span_pct']:.1f}%)")

    return {
        "dataset": dataset_name,
        "label_distribution": get_label_distribution(sentences),
        "conflicts": pd.DataFrame(conflicts),
        "precede_issues": pd.DataFrame(precede_issues),
        "follow_issues": pd.DataFrame(follow_issues),
    }


def main():
    base_path = Path("../data-disease")
    datasets = {
        "train": base_path / "train.iob",
        "dev": base_path / "dev.iob",
        "test": base_path / "test.iob"
    }

    all_sentences = []
    all_results = {}

    for name, path in datasets.items():
        sentences = read_sentences(path)
        all_sentences.extend(sentences)
        all_results[name] = analyze_dataset(sentences, name)

    all_results["merged"] = analyze_dataset(all_sentences, "merged")

    return all_results


if __name__ == "__main__":
    os.makedirs("data_analysis_output", exist_ok=True)
    with open("data_analysis_output/analysis_log.txt", "w", encoding="utf-8") as log_file:
        with redirect_stdout(log_file):
            all_results = main()

    # Save CSVs outside the logging context (so errors print normally)
    for name, result in all_results.items():
        result["conflicts"].to_csv(f"data_analysis_output/{name}_conflicts.csv", index=False)
        result["precede_issues"].to_csv(f"data_analysis_output/{name}_precede_issues.csv", index=False)
        result["follow_issues"].to_csv(f"data_analysis_output/{name}_follow_issues.csv", index=False)
