import numpy as np
import os
from scipy.stats import ttest_rel, wilcoxon
import sys

from NER.document import Document, read_document
from NER.evaluate import SpanEvaluator
from NER.token import Classification


class StatisticsEvaluator:
    """
    A class to evaluate statistical significance of model predictions against gold labels.
    It supports loading predictions from multiple output files and evaluating them against gold labels."""

    def __init__(self, list_of_output_files: list[str], gold_labels: list[int] = None):
        self.list_of_output_files = list_of_output_files
        self.gold_labels = gold_labels

    def load_predictions(self) -> list[list[int]]:
        """
        Load predictions from multiple output files. Each file corresponds to a model's predictions.

        Args:
            None

        Returns:
            list[list[int]]: A list of lists, where each inner list contains the predictions from a file.
        """
        list_of_predictions = []
        for file in self.list_of_output_files:
            # check if ending is .iob
            if file.endswith(".iob"):
                # read as iob file with labels
                with open(file, 'r') as f:
                    predictions = read_document(f.readlines())

                    # Keep boundaries as None
                    list_of_predictions.append(
                        [label for label in predictions.labels if label is not None and label != Classification.BOUNDARY()])

            # otherwise read as text file with only labels
            else:
                with open(file, 'r') as f:
                    predictions = [int(line.strip()) for line in f.readlines()]
                    list_of_predictions.append(predictions)

        return list_of_predictions

    def get_sentences(self, file_path: str) -> list[Document]:
        """
        Read a test document sentences from the specified file path.

        Args:
            file_path (str): Path to the file containing the test sentences.

        Returns:
            list[Document]: List of Document objects containing sentences and their classes.
        """
        with open(file_path, 'r') as f:
            document = read_document(f.readlines())
            classes = document.classes
            sentences = document.split([".", "?", "!"])
        return sentences, classes

    def get_gold_labels(self, sentences: list[Document]) -> list[int]:
        """
        Extract gold labels from the document.

        Args:
            sentences (list[Document]): List of Document objects containing sentences.

        Returns:
            list[int]: List of gold labels for each sentence.
        """
        gold_labels = []
        for sentence in sentences:
            gold_labels.append(sentence.labels)
        return gold_labels

    def evaluate(self, final_labels, gold_labels, classes) -> dict:
        """
        Evaluate the final labels against the gold labels using the SpanEvaluator.
        Returns a dictionary with evaluation metrics: accuracy, precision, recall, and F1 score.

        Args:
            classes (list[Classification]): List of classes used for mapping indices to labels.

        Returns:
            dict: Evaluation metrics including accuracy, precision, recall, and F1 score.
        """

        def labelmap(index):
            if index is None:
                label = Classification.BOUNDARY()
            else:
                label = classes[index]
            return label

        evaluator = SpanEvaluator(labelmap, gold_labels, final_labels)

        return {
            "accuracy": evaluator.accuracy(),
            "precision": evaluator.precision(),
            "recall": evaluator.recall(),
            "f1": evaluator.f1()
        }

    def statistics(self, model1, model2) -> tuple[float, float, float]:
        """
        Compares two models' performance (e.g., sentence-level F1 scores) using the paired t-test.

        Args:
            model1 (list[float]): List of sentence-level F1 scores for Model 1.
            model2 (list[float]): List of sentence-level F1 scores for Model 2

        Returns:
            tuple[float, float, float]: A tuple containing the t-statistic, p-value, and effect size (Cohen's d).
        """

        model1_f1_scores = np.array(model1)
        model2_f1_scores = np.array(model2)

        # Calculate the differences for paired t-test
        differences = model2_f1_scores - model1_f1_scores

        # Perform the paired t-test, model2 is significantly better than model1?
        t, p = ttest_rel(model2_f1_scores, model1_f1_scores, alternative="greater")

        # Calculate Cohen's d for paired samples
        # d = mean of differences / standard deviation of differences
        mean_diff = np.mean(differences)
        std_diff = np.std(differences, ddof=1)  # ddof=1 for sample standard deviation

        if std_diff == 0:
            effect_size_d = 0.0
        else:
            effect_size_d = mean_diff / std_diff

        return t, p, effect_size_d

    def statistics_wilcoxon(self, model1_f1_scores, model2_f1_scores) -> tuple[float, float]:
        """
        Compares two models' performance (e.g., sentence-level F1 scores) using the Wilcoxon Signed-Rank Test.

        Args:
            model1_f1_scores (list[float]): List of sentence-level F1 scores for Model 1.
            model2_f1_scores (list[float]): List of sentence-level F1 scores for Model 2.

        Returns:
            tuple[float, float]: A tuple containing the Wilcoxon test statistic (W) and the p-value.
        """

        model1_f1_scores = np.array(model1_f1_scores)
        model2_f1_scores = np.array(model2_f1_scores)

        # calculate the differences
        # differences are significantly greater than zero? model2 is better than model1
        differences = model2_f1_scores - model1_f1_scores
        if np.all(differences == 0):
            print("All differences are zero, Wilcoxon test not applicable.")
            return None, None

        # Wilcoxon Signed-Rank Test, model2 being better than model1
        W, p = wilcoxon(differences, alternative="greater", zero_method="pratt")

        # As a simple measure related to effect median difference
        median_difference = np.median(differences)

        return W, p


def main(path_to_gold_file, output_files) -> None:
    """
    Main function to run the statistical significance evaluation.

    Args:
        path_to_gold_file (str): Path to the gold file containing the test sentences and their classes.
        output_files (list[str]): List of output files containing model predictions.

    Returns:
        None
    """
    print("Starting statistical significance evaluation...")
    if not output_files:
        raise ValueError("No output files provided for evaluation.")

    statistic_eval = StatisticsEvaluator(output_files)
    print("Loading test sentences and classes from gold file...")
    test_doc_sents, classes = statistic_eval.get_sentences(path_to_gold_file)

    # get 100 longest sentences
    # Get sentences with their original indices
    indexed_sents = list(enumerate(test_doc_sents))
    # Sort by length (descending)
    indexed_sents_sorted = sorted(indexed_sents, key=lambda x: len(x[1].tokens), reverse=True)
    # Take the top 100
    longest_100 = indexed_sents_sorted[:200]
    # Extract their indices
    longest_indices = [idx for idx, _ in longest_100]
    # get gold labels
    gold_labels = statistic_eval.get_gold_labels(test_doc_sents)
    # load predictions from output files
    predictions_list = statistic_eval.load_predictions()

    assert len(test_doc_sents) == len(
        gold_labels), f"Mismatch between sentences and gold labels length: {len(test_doc_sents)} vs {len(gold_labels)}"

    # Flatten gold labels for all sentences
    flat_gold_labels = [label for sent in gold_labels for label in sent]

    f1_overall = {}
    for i, predictions in enumerate(predictions_list):
        # Flatten predictions for all sentences
        flat_predictions = [label for label in predictions]
        # print(len(flat_predictions), len(flat_gold_labels))
        eval_results = statistic_eval.evaluate(flat_predictions, flat_gold_labels, classes)
        f1_overall[os.path.basename(output_files[i])] = eval_results['f1']

    # sort by F1 score
    f1_overall_sorted = dict(sorted(f1_overall.items(), key=lambda item: item[1], reverse=True))

    print("\nOverall F1 scores sorted:")
    for model, f1 in f1_overall_sorted.items():
        print(f"{model}: F1 = {f1:.4f}")

    # Prepare results for statistical tests for each sentence and each model
    results = []
    for i, predictions in enumerate(predictions_list):
        f1_scores_m1 = []
        pred_counter = 0
        for i, gold in enumerate(gold_labels):
            # if counter exceeds the length of predictions, break
            if pred_counter >= len(predictions):
                break
            # if the current index is in the longest indices, evaluate
            if i in longest_indices:
                pred = predictions[pred_counter:pred_counter + len(gold)]
                evaluation_results = statistic_eval.evaluate(pred, gold, classes)
                f1_scores_m1.append(evaluation_results["f1"])
            pred_counter += len(gold)

        results.append(f1_scores_m1)

    # initialize scores dictionary
    scores = {f"{os.path.basename(output_files[i])}": {f"{os.path.basename(output_files[j])}": {} for j in range(
        len(predictions_list)) if j != i} for i in range(len(predictions_list))}
    print("\nPerforming statistical tests between models...")
    for i in range(len(predictions_list)):
        for j in range(len(predictions_list)):
            if j == i:
                continue
            else:
                t_paired, p_paired, effect_size_d = statistic_eval.statistics(results[i], results[j])
                scores[f"{os.path.basename(output_files[i])}"][f"{os.path.basename(output_files[j])}"]["Paired t-statistic"] = t_paired
                scores[f"{os.path.basename(output_files[i])}"][f"{os.path.basename(output_files[j])}"]["Paired p-value"] = p_paired
                scores[f"{os.path.basename(output_files[i])}"][f"{os.path.basename(output_files[j])}"]["Paired Cohen's d"] = effect_size_d
                print(
                    f"Paired T-test between Model {i} and Model {j}: t={t_paired:.2f}, p={p_paired:.4f}, Cohen's d={effect_size_d:.4f}")

                W, p_wilcoxon = statistic_eval.statistics_wilcoxon(results[i], results[j])
                scores[f"{os.path.basename(output_files[i])}"][f"{os.path.basename(output_files[j])}"]["Wilcoxon W"] = W
                scores[f"{os.path.basename(output_files[i])}"][f"{os.path.basename(output_files[j])}"]["Wilcoxon p-value"] = p_wilcoxon
                if W is not None and p_wilcoxon is not None:
                    print(
                        f"Wilcoxon test between {os.path.basename(output_files[i])} and {os.path.basename(output_files[j])}: W={W:.2f}, p={p_wilcoxon:.4f}")
                else:
                    print(
                        f"Wilcoxon test between {os.path.basename(output_files[i])} and {os.path.basename(output_files[j])}: Not applicable (all differences are zero)")

    better_counts = {}
    beats = {}
    print("\nDetermining which models beat others significantly...")
    for baseline_model, comparisons in scores.items():
        for model_j, test_results in comparisons.items():
            p_val = test_results["Wilcoxon p-value"]
            # Check if model_j beats baseline_model significantly
            if p_val < 0.05:
                print(f"{model_j} beats {baseline_model} significantly (p < 0.05)")
                # model_j is better than baseline_model
                better_counts[model_j] = better_counts.get(model_j, 0) + 1
                beats.setdefault(model_j, []).append(baseline_model)

    # make a ranking based on how many baselines a model beats
    ranking = sorted(better_counts.items(), key=lambda x: x[1], reverse=True)

    print("\nRanking based on number of baselines beaten significantly (p < 0.05):")
    for rank, (model, count) in enumerate(ranking, 1):
        print(f"{rank}. {model} beats {count} baseline(s)")
        print(f"Models beaten by {model}: {', '.join(beats.get(model, []))}")


if __name__ == "__main__":
    # Example usage
    # python3 -m NER.statistics path/to/gold_file path/to/output_files_directory
    print("Starting super model evaluation...")
    if len(sys.argv) < 3:
        print("Usage: python3 -m NER.super_model <path_to_gold_file> <output_files_directory>")
        sys.exit(1)

    path_to_gold_file = sys.argv[1]
    output_files_directory = sys.argv[2]
    # get all files from the directory
    output_files = [os.path.join(output_files_directory, f) for f in os.listdir(
        output_files_directory) if os.path.isfile(os.path.join(output_files_directory, f))]

    main(path_to_gold_file, output_files)
