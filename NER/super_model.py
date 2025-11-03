import os
import sys

from NER.document import Document, read_document
from NER.evaluate import SpanEvaluator
from NER.token import Classification


class SuperModel():
    """
    Creates a super model that combines predictions from multiple models and uses majority voting to determine final labels.
    This class is designed to handle multiple output files, each containing predictions from a different model.
    It also calculates the agreement between the models' predictions and evaluates the final labels against gold labels.

    Attributes:
        list_of_output_files (list[str]): List of file paths containing model predictions.
        gold_labels (list[int]): Optional list of gold labels for evaluation.

    """

    def __init__(self, list_of_output_files: list[str], gold_labels: list[int] = None):
        self.list_of_output_files = list_of_output_files
        self.gold_labels = gold_labels
        self.list_of_predictions = self.load_predictions()
        print(len(self.gold_labels))
        # print(self.gold_labels)

    def load_predictions(self) -> list[list[int]]:
        """
        Load predictions from multiple output files. Each file corresponds to a model's predictions.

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

    def predict_final_labels(self, list_of_predictions: list[list[int]]) -> list[int]:
        """
        Create final labels based on the predictions of multiple models.
        The final label is determined by the majority vote across all models.

        Args:
            list_of_predictions (list[list[int]]): A list of lists, where each inner list contains predictions from a model.

        Returns:
            list[int]: A list of final labels determined by majority voting.
        """

        for prediction_list in list_of_predictions:
            if len(prediction_list) != len(self.gold_labels):
                raise ValueError("All prediction lists must have the same length as the gold labels.")

        final_labels = []
        for i in range(len(self.gold_labels)):
            votes = [pred[i] for pred in list_of_predictions]
            final_label = max(set(votes), key=votes.count)  # Majority vote
            final_labels.append(final_label)

        return final_labels

    def evaluate(self, classes) -> dict:
        """
        Evaluate the final labels against the gold labels using the SpanEvaluator.
        Returns a dictionary with evaluation metrics: accuracy, precision, recall, and F1 score.

        Args:
            classes (list[Classification]): List of classes used for mapping indices to labels.

        Returns:
            dict: Evaluation metrics including accuracy, precision, recall, and F1 score.
        """

        final_labels = self.predict_final_labels(self.list_of_predictions)
        gold_labels = self.gold_labels if self.gold_labels else []

        # get agreement between model predictions
        agreement = {}
        names = [os.path.basename(file) for file in self.list_of_output_files]
        for i, name in enumerate(names):
            agreement[name] = compute_agreement(self.list_of_predictions[i], final_labels)

        # calculate agreement between the models
        for i in range(len(self.list_of_predictions)):
            for j in range(i + 1, len(self.list_of_predictions)):
                agreement_key = f"{os.path.basename(self.list_of_output_files[i])} vs {os.path.basename(self.list_of_output_files[j])}"
                agreement[agreement_key] = compute_agreement(self.list_of_predictions[i], self.list_of_predictions[j])

        print("Agreement between models:")
        for name, percent in agreement.items():
            print(f"{name}: {percent:.2f}%")

        def labelmap(index):
            if index < 0 or index >= len(classes) or index is None:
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


def compute_agreement(model_preds, ensemble_preds):
    """
    Computes the token-level agreement between a model and the ensemble.
    Args:
        model_preds (list[int]): Predictions from a single model.
        ensemble_preds (list[int]): Predictions from the ensemble.

    Returns:
        float: Percentage of agreement between the model and the ensemble.
    """
    assert len(model_preds) == len(ensemble_preds)
    agreement_count = sum([m == e for m, e in zip(model_preds, ensemble_preds)])
    return agreement_count / len(ensemble_preds) * 100


def read_test_document(file_path: str) -> 'Document':
    """
    Read a test document from the specified file path.
    Args:
        file_path (str): Path to the test document file.
    Returns:
        Document: A Document object containing the test data.
    """
    document = read_document(file_path)
    return document


def get_gold_labels(document: Document) -> list[int]:
    """
    Extract gold labels from the document.
    Args:
        document (Document): The document containing labels.
    Returns:
        list[int]: A list of gold labels, excluding None values.
    """
    labels = document.labels if document.labels else []
    return [label for label in labels if label is not None]


def main(path_to_gold_file, output_files):
    """
    Main function to run the SuperModel evaluation.

    Args:
        path_to_gold_file (str): Path to the gold file containing true labels.
        output_files (list[str]): List of file paths containing model predictions.
    Returns:
        None: Prints evaluation results to the console.
    """

    with open(path_to_gold_file, 'r') as f:
        gold_lines = f.readlines()
        test_doc = read_document(gold_lines)
        gold_labels = get_gold_labels(test_doc)

    super_model = SuperModel(output_files, gold_labels)
    evaluation_results = super_model.evaluate(test_doc.classes)
    print("Evaluation Results:")
    for metric, value in evaluation_results.items():
        print(f"{metric}: {value:.4f}")


if __name__ == "__main__":

    if len(sys.argv) < 2:
        print("Usage: python3 -m NER.super_model <path_to_gold_file> <output_files_directory>")
        sys.exit(1)

    path_to_gold_file = sys.argv[1]
    output_files_directory = sys.argv[2]
    output_files = [os.path.join(output_files_directory, f) for f in os.listdir(
        output_files_directory) if os.path.isfile(os.path.join(output_files_directory, f))]

    main(path_to_gold_file, output_files)
    sys.exit(0)
