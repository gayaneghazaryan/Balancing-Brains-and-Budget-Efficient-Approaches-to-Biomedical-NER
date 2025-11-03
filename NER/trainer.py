'''
Allows training machine learning models with different configurations.
Supports training, evaluation, and saving of models and their predictions.
'''
import csv
from dataclasses import dataclass
import datetime
import os
from tqdm import tqdm
import torch

from NER.dataset import SequenceDataset, SimpleDataset
from NER.defaults import get_default_spacy_model
from NER.document import read_document, write_document
from NER.evaluate import PairwiseEvaluator, SpanEvaluator
from NER.feature_extractor import FeatureExtractor
from NER.feature_sets import feature_set_from_str
from NER.models.gru import GRU
from NER.models.lstm import LSTM
from NER.models.perceptron import Perceptron
from NER.models.rnn import RNN


SUPPORTED_MODELS = ["slp", "lstm", "bilstm", "rnn", "birnn", "gru", "bigru"]
SUPPORTED_DATASETS = ["simple", "sentence"]


@dataclass
class TrainingConfig:
    """
    Defines a training configuration for a model.
    """
    model: str
    feature_set: str = "all"
    name: str = ""
    train: str = "../data-disease/train.iob"
    test: str = "../data-disease/dev.iob"
    epochs: int = 25
    hidden_layer: int = 25
    kgrams: int = 3
    repeats: int = 1
    dataset: str = ""

    def __post_init__(self):
        if self.name == "":
            self.name = f"{self.model}{self.hidden_layer if self.model != 'slp' else ''}"
        if self.dataset == "":
            self.dataset = "simple" if self.model == "slp" else "sentence"
        assert self.model in SUPPORTED_MODELS, f"Unknown model type: {self.model}"
        assert self.dataset in SUPPORTED_DATASETS, f"Unknown dataset type: {self.dataset}"

    @classmethod
    def from_str(cls, config_str: str):
        """
        Creates a TrainingConfig instance from a string.
        Format: "{model}_{feature_set}"
        """
        parts = config_str.split("_")
        model = parts[0]
        feature_set = parts[1] if len(parts) > 1 else "all"
        return cls(model=model, feature_set=feature_set)


class Trainer:
    """
    Manages the training process of models.
    """

    def __init__(self, output_model_path: str | None = None, output_csv_path: str | None = None, output_predictions_path: str | None = None,
                 silent=False) -> None:
        """
        Parameters:
            output_model_path: Path to save trained models, no saving if None.
            output_csv_path: Path to save training results in CSV format, no saving if None.
            output_predictions_path: Path to save model predictions, no saving if None.
            silent: If True, suppresses console output during training.
        """
        self.output_model_path = output_model_path
        self.output_csv_path = output_csv_path
        self.output_predictions_path = output_predictions_path
        self.timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.silent = silent

    def _run_once(self, config: TrainingConfig):
        """
        Runs a training session with the given configuration exactly once, ignoring repeats.
        """
        # Open the training and test documents
        with open(config.train, "r") as file:
            train_document = read_document(file.readlines(), get_default_spacy_model())
        with open(config.test, "r") as file:
            test_document = read_document(file.readlines(), get_default_spacy_model())
        train_document = train_document.kGrams(config.kgrams)
        test_document = test_document.kGrams(config.kgrams)
        feature_set = feature_set_from_str(config.feature_set)
        feature_extractor = FeatureExtractor(train_document, feature_set)

        # Prepare appropriate dataloaders
        dataset, loader, test_dataset, test_loader = None, None, None, None
        if config.dataset == "simple":
            dataset = SimpleDataset(train_document, feature_extractor)
            loader = torch.utils.data.DataLoader(
                dataset, shuffle=True, collate_fn=SimpleDataset.collate, generator=torch.Generator(device=torch.get_default_device()))
            test_dataset = SimpleDataset(test_document, feature_extractor)
            test_loader = torch.utils.data.DataLoader(
                test_dataset, collate_fn=SimpleDataset.collate, generator=torch.Generator(device=torch.get_default_device()))
        elif config.dataset == "sentence":
            dataset = SequenceDataset(train_document.split(["."]), feature_extractor)
            loader = torch.utils.data.DataLoader(
                dataset, shuffle=True, generator=torch.Generator(device=torch.get_default_device()))
            test_document_splits = test_document.split(["."])
            test_dataset = SequenceDataset(test_document_splits, feature_extractor)
            test_loader = torch.utils.data.DataLoader(
                test_dataset, generator=torch.Generator(device=torch.get_default_device()))

        # Initialize the model based on the configuration
        model = None
        if config.model == "slp":
            model = Perceptron(num_classes=len(train_document.classes))

        elif config.model in ["lstm", "bilstm"]:
            model = LSTM(feature_extractor.feature_size, config.hidden_layer,
                         num_classes=len(train_document.classes), bi=(config.model == "bilstm"),
                         class_distribution=train_document.class_distribution())

        elif config.model in ["rnn", "birnn"]:
            model = RNN(feature_extractor.feature_size, config.hidden_layer,
                        num_classes=len(train_document.classes), bi=(config.model == "birnn"),
                        class_distribution=train_document.class_distribution())

        elif config.model in ["gru", "bigru"]:
            model = GRU(feature_extractor.feature_size, config.hidden_layer,
                        num_classes=len(train_document.classes), bi=(config.model == "bigru"),
                        class_distribution=train_document.class_distribution())

        assert (model is not None)
        assert (dataset is not None)
        assert (loader is not None)
        assert (test_dataset is not None)
        assert (test_loader is not None)

        results_per_epoch = {"pairwise_acc": [], "span_acc": [],
                             "precision": [], "recall": [], "f1": []}
        labels = []
        for _ in tqdm(range(config.epochs), desc="Training Epochs", leave=False, disable=self.silent):
            # Train for one epoch at a time
            model.train_model(loader, 1)

            # Evaluate the model on the test set
            labels = []
            if config.dataset == "simple":
                iter_test = iter(test_loader)
                for d, l in test_document:
                    if d.is_boundary:
                        labels.append(None)
                    else:
                        vector, _ = next(iter_test)
                        labels.append(model.predict(vector))
            elif config.dataset == "sentence":
                documents = list(test_document_splits)  # type: ignore
                for i, (feature_matrix, _) in enumerate(test_loader):
                    prediction = model.predict(feature_matrix)
                    documents[i].labels = prediction.squeeze(dim=0).tolist()  # type: ignore

                labels = test_document.copy().merge(documents).labels

            pairwise_evaluator = PairwiseEvaluator(
                test_document.labelmap, labels, test_document.labels)
            results_per_epoch["pairwise_acc"].append(pairwise_evaluator.accuracy())

            span_evaluator = SpanEvaluator(
                test_document.labelmap, labels, test_document.labels)
            results_per_epoch["span_acc"].append(span_evaluator.accuracy())
            results_per_epoch["precision"].append(span_evaluator.precision())
            results_per_epoch["recall"].append(span_evaluator.recall())
            results_per_epoch["f1"].append(span_evaluator.f1())

        predictions = test_document.copy()
        predictions.labels = labels

        return model, predictions, results_per_epoch

    def _run_repeated(self, config: TrainingConfig):
        """
        Runs the training process multiple times and averages the results.
        Number of repetitions can be declared in the configuration.
        """
        results_per_repeat = {"pairwise_acc": [], "span_acc": [],
                              "precision": [], "recall": [], "f1": []}
        for metric in results_per_repeat:
            results_per_repeat[metric] = [[] for _ in range(config.epochs)]

        # Do multiple repeats and average the individual results
        model, predictions = None, None
        for _ in tqdm(range(config.repeats), desc="Repeats", disable=self.silent):
            model, predictions, results = self._run_once(config)
            for epoch in range(config.epochs):
                for metric in results_per_repeat:
                    results_per_repeat[metric][epoch].append(results[metric][epoch])

        # Calculate and print average results for each metric for each epoch
        avg_result = {}
        for metric, epochvalues in results_per_repeat.items():
            avg_result[metric] = []
            for value in epochvalues:
                avg_result[metric].append(round(sum(value) / len(value), 2))

        return model, predictions, avg_result

    def run(self, config: TrainingConfig):
        """
        Runs the training process and evaluates the model.
        Parameters:
            config: The training configuration to use.
        """
        if not self.silent:
            print(f"Running {config.name}_{config.feature_set}...")

        model, predictions, average_results = self._run_repeated(config)
        assert (model is not None and predictions is not None)

        if not self.silent:
            print(f"Results for {config.name}:{average_results}")

        # Save the model
        if self.output_model_path is not None:
            assert (model is not None)
            os.makedirs(f"{self.output_model_path}/{self.timestamp}", exist_ok=True)
            model.save(f"{self.output_model_path}/{self.timestamp}/{config.name}_{config.feature_set}")
        # Save the predictions
        if self.output_predictions_path is not None:
            os.makedirs(f"{self.output_predictions_path}/{self.timestamp}", exist_ok=True)
            with open(f"{self.output_predictions_path}/{self.timestamp}/{config.name}_{config.feature_set}.iob", "w") as file:
                file.write(write_document(predictions))
        # Save the results
        if self.output_csv_path is not None:
            self._save_results(config=config, results=average_results)
        return model, predictions, average_results

    def _save_results(self, config: TrainingConfig, results: dict[str, list[float]]):
        # Write results to a CSV file for later analysis
        assert self.output_csv_path is not None, "No output path for csv file specified"

        # Write header if file is new or empty
        output_path = f"{self.output_csv_path}/{self.timestamp}/{config.name}_{config.feature_set}.csv"
        if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
            os.makedirs(f"{self.output_csv_path}/{self.timestamp}", exist_ok=True)
            with open(output_path, "w") as file:
                file.write("test_file,model,feature_set,epoch,pairwise_acc,span_acc,precision,recall,f1\n")
        # Append results
        with open(output_path, "a") as file:
            for epoch in range(config.epochs):
                file.write(
                    f"{config.test.split('/')[-1]},{config.model},{config.feature_set},{epoch+1},"
                    f"{results['pairwise_acc'][epoch]},{results['span_acc'][epoch]},"
                    f"{results['precision'][epoch]},{results['recall'][epoch]},{results['f1'][epoch]}\n"
                )

        if (config.epochs < 3):
            return
        # Write summary of top3 f1 for each configuration
        summary_path = f"{self.output_csv_path}/{self.timestamp}/summary.csv"
        if not os.path.exists(summary_path) or os.path.getsize(summary_path) == 0:
            os.makedirs(f"{self.output_csv_path}/{self.timestamp}", exist_ok=True)
            with open(summary_path, "w") as file:
                file.write("test_file,model,feature_set,top3_avg_f1")
        # Append top3 results
        with open(summary_path, "a") as file:
            top3 = sorted(results["f1"], reverse=True)[:3]
            avg = sum(top3)/len(top3)
            file.write(f"\n{config.test.split('/')[-1]},{config.model},{config.feature_set},{round(avg, 2)}")

        # Sort the summary file by top3_avg_f1
        with open(summary_path, "r") as file:
            reader = csv.DictReader(file)
            sorted_data = sorted(reader, key=lambda row: row["top3_avg_f1"], reverse=True)
            header = reader.fieldnames
        with open(summary_path, "w", newline="") as file:
            assert header is not None
            writer = csv.DictWriter(file, fieldnames=header)
            writer.writeheader()
            writer.writerows(sorted_data)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train NER models with different configurations.")
    parser.add_argument("-q", "--quiet", action="store_true",
                        help="suppress console output")
    parser.add_argument("output_path", type=str, help="path to save the output models and results")
    parser.add_argument("configs", help="desired training configurations as a list of '<model>_<feature_set>'",
                        type=str, nargs="*", default=None)
    args = parser.parse_args()

    if args.configs is None or len(args.configs) == 0:
        # if no configs are given, use all possible combinations of models and feature sets
        configs = [TrainingConfig(model=model, feature_set=feature_set)
                   for model in ["slp", "lstm", "bilstm", "rnn", "birnn", "gru", "bigru"]
                   for feature_set in ["word", "word+ctx", "word+ctx+caps", "word+ctx+caps+num", "word+ctx+caps+num+pos", "word+ctx+caps+num+pos+dep", "word+ctx+caps+num+pos+dep+hyp"]
                   ]
    else:
        configs = [TrainingConfig.from_str(config_str) for config_str in args.configs]

    configs = [TrainingConfig(model="slp", feature_set=feat, test="../data-disease/test.iob")
               for feat in ["word+ctx+caps+num", "word+ctx+caps+num+pos", "word+ctx+caps+num+pos+dep"]]

    trainer = Trainer(output_csv_path=f"{args.output_path}/csv", output_model_path=f"{args.output_path}/models",
                      output_predictions_path=f"{args.output_path}/predictions", silent=args.quiet)

    for config in configs:
        trainer.run(config)
