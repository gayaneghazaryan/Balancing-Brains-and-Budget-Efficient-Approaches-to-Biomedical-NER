'''
Contains classes for analyzing and visualizing errors, specifically regarding labels and span lengths.
'''
import itertools
import matplotlib.pyplot as plt
import numpy as np
from typing import Callable

from NER.defaults import get_default_spacy_model
from NER.document import Document
from NER.evaluate import SpanEvaluator
from NER.token import IOB, Classification


class Analyzer:

    @staticmethod
    def draw_confusion_matrix(cm, textx, texty=None, log=False, norm=False):
        """
        Draws a confusion matrix using matplotlib.
        Parameters:
            cm: Confusion matrix to draw.
            textx: Function to map column indices to labels.
            texty: Function to map row indices to labels (optional, uses textx alternatively).
            log: If True, uses log scale to the confusion matrix.
            norm: If True, normalizes the confusion matrix over the gold standard.
        """
        # map to log scale
        modified_cm = np.log10(cm+1) if log else cm
        # normalize over gold standard
        if norm:
            modified_cm = (modified_cm.T / (np.max(modified_cm.T, 0)+1e-12)).T

        if texty == None:
            texty = textx

        ly, lx = cm.shape

        plt.xticks(np.arange(lx), [textx(i) for i in range(lx)])
        plt.yticks(np.arange(ly), [texty(i) for i in range(ly)])
        plt.imshow(modified_cm, interpolation="nearest", cmap="summer")

        # add text to each cell
        for i, j in itertools.product(range(ly), range(lx)):
            plt.text(j, i, format(cm[i, j], "d"), horizontalalignment="center", color="black")

        plt.xlabel("Prediction")
        plt.ylabel("Gold")
        plt.show()


class LabelAnalyzer(Analyzer):
    """
    Used to analyze different metrics and aspects of labels.
    """

    def __init__(self, labelmap: Callable[..., Classification], predictions: list, gold: list):
        """
        Parameters:
            labelmap: Function to map indices to labels.
            predictions: List of predicted labels.
            gold: List of gold standard labels.
        """
        assert (len(predictions) == len(gold))
        self.predictions = predictions
        self.gold = gold
        self.labelmap = labelmap
        self.highest_index = max(g for g in gold if g != None)

    def confuse_labels(self):
        """
        Creates confusion matrix between predicted and gold labels.
        """
        confusion_matrix = np.zeros((self.highest_index+1, self.highest_index+1), dtype=int)
        for i in range(len(self.gold)):
            if self.gold[i] == None or self.predictions[i] == None:
                continue
            confusion_matrix[self.gold[i], self.predictions[i]] += 1
        self.draw_confusion_matrix(confusion_matrix, self.labelmap, log=True)

    def confuse_span_lengths(self):
        """
        Creates confusion matrix between predicted and gold span lengths.
        """
        confusion_matrix = np.zeros((2, 2), dtype=int)
        goldLabels = [self.labelmap(i) for i in self.gold]
        predLabels = [self.labelmap(i) for i in self.predictions]

        # Go through all labels and count span length difference between gold and prediction
        for i in range(len(goldLabels)):
            if goldLabels[i].iob == IOB.Begin and predLabels[i].iob == IOB.Begin:
                gold_span_len = 1
                while i+gold_span_len < len(goldLabels) and goldLabels[i+gold_span_len].iob == IOB.Inside:
                    gold_span_len += 1
                pred_span_len = 1
                while i+pred_span_len < len(predLabels) and predLabels[i+pred_span_len].iob == IOB.Inside:
                    pred_span_len += 1
                longest = max(gold_span_len, pred_span_len)
                d = longest-len(confusion_matrix)+1

                # Pad confusion matrix if necessary
                if d > 0:
                    confusion_matrix = np.pad(confusion_matrix, ((0, d), (0, d)), mode="constant")
                confusion_matrix[gold_span_len, pred_span_len] += 1
        self.draw_confusion_matrix(confusion_matrix[1:, 1:], lambda x: x+1, norm=True, log=True)

    def draw_span_lengths_score(self):
        """
        Draws a plot of F1 scores in relation to span lengths.
        """
        evaluator = SpanEvaluator(self.labelmap, self.predictions, self.gold)
        # Collect F1 scores and total amount for spans of each length
        score_per_span_length = []
        total_amount_of_spans = []
        for i in range(evaluator.longest_span):
            score_per_span_length.append(evaluator.f1(spanlength=i))
            total_amount_of_spans.append(evaluator.tp_per_span[i]+evaluator.fn_per_span[i])

        while total_amount_of_spans[-1] == 0:
            score_per_span_length.pop()
            total_amount_of_spans.pop()

        _, ax1 = plt.subplots()
        ax1.bar(range(len(total_amount_of_spans)), total_amount_of_spans)
        ax2 = ax1.twinx()
        ax2.plot(score_per_span_length, color="red")
        ax2.set_ylim(0, 1)
        plt.show()


class CorpusAnalyzer(Analyzer):
    """
    Used to analyze different aspects of a corpus, such as token attributes.
    """

    def __init__(self, document: Document):
        """
        Parameters:
            document: The document to analyze.
        """
        self.document = document

    def confuse_token_attribute(self, token_func):
        """
        Creates a confusion matrix for a specific token attribute, e.g. POS or dependency labels.
        Parameters:
            token_func: Function to extract the attribute from a token.
        """
        set_of_attributes = list(set(token_func(token) for token in self.document.tokens if token_func(token) != None))
        set_of_attributes = sorted(set_of_attributes)
        confusion_matrix = np.zeros((len(self.document.classes), len(set_of_attributes)), dtype=int)
        for token, label in self.document:
            if token_func(token) == None:
                continue
            confusion_matrix[label, set_of_attributes.index(token_func(token))] += 1

        self.draw_confusion_matrix(
            confusion_matrix, lambda x: set_of_attributes[x], lambda y: self.document.classes[y], norm=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Analyze NER errors in either 1.) a single corpus or 2.) between a gold standard corpus and predictions")
    parser.add_argument("gold", type=str, help="path to the gold standard corpus")
    parser.add_argument("predictions", type=str, help="path to the predictions corpus", nargs="?", default=None)
    args = parser.parse_args()
    from NER.document import read_document

    with open(args.gold, "r") as goldFile:
        gold = read_document(goldFile.readlines(), get_default_spacy_model())

    if not args.predictions:
        analyzer = CorpusAnalyzer(gold)
        analyzer.confuse_token_attribute(lambda token: token.pos)
        analyzer.confuse_token_attribute(lambda token: token.dep)
        exit(0)

    with open(args.predictions, "r") as predFile:
        predictions = read_document(predFile.readlines())

    analyzer = LabelAnalyzer(
        gold.labelmap, predictions.labels, gold.labels)

    analyzer.confuse_labels()
    analyzer.confuse_span_lengths()
    analyzer.draw_span_lengths_score()
