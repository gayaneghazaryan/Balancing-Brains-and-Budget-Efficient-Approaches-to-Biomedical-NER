'''
Contains classes for evaluating supervised learning models.
'''
from typing import Callable

from NER.token import IOB, Classification


class PairwiseEvaluator:
    '''
    Implements evaluation metrics on a pair to pair basis.
    '''

    def __init__(self, labelmap: Callable[..., Classification], predictions: list, gold: list):
        """
        Parameters:
            labelmap: A function that maps the raw predictions and gold labels to a Classification object.
            predictions: The predicted labels.
            gold: The gold standard labels.
        """
        assert (len(predictions) == len(gold))
        self.predictions = [labelmap(i) for i in predictions]
        self.gold = [labelmap(i) for i in gold]

    def accuracy(self):
        '''
        Calculates accuracy, i.e. % of correctly predicted labels.
        '''
        correct = 0
        all = 0
        for label, labelGold in zip(self.predictions, self.gold):
            # ignore boundaries
            if labelGold.is_boundary:
                continue
            all += 1

            if label == labelGold:
                correct += 1
        return correct / all if all > 0 else 0.0


class SpanEvaluator:
    '''
    Implements evaluation metrics on a span to span basis.
    '''

    def __init__(self, labelmap: Callable[..., Classification], predictions: list, gold: list):
        """
        Parameters:
            labelmap: A function that maps the raw predictions and gold labels to a Classification object.
            predictions: The predicted labels.
            gold: The gold standard labels.
        """
        assert (len(predictions) == len(gold))
        self.predictions = [labelmap(i) for i in predictions]
        self.gold = [labelmap(i) for i in gold]
        self.tp_per_span, self.fp_per_span, self.fn_per_span, self.tn_per_span = self.evaluate()
        assert (self.longest_span > 0)  # sanity check
        self.tp = sum(self.tp_per_span)
        self.fp = sum(self.fp_per_span)
        self.fn = sum(self.fn_per_span)
        self.tn = sum(self.tn_per_span)

    def evaluate(self):
        '''
        Precalculates all necessary statistics for later calculation of metrics.
        '''
        tp_per_span = [0]
        tn_per_span = [0]
        fp_per_span = [0]
        fn_per_span = [0]

        curr_pred_span_len = 0
        curr_gold_span_len = 0
        curr_both_span_len = 0
        labels = iter(zip(self.predictions, self.gold))
        for label, label_gold in labels:
            # check predicted label for span
            if label.is_boundary or label.iob == IOB.Outside:
                # if there is an open span, close it
                if curr_pred_span_len > 0:
                    curr_pred_span_len -= 1
                    while curr_pred_span_len >= len(fp_per_span):
                        fp_per_span.append(0)
                    fp_per_span[curr_pred_span_len] += 1
                    curr_pred_span_len = 0
            elif label.iob == IOB.Begin:
                # if there is an open span, close it and start a new one
                if curr_pred_span_len > 0:
                    curr_pred_span_len -= 1
                    while curr_pred_span_len >= len(fp_per_span):
                        fp_per_span.append(0)
                    fp_per_span[curr_pred_span_len] += 1
                curr_pred_span_len = 1
            elif label.iob == IOB.Inside:
                # if there is an open span, just increase its length
                if curr_pred_span_len > 0:
                    curr_pred_span_len += 1

            # check gold label for span
            if label_gold.is_boundary or label_gold.iob == IOB.Outside:
                # if there is an open span, close it
                if curr_gold_span_len > 0:
                    curr_gold_span_len -= 1
                    while curr_gold_span_len >= len(fn_per_span):
                        fn_per_span.append(0)
                    fn_per_span[curr_gold_span_len] += 1
                    curr_gold_span_len = 0
            elif label_gold.iob == IOB.Begin:
                # if there is an open span, close it and start a new one
                if curr_gold_span_len > 0:
                    curr_gold_span_len -= 1
                    while curr_gold_span_len >= len(fn_per_span):
                        fn_per_span.append(0)
                    fn_per_span[curr_gold_span_len] += 1
                curr_gold_span_len = 1
            elif label_gold.iob == IOB.Inside:
                # if there is an open span, just increase its length
                if curr_gold_span_len > 0:
                    curr_gold_span_len += 1

            # compare predicted and gold labels for overlapping spans
            if curr_pred_span_len > 0 and curr_gold_span_len == curr_pred_span_len:
                # if both spans are of the same length, increase the true positive count
                if label.iob == IOB.Begin and label_gold.iob == IOB.Begin:
                    if curr_both_span_len > 0:
                        curr_both_span_len -= 1
                        while curr_both_span_len >= len(tp_per_span):
                            tp_per_span.append(0)
                        tp_per_span[curr_both_span_len] += 1
                    curr_both_span_len = 1
                elif label.iob == IOB.Begin or label_gold.iob == IOB.Begin:
                    curr_both_span_len = 0
                else:
                    curr_both_span_len += 1
            elif curr_pred_span_len == 0 and curr_gold_span_len == 0:
                # if both spans are of length 0, increase the true positive count
                if curr_both_span_len > 0:
                    curr_both_span_len -= 1
                    while curr_both_span_len >= len(tp_per_span):
                        tp_per_span.append(0)
                    tp_per_span[curr_both_span_len] += 1
                curr_both_span_len = 0
            else:
                curr_both_span_len = 0

            # check true negatives
            if not label.is_boundary and not label_gold.is_boundary\
                    and label.iob == IOB.Outside and label_gold.iob == IOB.Outside:
                tn_per_span[0] += 1

        # check if there are still open spans left
        if curr_both_span_len > 0:
            curr_both_span_len -= 1
            while curr_both_span_len >= len(tp_per_span):
                tp_per_span.append(0)
            tp_per_span[curr_both_span_len] += 1
        if curr_pred_span_len > 0:
            curr_pred_span_len -= 1
            while curr_pred_span_len >= len(fp_per_span):
                fp_per_span.append(0)
            fp_per_span[curr_pred_span_len] += 1
        if curr_gold_span_len:
            curr_gold_span_len -= 1
            while curr_gold_span_len >= len(fn_per_span):
                fn_per_span.append(0)
            fn_per_span[curr_gold_span_len] += 1

        for spanlength in range(len(tp_per_span)):
            if spanlength < len(fp_per_span):
                fp_per_span[spanlength] -= tp_per_span[spanlength]
            if spanlength < len(fn_per_span):
                fn_per_span[spanlength] -= tp_per_span[spanlength]

        # make sure all lists are of the same length
        self.longest_span = max(len(tp_per_span), len(fp_per_span), len(fn_per_span))
        while self.longest_span > len(tp_per_span):
            tp_per_span.append(0)
        while self.longest_span > len(fp_per_span):
            fp_per_span.append(0)
        while self.longest_span > len(fn_per_span):
            fn_per_span.append(0)

        return tp_per_span, fp_per_span, fn_per_span, tn_per_span

    def accuracy(self, spanlength=None) -> float:
        '''
        Calculates accuracy, i.e. % of correctly predicted labels.
        '''
        tp = self.tp_per_span[spanlength] if spanlength != None else self.tp
        fp = self.fp_per_span[spanlength] if spanlength != None else self.fp
        fn = self.fn_per_span[spanlength] if spanlength != None else self.fn
        tn = self.tn_per_span[spanlength] if spanlength != None else self.tn

        return (tp + tn) / (tp + fp + fn + tn)

    def precision(self, spanlength=None) -> float:
        '''
        Calculates precision, i.e. correctly predicted spans of all predicted spans.
        '''
        tp = self.tp_per_span[spanlength] if spanlength != None else self.tp
        fp = self.fp_per_span[spanlength] if spanlength != None else self.fp

        return tp / (tp + fp) if (tp + fp) != 0 else 0.0

    def recall(self, spanlength=None) -> float:
        '''
        Calculates recall, i.e. correctly predicted spans of all correct spans.
        '''
        tp = self.tp_per_span[spanlength] if spanlength != None else self.tp
        fn = self.fn_per_span[spanlength] if spanlength != None else self.fn

        return tp / (tp + fn) if (tp + fn) != 0 else 0.0

    def f1(self, beta=1, spanlength=None) -> float:
        '''
        Calculates the F1 score.
        '''
        p = self.precision(spanlength)
        r = self.recall(spanlength)
        if p + r == 0:
            return 0.0
        return (1 + beta**2) * (p * r) / (beta**2 * p + r)


if __name__ == "__main__":
    from NER.document import read_document
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate NER predictions against a gold standard.")
    parser.add_argument("gold", type=str, help="path to the gold standard file.")
    parser.add_argument("predictions", type=str, help="path to the predictions file.", default=None, nargs="?")
    parser.add_argument("-l", "--length-wise", action="store_true",
                        help="also evaluate metrics per span length")
    args = parser.parse_args()

    with open(args.gold, "r") as goldFile:
        gold = read_document(goldFile.readlines())

    if args.predictions is None:
        predictions = gold.random_labeled()
    else:
        with open(args.predictions, "r") as predFile:
            predictions = read_document(predFile.readlines())

    evaluator = PairwiseEvaluator(
        gold.labelmap, predictions.labels, gold.labels)
    print(f"Pairwise Accuracy: {evaluator.accuracy()}")

    evaluator = SpanEvaluator(gold.labelmap, predictions.labels, gold.labels)
    print(f"Span Accuracy:     {evaluator.accuracy()}")
    print(f"Precision:         {evaluator.precision()}")
    print(f"Recall:            {evaluator.recall()}")
    print(f"F1:                {evaluator.f1()}")

    if args.length_wise:
        print("---------------")
        for i in range(evaluator.longest_span):
            print(f"{i+1:2}-span F1:        {evaluator.f1(i)}")
