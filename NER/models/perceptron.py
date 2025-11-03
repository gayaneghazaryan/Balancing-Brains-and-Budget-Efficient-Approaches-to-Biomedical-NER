'''
Implementation of simple perceptron types.
'''

import gzip
import pickle

from NER.math import SparseVector, argmax


class Perceptron:
    '''
    Implements a simple multiclass perceptron.
    '''

    def __init__(self, num_classes):
        self.weights = [SparseVector() for idx in range(num_classes)]

    def logits(self, x: SparseVector):
        '''
        Calculates logits for each class.
        '''
        return [x.dot(y) for y in self.weights]

    def predict(self, x) -> int | None:
        '''
        Predicts a class for the given input vector.
        '''
        if x is None:
            return None
        return argmax(self.logits(x))  # type: ignore

    def train_model(self, train_data, epochs=10):
        '''
        Train the perceptron on the provided dataset
        '''
        for _ in range(epochs):
            for vector, label in train_data:
                yhat = self.predict(vector)
                if yhat != label:
                    self.weights[label] += vector
                    self.weights[yhat] -= vector  # type: ignore
        return True

    def save(self, path: str):
        '''
        Saves the weights of the perceptron
        '''
        with gzip.open(path, "wb") as stream:
            pickle.dump(self.weights, stream)

    @staticmethod
    def load(path: str):
        '''
        Tries to load weights from the given path, returns False on failure.
        '''
        try:
            with gzip.open(path, "rb") as stream:
                weights = pickle.load(stream)
                p = Perceptron(num_classes=len(weights))
                p.weights = weights
                return p
        except:
            return None
