'''
Contains utility classes for math structures and algorithms for machine learning.
'''

import numpy as np
import torch


class SparseVector:
    '''
    A sparse vector is a efficient implementation of vectors with almost all zero elements.
    '''

    def __init__(self, vector: dict[int, float] = {}):
        self.vector = vector

    def to_torch(self, size):
        if size == None:
            size = max(self.vector.keys())+1 if len(self.vector) > 0 else 0
        y = np.zeros((size), dtype=np.float32)
        for k, v in self.vector.items():
            y[k] = v
        return torch.tensor(y)

    @classmethod
    def as_onehot(cls, indices: list[int]):
        '''
        Creates a sparse vector with a subset of indices set to 1.
        '''
        vector = {}
        for i in indices:
            vector[i] = 1.0
        return cls(vector)

    def __add__(self, other):
        '''
        Adds a sparse vector.
        '''
        sumVector = {}
        # Original vector
        for k in self.vector.keys():
            sumVector[k] = self.vector[k]
        # Other vector
        for k in other.vector.keys():
            if k not in sumVector:
                sumVector[k] = 0.0
            sumVector[k] += other.vector[k]
        return SparseVector(sumVector)

    def __sub__(self, other):
        '''
        Subtracts a sparse vector.
        '''
        subVector = {}
        # Original vector
        for k in self.vector.keys():
            subVector[k] = self.vector[k]
        # Other vector
        for k in other.vector.keys():
            if k not in subVector:
                subVector[k] = 0.0
            subVector[k] -= other.vector[k]
        return SparseVector(subVector)

    def __mul__(self, num: float):
        '''
        Multiplies by a scalar.
        '''
        mulVector = {}
        for k in self.vector.keys():
            mulVector[k] = self.vector[k]*num
        return SparseVector(mulVector)

    def dot(self, other):
        '''
        Calculates the dot product with another sparse vector.
        '''
        return sum(self.vector[mutual_idx] * other.vector[mutual_idx] for mutual_idx in self.vector.keys() & other.vector.keys())

    def __repr__(self):
        return f"{self.vector}"


def argmax(list_a):
    '''
    Returns the index of the maximum element in the list.
    '''
    if len(list_a) == 0:
        return None
    max_idx = 0
    for i, a in enumerate(list_a):
        if a > list_a[max_idx]:
            max_idx = i
    return max_idx
