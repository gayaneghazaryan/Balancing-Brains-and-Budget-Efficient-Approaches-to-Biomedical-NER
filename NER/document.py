'''
Contains the document class, used for reading in and writing corpus data.
'''

import copy
import random
import spacy
from spacy.tokens import Doc
import torch.utils.data
from typing import Sequence, Optional

from NER.token import IOB, Token, Classification, kGram


class Document(torch.utils.data.Dataset):
    '''
    A document is a collection of tokens and their corresponding labels.
    '''

    def __init__(self, tokens: list[Token], labels: list[Classification]):
        """
        Parameters:
            tokens: The tokens in the document.
            labels: The label for each token. 
        """
        assert len(tokens) == len(labels)
        self.tokens = tokens
        self.kgram_size = None

        # Store labels via lookup table
        self.classes = sorted(
            [label for label in set(labels) if not label.is_boundary])
        self.labels = [self.classes.index(
            label) if not label.is_boundary else None for label in labels]

        # add spacy NLP pipeline for POS tagging and dependency parsing
        self.nlp: spacy.language.Language | None = None

    def copy(self):
        '''
        Create a deep copy of the document.
        '''
        return copy.deepcopy(self)

    def labelmap(self, index: int):
        '''
        Returns the label for a given index.
        '''
        if index is None:
            return Classification.BOUNDARY()
        return self.classes[index]

    def __getitem__(self, index):
        """
        Returns the token and label for a given index.
        If [kgramSize] is set, the token is a kgram of size [kgramSize].
        """
        if self.kgram_size == None:
            return self.tokens[index], self.labels[index]
        else:
            center = int(self.kgram_size/2)
            context = [Token.BOUNDARY()]*self.kgram_size
            context[center] = self.tokens[index]
            # This goes up and down from the center and collects the context, stops if it encounters boundary
            for direction in [-1, 1]:
                for j in range(1, center+1):
                    token = self.tokens[index+direction*j] if 0 <= index + \
                        direction*j < len(self.tokens) else Token.BOUNDARY()
                    if token.is_boundary:
                        break
                    context[center+direction*j] = token

            return kGram(context), self.labels[index]

    def __len__(self):
        return len(self.tokens)

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def class_distribution(self):
        """
        Returns the distribution of classes in the document, each entry ranging from 0 to 1.
        """
        total = 0.
        dist = [0. for _ in self.classes]
        for label in self.labels:
            if label == None:
                continue
            total += 1
            dist[label] += 1
        return [d/total for d in dist]

    def kGrams(self, n: int = 3):
        '''
        Returns a new document with k-gram tokens of size n.
        '''
        assert n % 2 == 1, "only odd kgrams are supported"
        document = self.copy()
        document.kgram_size = n
        return document

    def split(self, split_on: list[str] = []) -> list['Document']:
        """
        Splits the document on boundaries and specified tokens and returns the resulting splits as a list of documents.
        NOTE: For performance reasons, the tokens are not copied, the splits are views on the original document.
        Parameters:
            split_on: A list of tokens to split on. If a token is found, the document is split at that point.
        """
        set_of_split_tokens = set(split_on)
        splits = []
        boundary_indices = []

        # Find indices where to split
        for i, x in enumerate(self.tokens):
            if x.is_boundary:
                boundary_indices.append((i, i+1))  # Boundary not included in split
            if x.text.strip() in set_of_split_tokens:
                boundary_indices.append((i+1, i+1))  # Include the split token in the following split
        boundary_indices.append((len(self.tokens), None))

        # Create splits from boundary indices
        start = 0
        for i in range(0, len(boundary_indices)):
            end = boundary_indices[i][0]  # End of previous split
            # Skip if the split is empty
            if (end-start) < 1:
                start = boundary_indices[i][1]
                continue
            # Shallow copy !
            document = Document([], [])
            document.classes = self.classes
            document.kgram_size = self.kgram_size
            document.tokens = self.tokens[start:end]
            document.labels = self.labels[start:end]
            splits.append(document)
            start = boundary_indices[i][1]  # Start of next split
        return splits

    def merge(self, split_documents: list['Document']) -> 'Document':
        """
        Merges a list of split documents into a single new document.
        Assumes the splits originated from this document to preserve boundaries.
        Parameters:
            split_documents: The list of split documents to merge.
        """
        # Collect labels from splits, preserving boundaries
        labels = []
        i = 0
        for split in split_documents:
            while self.tokens[i].is_boundary:
                labels.append(None)
                i += 1
            labels.extend(split.labels)
            i = len(labels)
        while i < len(self.tokens) and self.tokens[i].is_boundary:
            labels.append(None)
            i += 1

        document = self.copy()
        document.labels = labels
        # Sanity checks
        assert (len(self.tokens) == len(self.labels))
        assert (i == len(self.tokens))
        return document

    def enrich_with_spacy(self, nlp: spacy.language.Language):
        """
        Enriches the document with POS tags using SpaCy.
        Parameters:
            nlp: The SpaCy NLP pipeline to use for enrichment
        """
        if (self.tokens[0].pos != None and self.tokens[0].dep != None):
            print("WARN: Tried to add POS information twice to document! Skipping...")
            return self

        self.nlp = nlp
        sentences = self.split([".", "?", "!"])
        for sentence in sentences:
            words = [t.text for t in sentence.tokens]
            if any(w == "" for w in words):
                continue
            sentence.nlp = nlp
            sentence._tag_with_pos(sentence)

        # merge all sentences into one document
        document = self.merge(sentences)
        return document

    def _tag_with_pos(self, sentence) -> None:
        """
        Adds POS tags and dependency tags to each token in the sentence using SpaCy. 
        The POS tag will be stored as 'token.pos',  and the dependency tag as 'token.dep'.
        """
        nlp = self.nlp
        assert (nlp is not None)
        words = [token.text for token in sentence.tokens if token.text.strip() != '']
        doc = Doc(nlp.vocab, words=words)
        for name, proc in nlp.pipeline:
            if name != "tokenizer":  # Skip tokenizer as already tokenized
                doc = proc(doc)
        for token_obj, token in zip(doc, sentence.tokens):
            token.pos = token_obj.pos_  # include pos tag
            token.dep = token_obj.dep_  # include dependency tag

    def random_labeled(self):
        '''
        Returns a new document with random labels, preserves boundaries.
        '''
        document = self.copy()
        document.labels = \
            [random.randrange(len(self.classes))
             if label is not None else None for label in self.labels]  # Keep boundaries as None
        return document


def read_document(lines: Sequence[str], enrichWithSpacy: Optional[str] = None) -> Document:
    '''
    Creates a document from a list of lines in .iob format.
    Parameters:
        lines: Input lines in .iob format.
        enrichWithSpacy: If set, the document will be enriched with the specified SpaCy NLP pipeline.
    '''
    tokens = []
    labels = []
    for line in lines:
        # Define empty lines as boundary
        if line.strip() == "":
            tokens.append(Token.BOUNDARY())
            labels.append(Classification.BOUNDARY())
            continue
        # Extract data
        try:
            text, label = line.split("|")
        except ValueError:
            text, label = [" ", "O"]
        text = text.strip()
        if text == "":
            continue  # Skip empty lines
        label = label.strip().split("-")
        span = IOB(label[0])
        labeltext = label[1] if len(label) > 1 else ""

        tokens.append(Token(text=text))
        labels.append(Classification(labeltext, span))
    document = Document(tokens, labels)

    if enrichWithSpacy is not None:
        nlp = spacy.load(enrichWithSpacy)
        document = document.enrich_with_spacy(nlp)

    return document


def write_document(document: Document):
    '''
    Writes a document to a string in .iob format
    '''
    text = ""
    for token, label in document:
        # Boundaries are empty lines without label
        if (token.is_boundary):
            text += "\n"
            continue
        assert (label is not None)
        text += f"{token.text}\t|{document.labelmap(label)}\n"
    return text
