import torch

from NER.document import Document
from NER.feature_extractor import FeatureExtractor


class SimpleDataset(torch.utils.data.Dataset):
    """
    A dataset for models that are native python (i.e. do not use torch tensors). 
    Iterating yields a tuple of (features, tags) for each item in the dataset.
    """

    def __init__(self, document: Document, feature_extractor: FeatureExtractor):
        """
        Parameters:
            document: The document to create the dataset from.
            featureExtractor: The feature extractor to use for creating the dataset.
        """
        super().__init__()
        self.feature_extractor = feature_extractor
        self.matrix, self.tags = feature_extractor.create_matrix(document)

    def __len__(self):
        return len(self.matrix)

    def __getitem__(self, index):
        return self.matrix[index], self.tags[index]

    @staticmethod
    def collate(data):
        """
        Dummy collate function for use with DataLoader. Does not support batching.
        """
        assert (len(data) == 1)
        return data[0]


class SequenceDataset(torch.utils.data.Dataset):
    """
    A dataset for sequential models. 
    Iterating yields a tuple of (features, tags) for each sequence in the dataset.
    """

    def __init__(self, documents: list[Document], feature_extractor: FeatureExtractor):
        """
        Parameters:
            documents: The documents to create the dataset from.
            featureExtractor: The feature extractor to use for creating the dataset.
        """
        super().__init__()
        self.documents = documents
        self.feature_extractor = feature_extractor

    def __len__(self):
        return len(self.documents)

    def __getitem__(self, index):
        matrix = []
        tags = []
        for kgram, label in self.documents[index]:
            onehot = self.feature_extractor.feature_from_token(
                kgram).to_torch(self.feature_extractor.feature_size)  # type: ignore
            matrix.append(onehot)
            tags.append(label)
        return torch.stack(matrix), torch.tensor(tags).long()


class TransformerDataset(torch.utils.data.Dataset):
    '''
    Dataset for transformer models.
    '''

    def __init__(self, documents: list[Document]):

        super().__init__()
        self.documents = documents
        self.sentences = []
        self.pos_tags = []
        self.dep_tags = []
        # get all sentences from document
        for doc in self.documents:
            sentence = [token.text for token in doc.tokens]
            self.sentences.append(sentence)
            # get all POS tags from document
            pos_tags = [token.pos for token in doc.tokens]
            self.pos_tags.append(pos_tags)
            # get all dependency tags from document
            dep_tags = [token.dep for token in doc.tokens]
            self.dep_tags.append(dep_tags)
        self.labels = [doc.labels for doc in documents if doc.labels]

    def __len__(self):
        return len(self.documents)

    def __getitem__(self, index):
        tokens = self.sentences[index]
        labels = self.labels[index]
        pos_tags = self.pos_tags[index]
        dep_tags = self.dep_tags[index]
        return tokens, labels, pos_tags, dep_tags
