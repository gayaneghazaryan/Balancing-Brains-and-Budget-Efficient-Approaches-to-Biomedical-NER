"""
Feature extraction for Named Entity Recognition (NER) using k-grams.
This module provides a class to extract features from a given document
and create a feature matrix for training a machine learning model.
"""

from NER.document import Document, read_document
from NER.math import SparseVector
from NER.token import kGram


def normalize_input(word):
    """
    Normalize the input word.
    """
    # normalize word to lowercase
    return word.lower()


class FeatureExtractor():
    """
    Class to set up a list of features from the data.
    """

    def __init__(self, kgram_data: Document, feature_set: dict):
        assert (kgram_data.kgram_size is not None)
        self.kgram_data = kgram_data
        self.feature_set = feature_set
        self.features_number, self.number_features = self.feature_extraction()
        self.feature_size = len(self.number_features.keys())

    def feature_extraction(self):
        """
        Extract features from the data.
        """
        # Initialize features
        features_number = {"#": 0, "<UNK>": 1}
        number_features = {0: "#", 1: "<UNK>"}
        id = 2
        # Iterate through the kgram data for each feature
        for feature in self.feature_set.keys():
            if self.feature_set[feature]:
                for kgram, tag in self.kgram_data:
                    tokens = kgram.tokens  # type: ignore
                    word = kgram.text
                    pos_tags = [token.pos for token in tokens]
                    dep_tags = [token.dep for token in tokens]
                    pos = pos_tags[int(len(tokens)/2)] if pos_tags else None  # type: ignore
                    dep = dep_tags[int(len(tokens)/2)] if dep_tags else None  # type: ignore

                    # extract all features from dictionary
                    if feature == "word" or feature == "context_word" or feature == "main_word":
                        for token in tokens:

                            word = normalize_input(token.text)
                            key = f"{feature}_{word}"
                            if key not in features_number.keys():
                                features_number[key] = id
                                number_features[id] = key
                                id += 1

                    elif feature == "capitalization":
                        # check if any letter is uppercase

                        key = f"{feature}"
                        key2 = f"no_{feature}"
                        if key not in features_number.keys():
                            features_number[key] = id
                            number_features[id] = key
                            id += 1
                        if key2 not in features_number.keys():
                            features_number[key2] = id
                            number_features[id] = key2
                            id += 1
                        break

                    elif feature == "hyphen":
                        # check for hyphen
                        key = f"{feature}"
                        key2 = f"no_{feature}"
                        if key not in features_number.keys():
                            features_number[key] = id
                            number_features[id] = key
                            id += 1
                        if key2 not in features_number.keys():
                            features_number[key2] = id
                            number_features[id] = key2
                            id += 1
                        break

                    # encode position of the word in the kgram
                    elif feature == "context_position" and self.feature_set["context_word"]:
                        kgram_size = len(kgram.tokens)  # type: ignore
                        for token in tokens:
                            word = normalize_input(token.text)
                            for i in range(0, int((kgram_size)/2)+1):
                                key1 = f"{word}_{i}"
                                key2 = f"{word}_{-i}"
                                if key1 not in features_number.keys():
                                    features_number[key1] = id
                                    number_features[id] = key1
                                    id += 1
                                if key2 not in features_number.keys():
                                    features_number[key2] = id
                                    number_features[id] = key2
                                    id += 1
                        # add UNK position
                        for i in range(1, int((kgram_size)/2)+1):
                            key1 = f"<UNK>_{i}"
                            key2 = f"<UNK>_{-i}"
                            if key1 not in features_number.keys():
                                features_number[key1] = id
                                number_features[id] = key1
                                id += 1
                            if key2 not in features_number.keys():
                                features_number[key2] = id
                                number_features[id] = key2
                                id += 1
                    # encode number feature
                    elif feature == "number":
                        # check if any letter is a digit
                        key = f"{feature}"
                        key2 = f"no_{feature}"
                        if key not in features_number.keys():
                            features_number[key] = id
                            number_features[id] = key
                            id += 1
                        if key2 not in features_number.keys():
                            features_number[key2] = id
                            number_features[id] = key2
                            id += 1
                        break

                    elif feature == "hyphen":
                        key = f"{feature}"
                        key2 = f"no_{feature}"
                        if key not in features_number.keys():
                            features_number[key] = id
                            number_features[id] = key
                            id += 1
                        if key2 not in features_number.keys():
                            features_number[key2] = id
                            number_features[id] = key2
                            id += 1
                        break

                    elif feature == "POS":  # main word
                        # extract all POS tags labels
                        if pos is not None:
                            key = f"POS_{pos}"
                            if key not in features_number.keys():
                                features_number[key] = id
                                number_features[id] = key
                                id += 1

                    elif feature == "dependency":  # main word
                        # extract all dependency labels
                        if dep is not None:
                            key = f"DEP_{dep}"
                            if key not in features_number.keys():
                                features_number[key] = id
                                number_features[id] = key
                                id += 1

                    elif feature == "context_POS":
                        kgram_size = len(kgram.tokens)  # type: ignore
                        for token in tokens:

                            for i in range(0, int((kgram_size)/2)+1):
                                key1 = f"POS_{token.pos}_{i}"
                                key2 = f"POS_{token.pos}_{-i}"
                                if key1 not in features_number.keys():
                                    features_number[key1] = id
                                    number_features[id] = key1
                                    id += 1
                                if key2 not in features_number.keys():
                                    features_number[key2] = id
                                    number_features[id] = key2
                                    id += 1

                    elif feature == "context_dependency":
                        kgram_size = len(kgram.tokens)  # type: ignore
                        for token in tokens:

                            for i in range(0, int((kgram_size)/2)+1):
                                key1 = f"DEP_{token.dep}_{i}"
                                key2 = f"DEP_{token.dep}_{-i}"
                                if key1 not in features_number.keys():
                                    features_number[key1] = id
                                    number_features[id] = key1
                                    id += 1
                                if key2 not in features_number.keys():
                                    features_number[key2] = id
                                    number_features[id] = key2
                                    id += 1

        return features_number, number_features

    def feature_from_token(self, kgram: kGram):
        """
        Extract features for each kgram.
        """
        if kgram.is_boundary:
            return None
        tokens = kgram.tokens  # type:ignore
        vector = []
        counter = 0
        center = int(len(tokens)/2)
        for token in tokens:
            if token.is_boundary:
                vector.append(0)
            else:
                # basic word feature
                if self.feature_set["word"]:
                    norm_token = normalize_input(token.text)
                    key = f"word_{norm_token}"
                    # check if word is in features
                    if key not in self.features_number.keys():
                        vector.append(self.features_number["<UNK>"])
                    else:
                        vector.append(self.features_number[key])

                # context word and main word
                if self.feature_set["context_word"] or self.feature_set["main_word"]:
                    norm_token = normalize_input(token.text)
                    # check if word is main word
                    if counter == center and self.feature_set["main_word"]:

                        key = f"main_word_{norm_token}"
                        if key not in self.features_number.keys():
                            # check if the word is in the features
                            vector.append(self.features_number["<UNK>"])
                        else:
                            vector.append(self.features_number[key])
                        # check capitalization of main word
                        if (self.feature_set["capitalization"]):
                            if any(c.isupper() for c in token.text):
                                key = f"capitalization"
                            else:
                                key = f"no_capitalization"
                                vector.append(self.features_number[key])

                        if (self.feature_set["hyphen"]):
                            if "-" in token.text:
                                key = f"hyphen"
                                vector.append(self.features_number[key])
                            else:
                                key = f"no_hyphen"
                                vector.append(self.features_number[key])

                        if self.feature_set["number"]:
                            if any(c.isdigit() for c in token.text):
                                key = f"number"
                            else:
                                key = f"no_number"
                            vector.append(self.features_number[key])

                        # check if the main word contains a hyphen
                        if self.feature_set.get("hyphen"):
                            if "-" in token.text:
                                key = f"hyphen"
                            else:
                                key = f"no_hyphen"
                            vector.append(self.features_number[key])

                    # check if word is context word
                    elif counter != center and self.feature_set["context_word"]:
                        key = f"context_word_{norm_token}"

                        if key not in self.features_number.keys():
                            # check if the word is in the features
                            vector.append(self.features_number["<UNK>"])
                            i = counter + \
                                int(len(tokens)/2) - len(tokens)+1
                            key = f"<UNK>_{i}"
                            vector.append(self.features_number[key])
                        else:
                            vector.append(self.features_number[key])
                            i = counter + \
                                int(len(tokens)/2) - len(tokens)+1
                            key = f"{norm_token}_{i}"
                            vector.append(self.features_number[key])

                if counter == center and self.feature_set["POS"]:
                    # extract POS tag for the main word
                    if token.pos is not None:
                        key = f"POS_{token.pos}"
                        vector.append(self.features_number[key])
                elif counter != center and self.feature_set["context_POS"]:
                    i = counter + \
                        int(len(tokens)/2) - len(tokens)+1
                    key = f"POS_{token.pos}_{i}"
                    vector.append(self.features_number[key])

                if counter == center and self.feature_set["dependency"]:
                    # extract POS tag for the main word
                    if token.dep is not None:
                        key = f"DEP_{token.dep}"
                        if key in self.features_number:
                            vector.append(self.features_number[key])
                elif counter != center and self.feature_set["context_dependency"]:
                    i = counter + \
                        int(len(tokens)/2) - len(tokens)+1
                    key = f"DEP_{token.dep}_{i}"
                    if key in self.features_number:
                        vector.append(self.features_number[key])

            counter += 1
        return SparseVector.as_onehot(vector)

    def create_matrix(self, data=None):
        """
        Create a matrix from the data and features.
        """
        if data == None:
            data = self.kgram_data
        matrix = []
        tags = []
        for kgram, tag in data:
            feature_vector = self.feature_from_token(kgram)
            if (feature_vector is None):
                continue
            matrix.append(feature_vector)
            tags.append(tag)

        return matrix, tags

    def save_features_as_text(self, path: str):
        with open(path, "w") as f:
            for key in self.number_features:
                f.write(f"{key}, {self.number_features[key]}\n")


if __name__ == "__main__":
    with open("./dev.iob", "r") as file:
        document = read_document(file.readlines(), "en_core_web_sm")
    # Enrich the document with POS tags

    kgram_data = document.kGrams(3)

    # Define the feature set
    feature_set = {
        "word": False,
        "context_word": True,
        "main_word": True,
        "capitalization": True,
        "context_position": True,
        "number": True,
        "POS": True,
        "context_POS": True,
        "dependency": True,
        "context_dependency": True,
        "hyphen": False
    }
    feature_extractor = FeatureExtractor(kgram_data, feature_set)
    data = feature_extractor.create_matrix()
    print(f"Feature size: {feature_extractor.feature_size}")
