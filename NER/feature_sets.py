"""
Contains convenience functions for feature sets.
"""


def feature_set_from_str(feature_string: str):
    """
    Create a feature set from its string representation.
    Can be inclusive (word+caps) or exclusive (all-word).
    """
    shorthand_to_feature = {"word": ["word"],
                            "ctx": ["context_word", "main_word", "context_position"],
                            "caps": ["capitalization"],
                            "num": ["number"],
                            "hyp": ["hyphen"],
                            "pos": ["POS", "context_POS"],
                            "dep": ["dependency", "context_dependency"]}

    feature_set = {
        "word": False, "context_word": False, "main_word": False, "capitalization": False,
        "context_position": False, "number": False, "POS": False, "context_POS": False, "dependency": False, "context_dependency": False, "hyphen": False
    }

    if feature_string.startswith("all"):
        for key in feature_set:
            feature_set[key] = True
        feature_list = feature_string.split("-")
        inclusive = False
    else:
        feature_list = feature_string.split("+")
        inclusive = True

    for shorthand in shorthand_to_feature:
        if shorthand in feature_list:
            for feature in shorthand_to_feature[shorthand]:
                feature_set[feature] = inclusive

    return feature_set
