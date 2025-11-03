"""
Functions for managing global defaults in the NER module.
"""
import torch


# Global singleton state to store default settings
_state = {}


def torch_set_default_device():
    if "default_device" in _state:
        return
    # Set torch default device to the best available option
    if torch.mps.is_available():
        torch.set_default_device("mps")
    elif torch.cuda.is_available():
        torch.set_default_device("cuda")
    else:
        torch.set_default_device("cpu")
    _state["default_device"] = torch.get_default_device()


def get_default_spacy_model() -> str:
    """
    Returns the default Spacy model.
    """
    if "default_spacy_model" not in _state:
        _state["default_spacy_model"] = "en_core_web_sm"
    return _state["default_spacy_model"]
