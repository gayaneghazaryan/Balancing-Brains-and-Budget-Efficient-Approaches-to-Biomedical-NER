'''
Contains general dataclasses for working with tokens, labels and kgrams.
'''
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional


class IOB(Enum):
    '''
    Defines IOB (Inside-Outside-Beginning) tags for labels.
    '''
    Outside = "O"
    Begin = "B"
    Inside = "I"

    def __repr__(self):
        return f"{self.value}"


@dataclass(frozen=True)
class Classification:
    '''
    Represents a label consisting of a class name and an IOB tag.
    '''
    text: str
    iob: IOB
    is_boundary: bool = False

    @classmethod
    def BOUNDARY(cls):
        return cls("#", IOB.Outside, True)

    def __repr__(self):
        return f"{self.iob.value}-{self.text}" if self.text != "" else f"{self.iob.value}"

    def __lt__(self, other):
        return self.iob.value+self.text < other.iob.value + other.text


@dataclass
class Token:
    '''
    Represents a single text token.
    '''
    text: str
    is_boundary: bool = False
    pos: Optional[str] = None   # Part-of-speech tag
    dep: Optional[str] = None   # Dependency label

    @classmethod
    def BOUNDARY(cls):
        return cls("#", True)

    def __repr__(self):
        return f"Token({self.text})"


@dataclass(init=False)
class kGram(Token):
    '''
    Represents a k-gram token, meaning a token with n tokens as context.
    '''
    tokens: List[Token]

    def __init__(self, tokens: List[Token]):
        self.tokens = tokens
        center = int(len(tokens)/2)
        self.text = tokens[center].text
        self.is_boundary = tokens[center].is_boundary
        self.pos = tokens[center].pos
        self.dep = tokens[center].dep
