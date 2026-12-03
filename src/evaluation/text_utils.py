"""Small text helpers shared by evidence checking and answer evaluation."""

import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
NUMBER_PATTERN = re.compile(r"(?<![A-Za-z0-9.])\d+(?:\.\d+)?(?![A-Za-z0-9])")


def content_tokens(text):
    """Lower-case words and numbers with common English stop words removed."""

    return [
        token
        for token in TOKEN_PATTERN.findall(text.lower())
        if token not in ENGLISH_STOP_WORDS
    ]


def extract_numbers(text):
    """Return standalone numbers, ignoring commas used as separators."""

    return set(NUMBER_PATTERN.findall(re.sub(r"(?<=\d),(?=\d{3})", "", text)))
