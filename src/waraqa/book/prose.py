"""Text eligibility for additional reads of printed Arabic prose."""

import re

from ..alphabet import ARABIC_LETTER_RE, strip_diacritics
from ..ocr import Recognition
from .book_rules import is_credit
from .roles import Role

PROSE_ROLES = {Role.BODY, Role.MATN, Role.SHARH}
DIGITS = frozenset("0123456789٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹")
WORDS = re.compile(r"[^\W\d_]+(?:\s+[^\W\d_]+)*")


def is_prose(text: str) -> bool:
    if is_credit(text):
        return False
    digits = letters = 0
    for ch in text:
        if ARABIC_LETTER_RE.fullmatch(ch):
            letters += 1
        elif ch in DIGITS:
            digits += 1
        elif ch.isnumeric() or (ch.isalpha() and ch != "ـ"):
            return False
    # Allow short references in substantial prose. Marks and punctuation
    # must not make a column of numbers look like running text.
    return not digits or (letters >= 8 and 3 * digits < letters)


def preserves_numbers(old: Recognition, new: Recognition) -> bool:
    # On a numbered line only the words may change. Keep the exact references,
    # their signs, separators and position between runs of words in both orders.
    for before, after in ((old.text, new.text), (old.visual, new.visual)):
        if DIGITS.isdisjoint(before) and DIGITS.isdisjoint(after):
            continue
        if WORDS.split(strip_diacritics(before)) != WORDS.split(strip_diacritics(after)):
            return False
    return True
