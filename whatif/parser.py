"""Turn plain-English what-if questions into Scenario objects.

Handles e.g.:
    "What if product prices increase by 10%?"
    "What if marketing spending doubles?"
    "What if employee costs increase?"            (no magnitude -> assumes +10%, says so)
    "What if demand decreases by 20% and prices rise 5%?"
    "What if we halve marketing over the next 6 months?"
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .simulate import LEVER_LABELS, Scenario

# Order matters only for tie-breaking; the earliest match within a clause wins.
_LEVER_PATTERNS = {
    "payroll": r"employee|labou?r|payroll|salar(?:y|ies)|wages?|staff|headcount|hiring",
    "marketing": r"marketing|advertis\w*|\bad\s*(?:spend|budget)\w*|promotions?",
    "unit_cost": r"\bcogs\b|cost of goods|raw materials?|\bmaterials?\b|suppliers?|input costs?|unit costs?|"
                 r"production costs?|manufacturing costs?",
    "demand": r"demand|sales volumes?|\bvolumes?\b|customer traffic|footfall|\borders\b",
    "price": r"\bprices?\b|\bpricing\b",
}
_UP = re.compile(r"increas|\bris(?:e|es|ing)\b|\brose\b|\braise|\bgo(?:es)?\s+up|\bup\b|\bgrow|\bhigher|"
                 r"\bjump|\bhike|\bsurge|\bclimb|\binflat|\bexpand|\bboost")
_DOWN = re.compile(r"decreas|\bdrop|\bfall|\bfell\b|\bcut|\breduc|\blower|\bdown\b|declin|shrink|\bslash|"
                   r"\bdip|\bslump|\bplunge|\bhalv|\bdiscount")
_SPLIT = re.compile(r"\s*(?:,|;|&|\band\b|\bwhile\b|\bbut\b|\bplus\b|\bwith\b)\s*")
_PCT = re.compile(r"(\d+(?:\.\d+)?)\s*(?:%|percent|per\s*cent)")
_TIMES = re.compile(r"(\d+(?:\.\d+)?)\s*x\b")
_HORIZON = re.compile(r"(?:over|for|in|during)?\s*(?:the\s+)?next\s+(?:(\d+)\s*)?(week|month|quarter|year)s?")
_WEEKS_PER = {"week": 1, "month": 4.33, "quarter": 13, "year": 52}


class ParseError(ValueError):
    pass


@dataclass
class ParsedQuestion:
    text: str
    scenario: Scenario
    horizon_weeks: int | None = None
    notes: list = field(default_factory=list)


def _find_lever(clause: str):
    best, best_pos = None, None
    for lever, pat in _LEVER_PATTERNS.items():
        m = re.search(pat, clause)
        if m and (best_pos is None or m.start() < best_pos):
            best, best_pos = lever, m.start()
    return best


def _direction(clause: str):
    up, down = _UP.search(clause), _DOWN.search(clause)
    if up and down:
        return "up" if up.start() < down.start() else "down"
    return "up" if up else "down" if down else None


def _magnitude(clause: str, label: str, default_pct: float):
    """Return (multiplier or None, note or None)."""
    if re.search(r"\b(?:doubl\w*|twice)\b", clause):
        return 2.0, None
    if re.search(r"\btripl\w*\b", clause):
        return 3.0, None
    if re.search(r"\bquadrupl\w*\b", clause):
        return 4.0, None
    if re.search(r"\b(?:halv\w*|half)\b", clause):
        return 0.5, None
    direction = _direction(clause)
    m = _TIMES.search(clause)
    if m:
        return float(m.group(1)), None
    m = _PCT.search(clause)
    if m:
        pct = float(m.group(1)) / 100
        if direction is None:
            return 1 + pct, f"Direction for {label} was unclear; assumed an increase of {pct:.0%}."
        return (1 + pct if direction == "up" else max(0.0, 1 - pct)), None
    if direction:
        pct = default_pct / 100
        mult = 1 + pct if direction == "up" else 1 - pct
        return mult, (f"No magnitude given for {label}; assumed a {'rise' if direction == 'up' else 'fall'} "
                      f"of {default_pct:.0f}%. Ask again with a number to override.")
    return None, None


def _parse_horizon(text: str):
    m = _HORIZON.search(text)
    if not m:
        return None, text
    count = int(m.group(1)) if m.group(1) else 1
    weeks = int(round(count * _WEEKS_PER[m.group(2)]))
    return max(4, min(weeks, 156)), (text[:m.start()] + " " + text[m.end():])


def parse_question(text: str, default_pct: float = 10.0) -> ParsedQuestion:
    original = text.strip()
    t = original.lower().rstrip("?!. ")
    t = re.sub(r"^\s*(?:what\s+(?:if|happens\s+if|would\s+happen\s+if|will\s+happen\s+if)|suppose|"
               r"how\s+would\s+it\s+change\s+if)\s*", "", t)
    horizon, t = _parse_horizon(t)

    changes, notes = {}, []
    for clause in _SPLIT.split(t):
        lever = _find_lever(clause)
        if not lever:
            continue
        mult, note = _magnitude(clause, LEVER_LABELS[lever].lower(), default_pct)
        if mult is None:
            continue
        changes[lever] = mult
        if note:
            notes.append(note)

    if not changes:
        raise ParseError(
            "I couldn't find a change to simulate. Try e.g. 'What if prices increase by 10%?', "
            "'What if marketing spend doubles?', 'What if employee costs rise 8%?', "
            "'What if demand falls by 20%?', or 'What if supplier costs go up 5%?'.")
    scenario = Scenario(name=original[:70] or "what-if", **changes)
    return ParsedQuestion(original, scenario, horizon, notes)
