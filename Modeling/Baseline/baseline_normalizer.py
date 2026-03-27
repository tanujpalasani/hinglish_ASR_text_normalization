# baseline_normalizer.py

import re

# very small rule-based normalizer
REPLACEMENTS = {
    r"\bu\b": "you",
    r"\bur\b": "your",
    r"\bpls\b": "please",
    r"\bplz\b": "please",
    r"\bmsg\b": "message",
    r"\bthx\b": "thanks",
    r"\br\b": "are",
}

def normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)

    for pattern, repl in REPLACEMENTS.items():
        text = re.sub(pattern, repl, text)

    return text
