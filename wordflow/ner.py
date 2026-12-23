"""Optional English NER with spaCy (pip install -r requirements-optional.txt)."""

import time
from pathlib import Path

MODEL = "en_core_web_sm"


def visualize(text: str) -> tuple[list[tuple[str, str, str]], Path]:
    """Return (text, label, explanation) entities and the path of the saved HTML view."""
    try:
        import spacy
        from spacy import displacy
    except ImportError as exc:
        raise RuntimeError(
            "spaCy is not installed: pip install -r requirements-optional.txt"
        ) from exc
    try:
        nlp = spacy.load(MODEL)
    except OSError as exc:
        raise RuntimeError(f"Missing model: python -m spacy download {MODEL}") from exc
    doc = nlp(text)
    path = Path(f"ner_visualization_{int(time.time())}.html").resolve()
    path.write_text(displacy.render(doc, style="ent", page=True, jupyter=False), encoding="utf-8")
    return [(e.text, e.label_, spacy.explain(e.label_) or e.label_) for e in doc.ents], path
