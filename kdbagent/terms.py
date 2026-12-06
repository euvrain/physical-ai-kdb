"""The ontology terms in the kDB, by a short key the models can choose from.

The agents never write a Term IRI themselves. They pick a key from the menu this module builds
(such as "libero-spatial" or "franka-panda"), and the code maps the key to the Term's IRI. A key
that is not on the menu is sent back to the model, so a result can never cite a term that does
not exist.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml


@dataclass
class Term:
    key: str  # the file name without .md, such as libero-spatial
    ontology: str  # robotics, datasets or vla-datasets
    kind: str  # the folder: tasks, benchmarks, embodiments, perturbations, collection, roles, models
    iri: str
    label: str
    alt_labels: list[str] = field(default_factory=list)
    broader: list[str] = field(default_factory=list)  # keys
    scope: str = ""


def _frontmatter(path: Path) -> dict:
    text = path.read_text()
    if not text.startswith("---"):
        return {}
    return yaml.safe_load(text.split("---", 2)[1]) or {}


@lru_cache(maxsize=4)
def load(root: Path) -> dict[str, Term]:
    """Every Term page under kdb/ontology, by key. A key that two ontologies share gets the ontology as a prefix."""
    out: dict[str, Term] = {}
    for path in sorted((Path(root) / "ontology").glob("*/*/*.md")):
        fm = _frontmatter(path)
        if fm.get("type") != "Term" or not fm.get("iri"):
            continue
        ontology, kind = path.parts[-3], path.parts[-2]
        key = path.stem if path.stem not in out else f"{ontology}/{path.stem}"
        body = path.read_text().split("---", 2)[2].strip().split("[^")[0].strip()
        out[key] = Term(key, ontology, kind, fm["iri"], fm.get("pref_label") or fm.get("title") or key,
                        list(fm.get("alt_labels") or []), [Path(b).stem for b in fm.get("broader") or []], body)
    return out


def by_kind(root: Path, *kinds: str, ontologies: tuple[str, ...] = ()) -> dict[str, Term]:
    return {k: t for k, t in load(root).items() if t.kind in kinds and (not ontologies or t.ontology in ontologies)}


def menu(terms: dict[str, Term]) -> str:
    """One line per term for a prompt: key, label, other labels and what it means."""
    lines = []
    for t in terms.values():
        alts = f" (also: {', '.join(t.alt_labels)})" if t.alt_labels else ""
        lines.append(f"- {t.key}: {t.label}{alts}. {t.scope}")
    return "\n".join(lines)


def iri(root: Path, key: str | None) -> str | None:
    if not key:
        return None
    t = load(root).get(key)
    return t.iri if t else None


def narrower(root: Path, key: str) -> set[str]:
    """The key and every term below it, so a query for manipulation also finds pick-and-place."""
    terms = load(root)
    out, frontier = {key}, [key]
    while frontier:
        k = frontier.pop()
        for t in terms.values():
            if k in t.broader and t.key not in out:
                out.add(t.key)
                frontier.append(t.key)
    return out


def find(root: Path, text: str) -> list[Term]:
    """Terms whose key, label or other labels match text, ignoring case and punctuation."""
    want = _norm(text)
    return [t for t in load(root).values()
            if want and (want == _norm(t.key) or want == _norm(t.label) or any(want == _norm(a) for a in t.alt_labels))]


def _norm(s: str) -> str:
    return "".join(c for c in s.lower() if c.isalnum())
