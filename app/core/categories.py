"""Category registry - loads, validates, mutates and persists the category
configuration (config/categories.yaml). Thread-safe so the API can edit
categories while requests are being classified."""
from __future__ import annotations

import re
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml


@dataclass
class SubIssue:
    name: str
    examples: list[str] = field(default_factory=list)


@dataclass
class Category:
    id: str
    name: str
    description: str = ""
    team: str = "General Support"
    sla_hours: int = 48
    keywords: list[str] = field(default_factory=list)
    sub_issues: list[SubIssue] = field(default_factory=list)
    examples: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict) -> "Category":
        subs = [SubIssue(**s) if isinstance(s, dict) else SubIssue(name=str(s)) for s in d.get("sub_issues", []) or []]
        return cls(
            id=d["id"],
            name=d.get("name", d["id"].replace("_", " ").title()),
            description=(d.get("description") or "").strip(),
            team=d.get("team", "General Support"),
            sla_hours=int(d.get("sla_hours", 48)),
            keywords=[str(k) for k in d.get("keywords", []) or []],
            sub_issues=subs,
            examples=[str(e) for e in d.get("examples", []) or []],
        )

    def to_dict(self) -> dict:
        return asdict(self)


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "category"


class CategoryRegistry:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.RLock()
        self._categories: dict[str, Category] = {}
        self.version = 0
        self.reload()

    # ------------------------------------------------------------------ io
    def reload(self) -> None:
        with self._lock:
            data = yaml.safe_load(self.path.read_text(encoding="utf-8")) or {}
            cats = [Category.from_dict(c) for c in data.get("categories", [])]
            self._validate(cats)
            self._categories = {c.id: c for c in cats}
            self.version += 1

    def save(self) -> None:
        with self._lock:
            header = (
                "# Complaint category configuration (managed by the API and editable by hand).\n"
                "# See README -> 'Configuring categories' for the field reference.\n"
            )
            body = yaml.safe_dump(
                {"categories": [c.to_dict() for c in self._categories.values()]},
                allow_unicode=True, sort_keys=False, width=140,
            )
            self.path.write_text(header + body, encoding="utf-8")

    @staticmethod
    def _validate(cats: list[Category]) -> None:
        ids = [c.id for c in cats]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate category ids in configuration")
        for c in cats:
            if len(c.examples) < 3:
                raise ValueError(f"Category '{c.id}' needs at least 3 training examples")

    # -------------------------------------------------------------- queries
    def all(self) -> list[Category]:
        with self._lock:
            return list(self._categories.values())

    def get(self, cat_id: str) -> Category | None:
        return self._categories.get(cat_id)

    def by_name(self, name: str) -> Category | None:
        key = name.strip().lower()
        for c in self._categories.values():
            if c.name.lower() == key or c.id == key or c.id == slugify(name):
                return c
        return None

    # ------------------------------------------------------------ mutation
    def upsert(self, cat: Category) -> Category:
        with self._lock:
            self._validate([c for c in self._categories.values() if c.id != cat.id] + [cat])
            self._categories[cat.id] = cat
            self.version += 1
            self.save()
            return cat

    def delete(self, cat_id: str) -> bool:
        with self._lock:
            if cat_id == "other":
                raise ValueError("The 'other' fallback category cannot be deleted")
            if cat_id not in self._categories:
                return False
            del self._categories[cat_id]
            self.version += 1
            self.save()
            return True

    def add_examples(self, cat_id: str, examples: list[str]) -> Category:
        with self._lock:
            cat = self._categories[cat_id]
            existing = set(cat.examples)
            cat.examples.extend(e for e in examples if e and e not in existing)
            self.version += 1
            self.save()
            return cat
