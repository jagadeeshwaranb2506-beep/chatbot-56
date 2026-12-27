"""Knowledge base storage for built-in and user-taught Q&A entries."""

from __future__ import annotations

import json
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class KnowledgeEntry:
    """Single FAQ / intent entry in the chatbot knowledge base."""

    id: str
    category: str
    patterns: list[str]
    responses: list[str]
    suggestions: list[str] = field(default_factory=list)
    custom: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "category": self.category,
            "patterns": self.patterns,
            "responses": self.responses,
            "suggestions": self.suggestions,
            "custom": self.custom,
        }


class KnowledgeStore:
    """Loads built-in JSON knowledge and persists user-taught custom Q&As."""

    def __init__(
        self,
        base_path: Path,
        custom_path: Path | None = None,
    ) -> None:
        self.base_path = Path(base_path)
        self.custom_path = Path(custom_path) if custom_path else self.base_path.parent / "custom_knowledge.json"
        self._lock = threading.RLock()
        self._base_entries: list[KnowledgeEntry] = []
        self._custom_entries: list[KnowledgeEntry] = []
        self.reload()

    def reload(self) -> None:
        """Reload both built-in and custom knowledge files from disk."""
        with self._lock:
            self._base_entries = self._load_file(self.base_path, custom=False)
            self._custom_entries = (
                self._load_file(self.custom_path, custom=True)
                if self.custom_path.exists()
                else []
            )

    @staticmethod
    def _load_file(path: Path, custom: bool) -> list[KnowledgeEntry]:
        if not path.exists():
            return []
        raw = json.loads(path.read_text(encoding="utf-8"))
        items = raw.get("entries", [])
        entries: list[KnowledgeEntry] = []
        for item in items:
            entries.append(
                KnowledgeEntry(
                    id=str(item["id"]),
                    category=str(item.get("category", "custom" if custom else "general")),
                    patterns=[str(p) for p in item.get("patterns", []) if str(p).strip()],
                    responses=[str(r) for r in item.get("responses", []) if str(r).strip()],
                    suggestions=[str(s) for s in item.get("suggestions", [])],
                    custom=custom,
                )
            )
        return entries

    def _save_custom(self) -> None:
        self.custom_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"entries": [entry.to_dict() for entry in self._custom_entries]}
        self.custom_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def all_entries(self) -> list[KnowledgeEntry]:
        with self._lock:
            return [*self._base_entries, *self._custom_entries]

    def get_entry(self, entry_id: str) -> KnowledgeEntry | None:
        with self._lock:
            for entry in self.all_entries():
                if entry.id == entry_id:
                    return entry
            return None

    def add_custom_entry(
        self,
        question: str,
        answer: str,
        category: str = "custom",
    ) -> KnowledgeEntry:
        """Persist a new custom Q&A pair and return the created entry."""
        clean_q = question.strip()
        clean_a = answer.strip()
        if not clean_q or not clean_a:
            raise ValueError("Both question and answer must be non-empty.")

        entry = KnowledgeEntry(
            id=f"custom_{uuid.uuid4().hex[:8]}",
            category=category.strip() or "custom",
            patterns=[clean_q],
            responses=[clean_a],
            suggestions=[],
            custom=True,
        )
        with self._lock:
            self._custom_entries.append(entry)
            self._save_custom()
        return entry

    def delete_custom_entry(self, entry_id: str) -> bool:
        """Delete a custom entry by ID; built-in entries cannot be deleted."""
        with self._lock:
            before = len(self._custom_entries)
            self._custom_entries = [e for e in self._custom_entries if e.id != entry_id]
            if len(self._custom_entries) == before:
                return False
            self._save_custom()
            return True

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "builtin_entries": len(self._base_entries),
                "custom_entries": len(self._custom_entries),
                "total_entries": len(self._base_entries) + len(self._custom_entries),
            }
