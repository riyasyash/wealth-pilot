from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class DocumentPage:
    page_number: int
    content: str


@dataclass(frozen=True)
class LoadedContent:
    content: str
    source_format: str
    pages: tuple[DocumentPage, ...] = ()


class DocumentLoader(Protocol):
    def load(self, path: Path) -> LoadedContent:
        ...