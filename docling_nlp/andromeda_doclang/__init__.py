"""NLP on DocLang documents. Use DoclangXDocument for the native record API."""

from typing import TYPE_CHECKING

import doclang

if TYPE_CHECKING or hasattr(doclang, "DoclangXDocument"):
    from doclang import (
        ArchiveLimits,
        DoclangDocument,
        DoclangXDocument,
        DocLangXDocumentRole,
    )
else:
    # docling-core currently requires doclang 0.11, which has no native API.
    from ._native import (
        ArchiveLimits,
        DoclangDocument,
        DocLangXDocument as DoclangXDocument,
        DocLangXDocumentRole,
    )

# Register the upstream document type before loading its consumer.
from ._runner import DocLangXNlp, source_text, token_ranges
from .views import DocLangXDocument, graph_edges, hierarchy

__all__ = [
    "ArchiveLimits",
    "DocLangXDocument",
    "DocLangXDocumentRole",
    "DocLangXNlp",
    "DoclangDocument",
    "DoclangXDocument",
    "graph_edges",
    "hierarchy",
    "source_text",
    "token_ranges",
]
