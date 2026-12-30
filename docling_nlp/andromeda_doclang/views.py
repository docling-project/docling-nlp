"""Derived graph and DataFrame views. No additional document state is serialized."""

from __future__ import annotations

from . import DoclangXDocument, DocLangXNlp, source_text, token_ranges


def hierarchy(doc: DoclangXDocument, **filters) -> list[dict]:
    """Classify suffixes against all mentions, even when the query is filtered."""
    exact = {
        (r["type"], r["subtype"], r["name"]) for r in DoclangXDocument.instances(doc)
    }
    entities = DoclangXDocument.entities(doc)
    ids = {(r["type"], r["subtype"], r["name"]): r["ehash"] for r in entities}
    rows = DoclangXDocument.query_entities(doc, **filters) if filters else entities
    for row in rows:
        kind = row["type"], row["subtype"]
        parent = row["name"].partition(" ")[2]
        parent_id = ids.get((*kind, parent))
        row.update(
            entity_kind="exact" if (*kind, row["name"]) in exact else "derived",
            parent=parent if parent_id is not None else "",
            parent_hash=parent_id or 0,
        )
    return rows


def graph_edges(doc: DoclangXDocument, mode: str = "terms") -> list[dict]:
    """Derive occurrence links, taxonomy and model relations from current rows."""
    if mode not in {"terms", "all", "none"}:
        raise ValueError("Expected terms, all or none")
    entities = [
        row
        for row in hierarchy(doc)
        if mode == "all"
        or row["entity_kind"] == "exact"
        or (mode == "terms" and row["type"] == "term")
    ]
    included = {row["ehash"] for row in entities}
    edges = []

    def add(name, start, end):
        edges.append({"name": name, "hash_i": start, "hash_j": end, "count": 1})

    for row in entities:
        if row["parent"] and row["parent_hash"] in included:
            add("tax-up", row["ehash"], row["parent_hash"])
            add("tax-dn", row["parent_hash"], row["ehash"])
    for row in DoclangXDocument.instances(doc):
        if row["ehash"] in included:
            add("to-instances", row["ehash"], row["ihash"])
            add("to-entities", row["ihash"], row["ehash"])
    for row in DoclangXDocument.relations(doc):
        add(row["name"], row["hash_i"], row["hash_j"])
    return edges


def _frame(rows, columns):
    import pandas as pd

    # Building arrays directly avoids float coercion of large unsigned IDs.
    dtypes = dict.fromkeys(
        "type subtype label name original subj_path entity_kind parent name_i name_j".split(),
        "string",
    )
    dtypes.update({"conf": "Float32", "confidence": "Float32", "wtok-match": "boolean"})
    return pd.DataFrame(
        {
            key: pd.array([r.get(key) for r in rows], dtype=dtypes.get(key, "UInt64"))
            for key in columns.split()
        }
    )


class DocLangXDocument(DoclangXDocument):
    """Compatibility view for callers of the older DataFrame interface."""

    _edge_mode = "terms"

    def apply_nlp(self, models, progress_every=25):
        runner = DocLangXNlp(models)
        if not runner.initialised() or not runner.apply(self, progress_every):
            raise RuntimeError(runner.last_error())
        return True

    def at(self, *, xpath, mode="auto"):
        if mode in {"auto", "text"} and "/ldiv[" in xpath:
            return source_text(self, xpath)
        return super().at(xpath=xpath, mode=mode)

    def token_ranges(self, instance):
        return token_ranges(
            self,
            {
                "xpath": instance.get("xpath") or instance["subj_path"],
                "char_i": int(instance["char_i"]),
                "char_j": int(instance["char_j"]),
                "original": instance["original"],
            },
        )

    def query_instances(self, *, subj_path="", **filters):
        if subj_path:
            filters["xpath"] = subj_path
        rows = super().query_instances(**filters)
        for row, span in zip(rows, token_ranges(self, rows), strict=True):
            path = row["xpath"]
            coords = self.table_coordinates(path) if "/table[" in path else None
            i, j = coords or (None, None)
            row.update(span, subj_path=path, hash=row["ehash"], coor_i=i, coor_j=j)
        return _frame(
            rows,
            "type subtype subj_path conf hash ihash coor_i coor_j "
            "char_i char_j ctok_i ctok_j wtok_i wtok_j wtok-match name original",
        )

    def query_properties(self, *, subj_path="", **filters):
        if subj_path:
            filters["xpath"] = subj_path
        rows = super().query_properties(**filters)
        for row in rows:
            row["subj_path"] = row["xpath"]
        return _frame(rows, "type subj_path label confidence")

    def query_entities(self, *, entity_kind="", **filters):
        rows = hierarchy(self, **filters)
        if entity_kind:
            rows = [r for r in rows if r["entity_kind"] == entity_kind]
        for row in rows:
            row["hash"] = row["ehash"]
        return _frame(
            rows, "type subtype name entity_kind hash count parent parent_hash"
        )

    def query_relations(self, *, name_i="", name_j="", name_contains="", **filters):
        names = {r["ehash"]: r["name"] for r in super().entities()}
        names.update({r["ihash"]: r["name"] for r in super().instances()})
        rows = []
        for row in super().query_relations(**filters):
            left, right = names.get(row["hash_i"], ""), names.get(row["hash_j"], "")
            if (name_i and left != name_i) or (name_j and right != name_j):
                continue
            if not any(name_contains in s for s in (left, right, row["name"])):
                continue
            rows.append(dict(row, name_i=left, name_j=right))
        return _frame(rows, "name conf hash_i hash_j name_i name_j")

    def materialize_edges(self, derived_entity_mode="terms"):
        self._edge_mode = derived_entity_mode

    def query_edges(self, name="", hash_i=0, hash_j=0, min_count=0):
        rows = [
            row
            for row in graph_edges(self, self._edge_mode)
            if (not name or row["name"] == name)
            and (not hash_i or row["hash_i"] == hash_i)
            and (not hash_j or row["hash_j"] == hash_j)
            and row["count"] >= min_count
        ]
        return _frame(rows, "name hash_i hash_j count")

    instances = query_instances
    properties = query_properties
    entities = query_entities
    relations = query_relations
    edges = query_edges
