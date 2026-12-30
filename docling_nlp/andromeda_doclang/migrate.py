"""One-way conversion for archives written by the old Andromeda DCLX writer."""

from __future__ import annotations

import csv
import io
from pathlib import Path
from urllib.parse import quote
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from . import ArchiveLimits, DoclangXDocument, source_text, token_ranges

# Only this importer knows the old column positions. DocLang owns parsing and
# validation of the resulting compact records and all regular archive I/O.
_COLUMNS = {
    "annotations/properties.csv": (
        "type subj_hash subj_name subj_path label confidence",
        "type xpath label confidence",
    ),
    "annotations/instances.csv": (
        "type subtype subj_hash subj_name subj_path conf hash ihash coor_i coor_j "
        "char_i char_j ctok_i ctok_j wtok_i wtok_j wtok-match name original",
        "type subtype xpath conf ehash ihash char_i char_j name original",
    ),
    "annotations/entities.csv": (
        "type subtype name entity_kind hash count parent parent_hash",
        "type subtype name ehash count",
    ),
    "annotations/relations.csv": (
        "flvr name conf hash_i hash_j name_i name_j",
        "name conf hash_i hash_j",
    ),
}
_KEEP = {
    "annotations/document_reference.bib",
    "annotations/references.bib",
    "annotations/edges.csv",
}


def _convert_csv(path: str, data: bytes) -> bytes:
    old, new = (s.split() for s in _COLUMNS[path])
    reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
    header = next(reader, [])
    if header == new:
        return data
    if path == "annotations/relations.csv" and header == ["doclang_xpath", *old]:
        old = header
    if header != old:
        raise ValueError(f"Unknown CSV header in {path}")
    out = io.StringIO(newline="")
    writer = csv.writer(out)
    writer.writerow(new)
    for row in reader:
        if not row:
            continue
        values = dict(zip(old, row, strict=True))
        values["xpath"] = values.get("subj_path", "").removeprefix("#")
        values["ehash"] = values.get("hash", "")
        writer.writerow([values[key] for key in new])
    return out.getvalue().encode()


def _toc(data: bytes) -> bytes:
    root = ET.fromstring(data)
    toc = root.find("toc")
    if toc is None:
        return data
    root.remove(toc)
    for entry in toc:
        if entry.tag != "entry" or not entry.get("xpath"):
            raise ValueError("Expected a ToC entry with a source XPath")
        target = entry.attrib["xpath"].removeprefix("#")
        heading = ET.SubElement(root, "heading")
        href = ET.SubElement(heading, "href", uri="#" + quote(target, safe=""))
        href.tail = entry.findtext("description") or target
    return ET.tostring(root, encoding="utf-8")


def convert_legacy(source: Path, destination: Path) -> None:
    """Write a new archive. Refuse ambiguous spans and dangling relations."""
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    limits = ArchiveLimits()
    if source.stat().st_size > limits.max_archive_bytes:
        raise ValueError("Archive exceeds DocLang size limit")
    payload = io.BytesIO()
    keep = {}
    with ZipFile(source) as src, ZipFile(payload, "w") as out:
        entries = src.infolist()
        if (
            len(entries) > limits.max_entries
            or len(set(src.namelist())) != len(entries)
            or sum(item.file_size for item in entries) > limits.max_total_bytes
        ):
            raise ValueError("Duplicate archive paths or archive limits exceeded")
        for item in entries:
            path = item.filename
            if (
                item.file_size > limits.max_entry_bytes
                or item.file_size
                > limits.max_compression_ratio * max(1, item.compress_size)
            ):
                raise ValueError(f"Archive limit exceeded for {path}")
            data = src.read(item)
            if path in _KEEP:
                keep["context/legacy/" + Path(path).name] = data
                continue
            if path in _COLUMNS:
                data = _convert_csv(path, data)
            elif path == "annotations/toc.dclg":
                data = _toc(data)
            out.writestr(path, data, compress_type=item.compress_type)

    doc = DoclangXDocument()
    if not doc.read_bytes(payload.getvalue()):
        raise ValueError(doc.last_error())
    for path, data in keep.items():
        if path in doc.archive_paths():
            raise ValueError(f"Existing legacy attachment at {path}")
        doc.set_part_bytes(path, data, "application/octet-stream")
    for row in doc.properties():
        source_text(doc, row["xpath"])
    rows = doc.instances()
    token_ranges(doc, rows)
    locations: dict[int, tuple[str, int, int]] = {}
    for row in rows:
        span = (row["xpath"], row["char_i"], row["char_j"])
        if locations.setdefault(row["ihash"], span) != span:
            raise ValueError(
                f"Occurrence {row['ihash']} refers to multiple source spans"
            )
    ids = set(locations) | {row["ehash"] for row in doc.entities()}
    for rel in doc.relations():
        if not {rel["hash_i"], rel["hash_j"]} <= ids:
            raise ValueError(f"Unresolved endpoint for {rel['name']}")
    # The SDK fills in OPC relationships and part types at write time.
    data = doc.write_bytes()
    restored = DoclangXDocument()
    if not restored.read_bytes(data):
        raise ValueError(restored.last_error())
    report = restored.validate_dclx()
    if not report["ok"]:
        raise ValueError(report["errors"])
    with destination.open("xb") as f:
        f.write(data)
