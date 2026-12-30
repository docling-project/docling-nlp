import subprocess
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import pandas as pd
import pytest

from docling_nlp.andromeda_doclang import (
    DoclangDocument,
    DocLangXDocument,
    DoclangXDocument,
    DocLangXDocumentRole as Role,
    DocLangXNlp,
    graph_edges,
    source_text,
    token_ranges,
)
from docling_nlp.andromeda_doclang.migrate import convert_legacy


def create_legacy(path):
    xml = '<doclang version="0.7"><text>FeSe is a material.</text></doclang>'
    fese_hash = DocLangXDocument.hash("FeSe")

    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("document.xml", xml)
        archive.writestr(
            "annotations/properties.csv",
            "type,subj_hash,subj_name,subj_path,label,confidence\n"
            "language,123,text,/doclang[1]/text[1],en,0.99\n",
        )
        archive.writestr(
            "annotations/instances.csv",
            "type,subtype,subj_hash,subj_name,subj_path,conf,hash,ihash,coor_i,coor_j,char_i,char_j,ctok_i,ctok_j,wtok_i,wtok_j,wtok-match,name,original\n"
            f"term,,123,text,#/doclang[1]/text[1],1,{fese_hash},789,,,0,4,0,4,0,1,true,FeSe,FeSe\n",
        )
        archive.writestr(
            "annotations/relations.csv",
            "flvr,name,conf,hash_i,hash_j,name_i,name_j\n"
            f"42,contains,0.75,{fese_hash},789,FeSe,FeSe\n",
        )

        archive.writestr("annotations/document_reference.bib", b"original reference")
        archive.writestr("annotations/edges.csv", b"legacy graph")
        archive.writestr("assets/test.bin", b"original bytes")


def create_dclx(path):
    legacy = path.with_suffix(".legacy.dclx")
    create_legacy(legacy)
    before = legacy.read_bytes()
    convert_legacy(legacy, path)
    assert legacy.read_bytes() == before


def test_legacy_import_never_overwrites_input(tmp_path):
    src = tmp_path / "legacy.dclx"
    create_legacy(src)
    with pytest.raises(FileExistsError):
        convert_legacy(src, src)


@pytest.mark.parametrize(
    "problem, message",
    [
        ("source", "Source span"),
        ("relation", "Unresolved endpoint"),
        ("id", "multiple source spans"),
        ("schema", "Unknown CSV header"),
    ],
)
def test_legacy_import_rejects_inconsistent_annotations(tmp_path, problem, message):
    src = tmp_path / "legacy.dclx"
    create_legacy(src)
    invalid = tmp_path / "bad.dclx"
    with zipfile.ZipFile(src) as source, zipfile.ZipFile(invalid, "w") as out:
        for part in source.namelist():
            data = source.read(part)
            if problem == "source" and part == "document.xml":
                data = data.replace(b"FeSe", b"other")
            if problem == "relation" and part.endswith("relations.csv"):
                data = data.replace(b",789,", b",123,")
            if problem == "schema" and part.endswith("instances.csv"):
                data = data.replace(b"subj_path", b"unknown")
            if problem == "id" and part.endswith("instances.csv"):
                data += (
                    data.splitlines()[1]
                    .replace(b",0,4,", b",5,7,", 1)
                    .replace(b"FeSe,FeSe", b"is,is")
                    + b"\n"
                )
            out.writestr(part, data)
    with pytest.raises(ValueError, match=message):
        convert_legacy(invalid, tmp_path / "bad-output.dclx")
    assert not (tmp_path / "bad-output.dclx").exists()


def test_doclangx_document_read_query_write(tmp_path):
    path = tmp_path / "input.dclx"
    create_dclx(path)
    doc = DoclangXDocument()
    assert doc.read(str(path)), doc.last_error()
    assert doc.validate_dclx()["ok"]
    assert doc.get_part_bytes("assets/test.bin") == b"original bytes"
    assert (
        doc.get_part_bytes("context/legacy/document_reference.bib")
        == b"original reference"
    )
    assert doc.get_part_bytes("context/legacy/edges.csv") == b"legacy graph"
    assert "annotations/edges.csv" not in doc.archive_paths()
    assert doc.query_properties(type="language")[0]["label"] == "en"
    assert doc.query_entities(type="term", name_contains="Fe")[0]["count"] == 1
    assert doc.query_relations(name="contains", min_conf=0.9) == []
    assert doc.query_instances(name="missing") == []
    [mention] = doc.query_instances(entity_hash=doc.hash("FeSe"))
    assert mention["xpath"] == "/doclang[1]/text[1]"
    assert mention["ihash"] == 789
    assert sorted(r["name"] for r in graph_edges(doc)) == [
        "contains",
        "to-entities",
        "to-instances",
    ]
    assert doc.write(str(tmp_path / "out.dclx"))
    frame = DocLangXDocument()
    assert frame.read(str(tmp_path / "out.dclx"))
    assert isinstance(frame.properties(), pd.DataFrame)
    assert str(frame.properties().dtypes["confidence"]) == "Float32"
    assert str(frame.entities().dtypes["hash"]) == "UInt64"
    assert str(frame.instances().dtypes["wtok-match"]) == "boolean"
    assert pd.isna(frame.instances().loc[0, "coor_i"])
    assert frame.instances().loc[0, "ctok_j"] == 4
    assert frame.token_ranges(frame.instances().iloc[0]) == token_ranges(doc, mention)
    assert frame.query_instances(name="missing").columns.equals(
        frame.instances().columns
    )
    assert len(frame.query_edges(name="to-instances", hash_i=doc.hash("FeSe"))) == 1
    assert frame.query_relations(name="contains").loc[0, "name_i"] == "FeSe"


def test_doclangx_document_entities_are_collapsed_suffix_tree():
    names = ["very tall man"] * 4 + ["tall man"] * 3 + ["small man"] * 2
    doc = DocLangXDocument(
        "<doclang>" + "".join(f"<text>{s}</text>" for s in names) + "</doclang>"
    )
    doc.set_instances(
        [
            dict(
                type="term",
                subtype="",
                xpath=f"/doclang[1]/text[{i}]",
                conf=1.0,
                ehash=doc.hash(name),
                ihash=i,
                char_i=0,
                char_j=len(name),
                name=name,
                original=name,
            )
            for i, name in enumerate(names, 1)
        ]
    )
    assert doc.read_bytes(doc.write_bytes())
    assert len(graph_edges(doc, "none")) < len(graph_edges(doc, "terms"))
    assert len(graph_edges(doc, "terms")) == len(graph_edges(doc, "all"))

    instances = doc.instances()
    entities = doc.entities()
    assert len(instances) == 9
    assert len(entities) == 4

    by_name = entities.set_index("name")
    assert by_name.loc["very tall man", "entity_kind"] == "exact"
    assert by_name.loc["very tall man", "count"] == 4
    assert by_name.loc["very tall man", "parent"] == "tall man"
    assert by_name.loc["tall man", "entity_kind"] == "exact"
    assert by_name.loc["tall man", "count"] == 7
    assert by_name.loc["tall man", "parent"] == "man"
    assert by_name.loc["small man", "entity_kind"] == "exact"
    assert by_name.loc["small man", "count"] == 2
    assert by_name.loc["small man", "parent"] == "man"
    assert by_name.loc["man", "entity_kind"] == "derived"
    assert by_name.loc["man", "count"] == 9
    assert by_name.loc["man", "parent"] == ""

    derived = doc.query_entities(entity_kind="derived", min_count=5)
    assert len(derived) == 1
    assert derived.loc[0, "name"] == "man"


def test_numval_round_trip_with_docling_core(tmp_path):
    from docling_core.types.doc import DocItemLabel, DoclingDocument

    source = tmp_path / "source.dclx"
    annotated = tmp_path / "annotated.dclx"
    original = DoclingDocument(name="numval")
    original.add_text(label=DocItemLabel.TEXT, text="µ 20")
    original.save_as_doclang_archive(source)

    doc = DocLangXDocument()
    assert doc.read(str(source))
    assert doc.apply_nlp("numval", progress_every=0)
    hits = doc.query_instances(type="numval", subj_path="/doclang[1]/text[1]")
    assert hits[["original", "char_i", "char_j"]].values.tolist() == [["20", 3, 5]]
    assert doc.write(str(annotated))
    restored = DoclingDocument.load_from_doclang_archive(annotated)
    assert restored.texts[0].text == "µ 20"


def test_numval_doclang_source_spans_and_occurrences(tmp_path):
    doc = DocLangXDocument()
    assert doc.read_xml(
        '<doclang version="0.7">'
        '<text>\n    <location value="3"/>\n    µ 20\n  </text>'
        "<text>µ 20</text>"
        "<text>A\u00a05\u201310</text>"
        "<text>J¨urgen 21</text>"
        "<text>x\\\n22</text>"
        "<table><fcel/>\n  5\n<fcel/><![CDATA[\t6 ]]></table>"
        "<picture><caption>\n  Fig. 3\n</caption></picture>"
        "<list><ldiv><marker>1.</marker></ldiv>7<ldiv/>8</list>"
        "<list><ldiv><marker>2.</marker>9</ldiv></list>"
        "</doclang>"
    )
    runner = DocLangXNlp("numval")
    assert runner.apply(doc, progress_every=0)
    expected = {
        "text[1]": "20",
        "text[2]": "20",
        "text[3]": "5\u201310",
        "text[4]": "21",
        "text[5]": "22",
        "table[1]/text()[1]": "5",
        "table[1]/text()[2]": "6",
        "picture[1]/caption[1]": "3",
        "list[1]/ldiv[1]": "7",
        "list[1]/ldiv[2]": "8",
        "list[2]/ldiv[1]": "9",
    }

    def check_spans(document):
        rows = document.query_instances(type="numval")
        assert len(rows) == len(expected)
        assert rows["ihash"].is_unique
        assert rows[rows["name"] == "20"]["hash"].nunique() == 1
        assert "5-10" in rows["name"].tolist()
        by_path = rows.set_index("subj_path", verify_integrity=True)
        for suffix, original in expected.items():
            path = f"/doclang[1]/{suffix}"
            row = by_path.loc[path]
            assert row["original"] == original
            source = document.at(xpath=path, mode="text").encode("utf-8")
            assert source[row.char_i : row.char_j] == original.encode("utf-8")
        return rows["ihash"].tolist()

    ids = check_spans(doc)
    assert runner.apply(doc, progress_every=0)
    assert check_spans(doc) == ids
    path = str(tmp_path / "numval.dclx")
    assert doc.write(path)
    restored = DocLangXDocument()
    assert restored.read(path)
    assert check_spans(restored) == ids


@pytest.mark.parametrize("models", ["link;numval", "numval;link"])
def test_numval_compound_preserves_other_model_instances(models):
    doc = DocLangXDocument()
    assert doc.read_xml(
        "<doclang><text>See https://example.org for 2 x 3 cm.</text></doclang>"
    )
    assert doc.apply_nlp(models, progress_every=0)
    assert doc.query_instances(type="link")["original"].tolist() == [
        "https://example.org"
    ]
    assert doc.query_instances(type="numval")["original"].tolist() == ["2 x 3"]


def test_numval_relations_resolve_within_repeated_paragraphs():
    doc = DocLangXDocument()
    assert doc.read_xml(
        "<doclang><text>5\u201310 cm</text><text>5\u201310 cm</text></doclang>"
    )
    assert doc.apply_nlp("numval;vau", progress_every=0)
    instances = doc.instances().set_index("ihash", verify_integrity=True)
    units = doc.query_relations(name="has-unit")
    assert len(units) == 2
    for relation in units.itertuples():
        value = instances.loc[relation.hash_i]
        unit = instances.loc[relation.hash_j]
        assert value.original == "5\u201310"
        assert unit.original == "cm"
        assert value.subj_path == unit.subj_path


def test_doclangx_document_apply_nlp_empty_model_expr(tmp_path):
    output_path = tmp_path / "empty-models.dclx"

    doc = DocLangXDocument()
    assert doc.read_xml('<doclang version="0.7"><text>Body text</text></doclang>')
    assert doc.apply_nlp("", progress_every=0)
    assert doc.overview()["instances"] == 0
    assert doc.write(str(output_path))

    restored = DocLangXDocument()
    assert restored.read(str(output_path))
    assert restored.valid()


def test_doclangx_document_document_level_annotations_round_trip(tmp_path):
    output_path = tmp_path / "annotations.dclx"

    doc = DocLangXDocument()
    assert doc.read_xml('<doclang version="0.7"><text>Body text</text></doclang>')
    sidecars = {
        Role.REFERENCES: "<text>Reference</text>",
        Role.SUMMARY: "<text>Summary</text>",
        Role.TABLE_OF_CONTENTS: '<heading><href uri="#%2Fdoclang%5B1%5D%2Ftext%5B1%5D"/>Body</heading>',
        Role.CONCEPTS: "<heading>FeSe</heading>",
    }
    for role, content in sidecars.items():
        assert doc.set(role, DoclangDocument(f"<doclang>{content}</doclang>"))
    assert doc.apply_nlp("numval")
    assert doc.write(str(output_path))
    restored = DoclangXDocument()
    assert restored.read(str(output_path))
    assert restored.get(Role.SUMMARY).at(xpath="/doclang[1]/text[1]") == "Summary"
    for role in sidecars:
        assert restored.get(role).valid()
        restored.clear(role)
        assert restored.get(role) is None


def test_doclangx_document_rejects_invalid_document_level_dclg():
    doc = DoclangXDocument("<doclang><text>Body</text></doclang>")
    assert not doc.set(
        Role.TABLE_OF_CONTENTS, DoclangDocument("<doclang><text>Bad</text></doclang>")
    )
    assert doc.last_error()


def test_doclang_document_iterates_dclg_elements():
    doc = DoclangDocument(
        '<doclang version="0.7"><heading>Title</heading><text>Body</text></doclang>'
    )

    assert doc.valid()
    assert doc.xml().startswith("<doclang")
    iterator = iter(doc)
    assert iter(iterator) is iterator
    assert next(iterator)["text"] == "Title"
    assert "<text>Body</text>" in next(iterator)["xml"]
    with pytest.raises(StopIteration):
        next(iterator)
    assert not hasattr(doc, "elements")

    invalid = DoclangDocument()
    assert not invalid.read_xml("<text>missing root</text>")
    assert "root <doclang>" in invalid.last_error()


@pytest.mark.parametrize("archive", [False, True])
def test_doclang_document_bounding_box_and_page_number(archive):
    doc = DoclangXDocument() if archive else DoclangDocument()
    assert doc.read_xml(
        '<doclang version="0.7">'
        '<text><location value="10"/><location value="20.5"/>'
        '<location value="30"/><location value="40"/>First</text>'
        "<page_break/>"
        '<table><cell><location value="0"/><location value="100"/>'
        '<location value="500"/><location value="1000"/>Second</cell></table>'
        "<text>Unlocated</text>"
        "</doclang>"
    )

    first = "/doclang[1]/text[1]"
    second = "/doclang[1]/table[1]/cell[1]"
    assert doc.bounding_box(first) == ((10.0, 20.5), (30.0, 40.0))
    assert doc.page_number(first) == 1
    assert doc.bounding_box(second) == ((0.0, 100.0), (500.0, 1000.0))
    assert doc.page_number(second) == 2
    assert doc.page_number("/doclang[1]/text[2]") == 2
    assert doc.bounding_box("/doclang[1]/text[2]") is None
    assert doc.bounding_box("/doclang[1]/missing[1]") is None
    assert "not found" in doc.last_error()
    assert doc.page_number("/doclang[1]/missing[1]") is None

    items = list(doc.iterate_items())
    assert [xpath for xpath, _, _, _ in items] == [
        "/doclang[1]/text[1]",
        "/doclang[1]/page_break[1]",
        "/doclang[1]/table[1]",
        "/doclang[1]/text[2]",
    ]
    assert items[0][2:] == (1, [10, 21, 30, 40])
    assert items[1][2:] == (None, None)
    assert items[2][2:] == (2, None)
    assert items[3][2:] == (2, None)

    children = list(doc.iterate_items(xpath="/doclang[1]/table[1]"))
    assert len(children) == 1
    assert children[0][0] == "/doclang[1]/table[1]/cell[1]"
    assert children[0][2:] == (2, [0, 100, 500, 1000])
    assert list(doc.iterate_items_on_page(1)) == items[:1]
    assert list(doc.iterate_items_on_page(2)) == items[2:]
    assert list(doc.iterate_items_on_page(3)) == []
    with pytest.raises(ValueError, match="not found"):
        doc.iterate_items(xpath="/doclang[1]/missing[1]")
    with pytest.raises(ValueError, match="at least 1"):
        doc.iterate_items_on_page(0)


def test_doclangx_document_is_a_doclang_document():
    doc = DocLangXDocument()
    assert isinstance(doc, DoclangDocument)

    assert doc.read_xml(
        '<doclang version="0.7"><heading>Title</heading><text>Body</text></doclang>'
    )
    assert doc.valid()
    assert doc.xml().startswith("<doclang")
    assert [element["name"] for element in doc] == ["heading", "text"]
    items = doc.iterate_items()
    assert iter(items) is items
    assert next(items)[0] == "/doclang[1]/heading[1]"
    xpath, item, page_no, bbox = next(items)
    assert xpath == "/doclang[1]/text[1]"
    assert item["text"] == "Body"
    assert page_no == 1
    assert bbox is None
    with pytest.raises(StopIteration):
        next(items)


def test_doclang_iterator_keeps_document_alive():
    doc = DoclangDocument("<doclang><text>One</text><text>Two</text></doclang>")
    items = doc.iterate_items()
    del doc

    assert [(xpath, item["text"]) for xpath, item, _, _ in items] == [
        ("/doclang[1]/text[1]", "One"),
        ("/doclang[1]/text[2]", "Two"),
    ]


@pytest.mark.parametrize("archive", [False, True])
def test_doclang_iterate_items_expands_flat_and_nested_lists(archive):
    doc = DoclangXDocument() if archive else DoclangDocument()
    assert doc.read_xml(
        '<doclang version="0.7">'
        "<list><ldiv><marker>•</marker></ldiv>"
        '<location value="10"/><location value="20"/>'
        '<location value="30"/><location value="40"/>First &amp; more'
        "<ldiv><marker>•</marker></ldiv>"
        '<location value="50"/><location value="60"/>'
        '<location value="70"/><location value="80"/>Second</list>'
        "<page_break/>"
        "<list><ldiv><marker>a.</marker>"
        '<location value="90"/><location value="100"/>'
        '<location value="110"/><location value="120"/>Nested one</ldiv>'
        "<ldiv><marker>b.</marker>Nested two</ldiv></list>"
        "</doclang>"
    )

    items = list(doc.iterate_items())
    assert [xpath for xpath, _, _, _ in items] == [
        "/doclang[1]/list[1]/ldiv[1]",
        "/doclang[1]/list[1]/ldiv[2]",
        "/doclang[1]/page_break[1]",
        "/doclang[1]/list[2]/ldiv[1]",
        "/doclang[1]/list[2]/ldiv[2]",
    ]
    assert [item["text"] for _, item, _, _ in items if item["name"] == "list_item"] == [
        "First & more",
        "Second",
        "Nested one",
        "Nested two",
    ]
    assert [entry[2:] for entry in items] == [
        (1, [10, 20, 30, 40]),
        (1, [50, 60, 70, 80]),
        (None, None),
        (2, [90, 100, 110, 120]),
        (2, None),
    ]
    for _, item, _, _ in items:
        if item["name"] == "list_item":
            assert ElementTree.fromstring(item["xml"]).tag == "list_item"

    assert list(doc.iterate_items(xpath="/doclang[1]/list[1]")) == items[:2]
    assert list(doc.iterate_items(xpath="/doclang[1]/list[2]")) == items[3:]
    assert list(doc.iterate_items_on_page(1)) == items[:2]
    assert list(doc.iterate_items_on_page(2)) == items[3:]
    assert [item["name"] for item in doc] == ["list", "page_break", "list"]


def test_doclangx_document_read_xml_drops_previous_dclx_state(tmp_path):
    input_path = tmp_path / "input.dclx"
    create_dclx(input_path)

    doc = DocLangXDocument()
    assert doc.read(str(input_path))
    assert doc.has_archive()
    assert doc.has_annotations()

    # a bare DCLG buffer has no archive and no annotations to carry over
    assert doc.read_xml('<doclang version="0.7"><text>Body</text></doclang>')
    assert doc.valid()
    assert not doc.has_archive()
    assert not doc.has_annotations()
    assert doc.overview()["properties"] == 0
    assert doc.overview()["instances"] == 0


def test_doclangx_document_at_resolves_doclang_paths():
    doc = DocLangXDocument()
    xml = (
        '<doclang version="0.7">'
        "<text>Body text</text>"
        "<table><fcel/>cell-a<lcel/><nl/><ched/>head</table>"
        "<picture>"
        "<caption>Figure caption</caption>"
        '<src uri="assets/image.png"/>'
        "<list><ldiv><marker>a.</marker></ldiv>List body</list>"
        "<text>Picture text</text>"
        "</picture>"
        "</doclang>"
    )

    assert doc.read_xml(xml)
    assert doc.at(xpath="/doclang[1]/text[1]") == "Body text"
    assert doc.at(xpath="/doclang[1]/text[1]", mode="text") == "Body text"
    assert "<text>Body text</text>" in doc.at(
        xpath="/doclang[1]/text[1]", mode="doclang"
    )
    assert doc.at(xpath="/doclang[1]/table[1]/text()[1]") == "cell-a"
    assert doc.at(xpath="/doclang[1]/table[1]", mode="text") == "cell-a\nhead"
    assert (
        doc.at(xpath="/doclang[1]/picture[1]", mode="text")
        == "Figure caption\nList body\nPicture text"
    )
    assert doc.at(xpath="/doclang[1]/missing[1]") == ""
    assert "not found" in doc.last_error()

    with pytest.raises(TypeError):
        doc.at("/doclang[1]/text[1]")


def test_doclangx_nlp_reuses_initialised_models_across_documents():
    nlp = DocLangXNlp("")
    assert nlp.initialised()
    assert nlp.model_expr() == ""
    assert nlp.models() == []

    first = DocLangXDocument()
    second = DocLangXDocument()
    assert first.read_xml('<doclang version="0.7"><text>First text</text></doclang>')
    assert second.read_xml('<doclang version="0.7"><text>Second text</text></doclang>')

    assert nlp.apply(first, progress_every=0)
    assert nlp.apply(second, progress_every=0)
    assert first.overview()["instances"] == 0
    assert second.overview()["instances"] == 0


def test_doclangx_nlp_reports_uninitialised_apply():
    nlp = DocLangXNlp()
    doc = DocLangXDocument()
    assert doc.read_xml('<doclang version="0.7"><text>Body text</text></doclang>')

    assert not nlp.apply(doc, progress_every=0)
    assert nlp.last_error() == "models have not been initialised"


def test_compact_rows_recover_tokens_after_round_trip():
    doc = DoclangXDocument(
        "<doclang><text>µ 20</text><text>A\u00a05\u201310</text>"
        "<text>J¨urgen 21</text><text>x\\\n22</text>"
        "<list><ldiv/>7<ldiv/>8</list><table><fcel/>9<fcel/>10</table>"
        "<picture><caption>Fig. 11</caption><list><ldiv/>12<ldiv/>13</list></picture>"
        "</doclang>"
    )
    nlp = DocLangXNlp("numval")
    assert nlp.apply(doc)
    rows = doc.instances()
    assert [r["original"] for r in rows] == [
        "20",
        "5\u201310",
        "21",
        "22",
        "7",
        "8",
        "9",
        "10",
        "11",
        "12",
        "13",
    ]
    spans = token_ranges(doc, rows)
    assert spans[0] == dict(
        ctok_i=2, ctok_j=4, wtok_i=1, wtok_j=2, **{"wtok-match": True}
    )
    assert spans[1] == dict(
        ctok_i=2, ctok_j=6, wtok_i=1, wtok_j=4, **{"wtok-match": True}
    )
    assert spans[2]["ctok_i"] == 7
    assert spans[3]["ctok_i"] == 1
    assert token_ranges(doc, [rows[4], rows[0], rows[4]]) == [
        spans[4],
        spans[0],
        spans[4],
    ]
    assert token_ranges(doc, []) == []
    assert all(not row.keys() & spans[0].keys() for row in rows)
    restored = DoclangXDocument()
    assert restored.read_bytes(doc.write_bytes())
    assert restored.instances() == rows
    assert token_ranges(restored, rows) == spans
    for row, span in zip(rows, spans, strict=True):
        assert token_ranges(restored, row) == span
        source = source_text(restored, row["xpath"]).encode()
        assert source[row["char_i"] : row["char_j"]] == row["original"].encode()
    assert DocLangXNlp("").apply(restored)
    assert not any(
        [
            restored.instances(),
            restored.relations(),
            restored.entities(),
            restored.properties(),
        ]
    )


def test_token_ranges_partial_and_invalid_source():
    doc = DoclangXDocument("<doclang><text>FeSe</text><text>20</text></doclang>")
    row = dict(xpath="/doclang[1]/text[1]", char_i=1, char_j=4, original="eSe")
    assert token_ranges(doc, row) == {
        "ctok_i": 1,
        "ctok_j": 4,
        "wtok_i": 0,
        "wtok_j": 1,
        "wtok-match": False,
    }
    for override in [
        {"char_i": 4},
        {"char_j": 99},
        {"original": "wrong"},
        {"xpath": "/doclang[1]/missing[1]"},
    ]:
        with pytest.raises(ValueError):
            token_ranges(doc, row | override)
    assert DocLangXNlp("numval").apply(doc)
    doc.delete("/doclang[1]/text[2]")
    with pytest.raises(ValueError, match="stale"):
        token_ranges(doc, row)


def test_doclang_native_cli_and_python_interoperate(tmp_path):
    executable = Path(__file__).resolve().parents[1] / "build/nlp-on-dclx.exe"
    if not executable.exists():
        pytest.skip("requires a local C++ CLI build")
    source = tmp_path / "source.dclx"
    target = tmp_path / "target.dclx"
    doc = DoclangXDocument(
        "<doclang><text>µ 20 cm</text><text>5\u201310 cm</text></doclang>"
    )
    doc.set_source(b"opaque source", "application/pdf")
    doc.set_part_bytes("assets/page.png", b"original", "image/png")
    assert doc.write(str(source))
    models = "numval;vau"
    subprocess.run(
        [
            str(executable),
            "--input",
            str(source),
            "--output",
            str(target),
            "--models",
            models,
        ],
        check=True,
    )
    assert doc.read(str(source))
    assert DocLangXNlp(models).apply(doc)
    cpp = DoclangXDocument()
    assert cpp.read(str(target)), cpp.last_error()
    assert cpp.get_source() == (b"opaque source", "application/pdf")
    assert cpp.get_part_bytes("assets/page.png") == b"original"
    assert cpp.validate_dclx()["ok"]
    assert cpp.instances() == doc.instances()
    assert cpp.entities() == doc.entities()
    assert cpp.properties() == doc.properties()
    assert cpp.relations() == doc.relations()
    assert cpp.relations()
    assert token_ranges(cpp, cpp.instances()) == token_ranges(doc, doc.instances())
    with zipfile.ZipFile(target) as archive:
        assert archive.read("annotations/instances.csv").splitlines()[0] == (
            b"type,subtype,xpath,conf,ehash,ihash,char_i,char_j,name,original"
        )
        assert "annotations/edges.csv" not in archive.namelist()
