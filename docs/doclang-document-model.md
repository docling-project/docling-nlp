# NLP on DocLang archives

The C++ CLI and Python runner annotate the same native
[DocLang document](https://github.com/doclang-project/doclang/pull/189).
DocLang owns XML, paths, archive parts, annotation records, queries, validation
and serialization. Andromeda supplies model execution, source span mapping and
derived views. Running NLP replaces the four annotation tables, including empty
tables. Save to a new path to keep the original results.

## Annotate and query in Python

```python
from docling_nlp.andromeda_doclang import (
    DoclangXDocument, DocLangXNlp, source_text, token_ranges,
)

doc = DoclangXDocument("<doclang><text>µ 20</text></doclang>")
runner = DocLangXNlp("numval")
if not runner.apply(doc, progress_every=0):
    raise RuntimeError(runner.last_error())

[row] = doc.query_instances(type="numval")
text = source_text(doc, row["xpath"])
assert text.encode()[row["char_i"]:row["char_j"]].decode() == "20"
assert token_ranges(doc, row) == {
    "ctok_i": 2, "ctok_j": 4, "wtok_i": 1, "wtok_j": 2, "wtok-match": True
}

restored = DoclangXDocument()
if not restored.read_bytes(doc.write_bytes()):
    raise ValueError(restored.last_error())
rows = restored.instances()
assert token_ranges(restored, rows) == [token_ranges(doc, row)]
```

For files, use `doc.read(str(path))` and `doc.write(str(output))`. Both
return a boolean. Inspect `doc.last_error()` for I/O failures and
`runner.last_error()` for model failures. The runner gathers the complete
result before calling the SDK setters. Those calls are independent. If a
setter fails, reload the document before retrying or saving it.

### What a span means

Offsets are zero-based, half-open UTF-8 **byte** ranges in the source text of
the subject at `xpath`. In `µ 20` the number starts at byte 3, character token 2
and word token 1. Python string indexes count code points. Slice encoded bytes.

- Ordinary subjects use the text returned by `at(xpath=..., mode="text")`.
- A table fragment uses `/table[n]/text()[m]`. Use `table_coordinates(xpath)`
  for its cell. A newline inside the fragment belongs to that subject.
- For a list item `/list[n]/ldiv[m]`, `source_text` uses the logical item
  iterator. An empty delimiter can be followed by its text as a sibling.
- Picture captions and other text descendants have individual paths.
  The aggregate parent is skipped to avoid duplicate mentions.

`token_ranges(doc, row)` uses the same normalization and tokenizer as inference.
The batch overload accepts a sequence of rows, groups them by XPath and
returns results in input order. Each selected subject is tokenized once per
call, even if the sequence contains duplicate rows. There is no persistent
token cache. The token indices address normalized character and word tokens.
`wtok-match` requires both ends to coincide with word boundaries.
For a partial match, the range follows Andromeda's word token range convention.

The helper checks the source substring against `original` and rejects stale
annotations, missing paths and unaligned ranges. Re-run inference after
editing the source. Token indices depend on the installed tokenizer and its
normalization resources. Reproduce historical results with matching resources.

### Records and views

The [four CSV layouts](https://github.com/doclang-project/doclang/blob/dacb9bf6ae74545dc8718894d783e046dd68eb82/spec.md#L3757-L3816)
are also the keys of the dictionaries returned by Python.

| Table | Stored fields |
| --- | --- |
| Properties | `type, xpath, label, confidence` |
| Instances | `type, subtype, xpath, conf, ehash, ihash, char_i, char_j, name, original` |
| Entities | `type, subtype, name, ehash, count` |
| Relations | `name, conf, hash_i, hash_j` |

`ehash` identifies a normalized entity. `ihash` identifies an occurrence.
Andromeda includes document identity and XPath in new occurrence IDs.
Identical text at two paths can share an entity and still have independent
relations. Multiple models labeling the same entity at the same location
can share an occurrence ID. Include the model type and subtype when selecting
one label. Preserve IDs when copying rows. A fresh run after moving or editing
a document may assign different IDs. Andromeda relations link occurrences.
Other producers can also use entity IDs.

Use `hierarchy(doc)` for exact and derived suffixes and parent IDs.
`graph_edges(doc, mode="terms")` derives taxonomy edges, entity-to-instance
links and semantic relations. Modes `all` and `none` include all derived
suffixes or only exact entities, respectively. Graph views are computed on
demand. No `edges.csv` is written.

| Earlier API | Native API |
| --- | --- |
| `DocLangXDocument` with DataFrames | `DoclangXDocument` with lists of dictionaries |
| `doc.apply_nlp(models)` | `DocLangXNlp(models).apply(doc)` |
| `query_instances(subj_path=...)` | `query_instances(xpath=...)` |
| `row["hash"]` for an entity | `row["ehash"]` |
| Token fields in the CSV | `token_ranges(doc, row)` |
| `doc.materialize_edges()` | `graph_edges(doc)` |
| Individual sidecar setters | `doc.set(role, DoclangDocument(xml))`, `doc.get(role)` and `doc.clear(role)` |

The old capitalized `DocLangXDocument` import remains a DataFrame view over
the upstream class. Its instance queries compute token columns when building
the frame. Native queries avoid this work. Subject hashes, subject types and
numeric flavor codes are absent from the compact records and frames. Use
`DocLangXDocumentRole` for summary, contents, concepts and references.

## Convert an older archive

```python
from pathlib import Path
from docling_nlp.andromeda_doclang.migrate import convert_legacy

convert_legacy(Path("old.dclx"), Path("converted.dclx"))
```

Conversion accepts the previous CSV headers, including both relation layouts.
It retains entity and occurrence IDs, removes a leading `#` from paths, and
translates ToC entries to headings with encoded XPath links. Legacy BibTeX
files and explicit edges are copied under `context/legacy/` as opaque
attachments. These are distinct from the new references role and graph views.

The converter checks source spans, endpoints and the resulting DCLX archive
before creating the destination. It refuses to overwrite a file or guess the
location of a broken annotation. Some older files used offsets in indented or
normalized text. Rerun NLP from the original document for these inputs.
Invalid companion documents need to be corrected to match DocLang's schema.

## C++ integration

Include `andromeda/nlp/doclang.h` after the normal Andromeda headers.
Link the document consumer against `Doclang::sdk`. The CLI and Python
extension use these same functions.

```cpp
::doclang::DoclangXDocument doc;
doc.read("paper.dclx");
andromeda::doclang::model_list models;
if (!andromeda::to_models(std::string("numval"), models, true))
    throw std::runtime_error("Cannot initialize numval");
andromeda::doclang::apply_models(doc, models);
auto spans = andromeda::doclang::token_ranges(doc, doc.instances());
doc.write("paper.nlp.dclx");
```

The default build pins DocLang `dacb9bf`. It installs the upstream binding
and runtime privately because `docling-core 2.110.0` requires
`doclang>=0.11.0,<0.12`. The public upstream Python types take precedence
when available. Only the runner uses nanobind 3.1.0 to share the registered
document type with the PR. All other extensions keep pybind11.

For an existing matching SDK and Python wheel, configure a clean build with
`-DANDROMEDA_BUNDLE_DOCLANG=OFF -DCMAKE_PREFIX_PATH=/path/to/sdk`.
Use matching headers, runtime and binding revisions. Run `ctest --test-dir build`
and `python -m pytest tests/test_doclang.py` after building. The CLI test
requires the local `build/nlp-on-dclx.exe` executable.
