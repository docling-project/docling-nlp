# Rebase docling-nlp on DocLang PR #189

Use `DoclangXDocument` as the only document owner in C++ and Python.
Keep model execution, tokenization and graph derivation in docling-nlp.

This is a dependency migration across two repositories. Start from docling-nlp
`52b9992` and test against [DocLang PR #189](https://github.com/doclang-project/doclang/pull/189)
at [`dacb9bf`](https://github.com/doclang-project/doclang/commit/dacb9bf6ae74545dc8718894d783e046dd68eb82).
The PR is open at the time of review. Use its public [C++ SDK](https://github.com/doclang-project/doclang/blob/dacb9bf6ae74545dc8718894d783e046dd68eb82/include/doclang.hpp#L1241-L1313)
and [Python API](https://github.com/doclang-project/doclang/blob/dacb9bf6ae74545dc8718894d783e046dd68eb82/doclang/_native.pyi#L238-L315).
Keep the two Git histories independent.

**Implementation status.** The refactor now uses the public SDK and
the PR's Python class through nanobind. Both entry points call the same
C++ runner. The [document guide](../docs/doclang-document-model.md)
describes the API and build instructions. The remaining release work is
to test wheels on other platforms and remove the private binding once
docling-core permits a compatible DocLang release.

| Responsibility | Target owner |
| --- | --- |
| XML, traversal, XPath, page and box lookup | `doclang::DoclangDocument` and its Python binding |
| DCLX files and bytes, source, assets, roles, CSV tables, queries and validation | `doclang::DoclangXDocument` and `doclang.DoclangXDocument` |
| Selecting model inputs, normalization, inference, occurrence IDs and record conversion | One C++ runner in docling-nlp, with short-lived `subject<TEXT>` objects |
| Entity hierarchy, graph edges and optional DataFrames | Derived views in docling-nlp, built from upstream records on demand |

The previous nine document headers and two document binding headers totaled
3,793 lines at the baseline revision. They have been removed. Legacy JSON,
GLM, training and plain-text workflows keep their existing model interfaces.

## 1. SDK and Python dependencies

- [x] Pin PR #189 in [CMake](../cmake/doclang.cmake). Build with C++20 and
  LibXml2. Only the CLI, native regression test and DocLang runner link
  `Doclang::sdk`. Support an installed SDK via `ANDROMEDA_BUNDLE_DOCLANG=OFF`.
- [x] Upgrade from docling-core 2.96.1 to 2.110.0. Its dependency range
  `doclang>=0.11.0,<0.12` excludes the PR's 0.12.0 wheel. Build the unmodified
  binding privately and prefer the public wheel when present. No resolver
  overrides or dependencies on the local checkout are required.
- [ ] After a compatible core and DocLang release, depend on the published
  wheel directly, remove the private binding build and keep an SDK build for C++.
  Match the experimental runtime ABI and binding versions.

## 2. Capture current behavior and agree on text boundaries

The observations below describe the pre-fix docling-nlp extension. The local
runner now uses lookup text, projects normalized matches back to source bytes
and incorporates the XPath in occurrence identity. Rerunning NLP will change
occurrence IDs. Keep existing archived IDs and linked endpoints together.

| Input | Observation | Proposed contract |
| --- | --- | --- |
| Two identical paragraphs containing `µ 20` | The two occurrences share an `ihash`. The span for `20` is `[3, 5)`. | Preserve the entity hash. Distinguish occurrences by path and span. Use zero-based, half-open UTF-8 byte ranges. |
| The same text indented around a `location` element | The model reports `[13, 15)` while lookup returns `µ 20`. | Tokenize the same text that consumers retrieve. Map any normalization back to source bytes. |
| `<list><ldiv/>7<ldiv/>8</list>` | The old runner emitted `78`. Item iteration yields `7` and `8`. | Process two logical items. For flat delimiters use the iterator's text keyed by `/ldiv[n]`. A lookup of the empty delimiter alone can return empty text. |
| Table fragments and picture captions | The runner emits separate `/text()[n]` and descendant paths. Parent items aggregate text. | Keep one subject per nonblank table fragment or picture text descendant. Never also process the flattened parent. |
| DocLang's `tests/conformance/annotations.dclx` | The old reader rejected the properties header. | Treat the old and new schemas as distinct input formats. |

On the local, untracked `2203.01017v2.dclx`, `numval` yielded 723 instances and
243 entities. After stripping the leading `#`, none of the 723 byte slices of
`at(xpath=..., mode="text")` matched `original`. Also, 43 occurrence hashes
referred to multiple distinct spans. After the fix, the C++ CLI and Python
produced identical records. All 723 spans matched, all occurrence IDs were
unique and the archive retained all 31 asset and page files.
Use the small cases above in CI and the paper for local regression measurements.

The new runner and the pre-migration runner with the span fixes agreed on
all 723 compact instance rows and all five derived token fields. On the same
paper using `language;term;numval;vau`, all 4,586 occurrences retained their
four token indices. Three partial-word matches changed from true to false.
The native records preserved more precision for 208 name confidences previously
rounded to two decimals. Both endpoints resolved for all 63 relations. Models can
classify the same mention multiple ways. In this example, 195 occurrence IDs
were shared by multiple labels on the same source span, none across spans.

- [x] Use `iterate_items()` for root and picture scopes, including logical
  list items. Fetch indexed table text with `at()`. Preserve embedded newlines.
- [x] Use `token_ranges(doc, row)` or the batch overload. Resolve the source
  text, map UTF-8 offsets to normalized byte offsets, and query the existing
  token ranges. Verify both word boundaries. Batch by path and preserve input
  order. Reject stale annotations and mismatched source substrings.
- [ ] Consider an upstream fragment cursor if profiling shows repeated indexed
  table lookups dominate on large tables.

## 3. C++ runner and CLI

- [x] Replace the XML-specific model branches with
  [one model loop](../src/andromeda/nlp/doclang.h). Gather records before
  changing the document, then replace the four tables, even for empty runs.
- [x] Use DocLang's reader, writer, overview and validation in the CLI.
  Keep progress reporting, the default output path and stage exit codes.

| SDK record | Mapping from docling-nlp |
| --- | --- |
| `PropertyRecord` | Model key, absolute `xpath`, label and `confidence`. Use the input path for a bare `#`. |
| `InstanceRecord` | Type, subtype, `xpath`, `conf`, `ehash`, `ihash`, `char_i`, `char_j`, name and original. Keep token ranges and subject metadata internal. |
| `EntityRecord` | Type, subtype, name, `ehash` and count. Project the existing suffix aggregation into these fields. |
| `RelationRecord` | Name, `conf`, `hash_i` and `hash_j`. Preserve the endpoint convention of the producer. Andromeda normally links occurrences. |

- [x] Use absolute paths for new instances. Include the XPath in subject
  identity before constructing occurrences and relations. Keep entity hashes
  stable and retain unsigned 64-bit identifiers.
- [x] Compute suffix counts for immediate queries and on reruns. The SDK's
  automatic derivation runs only when an entity table is absent.
- [ ] Replace local suffix counting if the public SDK adds an explicit
  recompute method. Request an atomic setter if supported upstream. For now
  reload on setter failure and never write a partially updated archive.

## 4. Accept upstream Python documents in DocLangXNlp

The public workflow keeps one document and reuses loaded models.

```python
from docling_nlp.andromeda_doclang import DoclangXDocument, DocLangXNlp, token_ranges

nlp = DocLangXNlp("numval")
doc = DoclangXDocument()
if not doc.read("paper.dclx"):
    raise ValueError(doc.last_error())
if not nlp.apply(doc):
    raise RuntimeError(nlp.last_error())
hits = doc.query_instances(type="numval")
spans = token_ranges(doc, hits)
if not doc.write("paper.nlp.dclx"):
    raise OSError(doc.last_error())
```

- [x] Switch the document runner alone to nanobind 3.1.0. Borrow the registered
  upstream document by reference. The other modules remain on pybind11.
- [x] Expose upstream records via `DoclangXDocument`. Keep a thin DataFrame
  compatibility view under the previous `DocLangXDocument` import.

## 5. Migrate older archives and graph consumers

### Example of the schema change

The previous `properties.csv` stored a subject hash, type and path.

```csv
type,subj_hash,subj_name,subj_path,label,confidence
language,123,text,/doclang[1]/text[1],en,0.99
```

The [PR schema](https://github.com/doclang-project/doclang/blob/dacb9bf6ae74545dc8718894d783e046dd68eb82/spec.md#L3757-L3816)
uses the XPath to locate the subject.

```csv
type,xpath,label,confidence
language,/doclang[1]/text[1],en,0.99
```

| Table | Old columns | PR #189 columns | What moves out of the file |
| --- | ---: | ---: | --- |
| Properties | 6 | 4 | Subject hash and type |
| Instances | 19 | 10 | Subject hash and type, cell coordinates, character and word token ranges, token match flag |
| Entities | 8 | 5 | Exact or derived classification and parent links |
| Relations | 7 | 4 | Flavor code and endpoint names |

The new tables still preserve the source span, original text and IDs needed
to follow a relation. The five token fields are computed from the source.
Matching historical tokenization requires the same tokenizer and resources.

### Conversion and consumers

- [x] Provide [a one-way converter](../docling_nlp/andromeda_doclang/migrate.py)
  for known headers. Keep existing IDs and leave the source untouched.
  Validate span recovery and relation endpoints before writing a new file.
- [x] Use DocLang roles for companions. Convert old ToC entries. Preserve
  legacy BibTeX and explicit edges as separate attachments. Invalid companions
  or unresolvable source spans require correction or new annotations.
- [x] Derive parent links, classification, occurrence links and graph edges
  on demand. Migrate the network, tree, semantic and reference scripts.

## 6. Verification and cleanup

- [x] Test Python and C++ reads and writes, source and asset preservation,
  model reuse, byte ranges, graph views, sidecars, empty reruns and migration.
- [x] Remove duplicate C++ document types, ZIP, CSV, XML and graph storage,
  their bindings and the project's direct pugixml and miniz dependencies.
- [x] Test a clean macOS arm64 wheel and the standalone DocLang PR wheel.
- [ ] Verify Linux and Windows wheels in CI, including LibXml2 packaging.
