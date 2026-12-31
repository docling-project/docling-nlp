from typing import Any

import pytest
from docling_nlp.andromeda_nlp import nlp_model
from docling_nlp.andromeda_structs import ds_text

UNSET_POS = {"", "?", "__undef__", "null", None}


def _init_model(model_expr: str) -> Any:
    model = nlp_model(loglevel="warning")
    config = model.get_apply_configs()[0]
    config["models"] = model_expr
    config["subject-filters"] = []
    assert model.initialise(config)
    return model


def _apply_on_text(model: Any, body: str) -> dict[str, Any]:
    text = ds_text()
    text.set_text(body)
    assert model.apply_on_text(text)
    result: dict[str, Any] = text.to_json({"word_tokens", "instances", "properties"})
    return result


@pytest.mark.parametrize("reps", [99, 100, 110])
def test_lapos_tags_long_sentences(reps: int) -> None:
    model = _init_model("lapos")
    body = "The quick brown fox jumps over the lazy dog and " * reps + "end."

    result = _apply_on_text(model, body)
    wt = result["word_tokens"]
    headers = wt["headers"]
    pos_idx = headers.index("pos")
    word_idx = headers.index("word")
    rows = wt["data"]

    assert len(rows) > 990
    if reps >= 100:
        assert len(rows) > 1000

    untagged = [
        (row[word_idx], row[pos_idx]) for row in rows if row[pos_idx] in UNSET_POS
    ]
    assert not untagged, (
        f"Expected all {len(rows)} tokens to be tagged, got {len(untagged)} unset (sample: {untagged[:5]})"
    )
    assert rows[0][word_idx] == "The"
    assert rows[0][pos_idx] == "DT"


def test_reference_tags_long_bibliography_over_1000_tokens() -> None:
    model = _init_model("reference")
    body = "[1] J. Smith, A. Doe, Journal of Testing 12, 345 (2024). " * 90

    result = _apply_on_text(model, body)
    wt = result["word_tokens"]
    headers = wt["headers"]
    tag_idx = headers.index("tag")
    rows = wt["data"]

    assert len(rows) > 1000
    assert len(result["instances"]["data"]) > 0
    untagged = [
        i
        for i, row in enumerate(rows)
        if not str(row[tag_idx]).startswith("__REFERENCE__")
    ]
    assert not untagged, (
        f"Expected all {len(rows)} tokens to have __REFERENCE__ tags, got {len(untagged)} unset"
    )


def test_lapos_handles_empty_text_cleanly() -> None:
    model = _init_model("lapos")
    result = _apply_on_text(model, "")
    assert result["word_tokens"]["data"] == []
