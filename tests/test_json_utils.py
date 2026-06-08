from llm.json_utils import parse_json_fallback


def test_parse_direct_json():
    assert parse_json_fallback('{"a": 1}', {}) == {"a": 1}


def test_parse_json_from_markdown_code_block():
    text = 'Here is data:\n```json\n{"score": 90, "ok": true}\n```'
    assert parse_json_fallback(text, {}) == {"score": 90, "ok": True}


def test_parse_json_from_noisy_text():
    text = 'prefix text [{"id": "task_1", "depends_on": []}] trailing text'
    assert parse_json_fallback(text, []) == [{"id": "task_1", "depends_on": []}]

