from types import SimpleNamespace

from catalog_lens.llm.extract import Cache, Extractor, build_schema, validate

LABELS = {"usage": ["Casual", "Formal"], "articleType": ["Shirts"], "baseColour": ["Blue", "Red"]}
CFG = {"llm": {"model": "test-model", "effort": "low", "max_tokens": 64}}


def test_schema_has_enums():
    s = build_schema(LABELS)
    assert s["properties"]["usage"]["enum"] == ["Casual", "Formal"]
    assert s["additionalProperties"] is False


def test_validate_rejects_out_of_set_label():
    ok, _ = validate({"usage": "Casual", "articleType": "Shirts", "baseColour": "Red"}, LABELS)
    bad, problems = validate({"usage": "Party", "articleType": "Shirts", "baseColour": "Red"}, LABELS)
    assert ok and not bad and "not in label set" in problems[0]
    assert not validate(None, LABELS)[0]
    assert not validate({"usage": "Casual"}, LABELS)[0]


class FakeClient:
    def __init__(self):
        self.calls = 0
        self.messages = self

    def create(self, **kw):
        self.calls += 1
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text='{"usage":"Formal","articleType":"Shirts","baseColour":"Blue"}')],
            stop_reason="end_turn", usage=SimpleNamespace(input_tokens=100, output_tokens=20))


def test_cache_prevents_second_call(tmp_path):
    client = FakeClient()
    ext = Extractor(client, CFG, LABELS, Cache(tmp_path / "c.jsonl"), None, "zero_shot")
    a = ext.extract(1, "Arrow Men Blue Formal Shirt")
    b = ext.extract(1, "Arrow Men Blue Formal Shirt")
    assert client.calls == 1 and a["parsed"] == b["parsed"]
    # a fresh Extractor reading the same cache file also does not call the API
    ext2 = Extractor(client, CFG, LABELS, Cache(tmp_path / "c.jsonl"), None, "zero_shot")
    ext2.extract(1, "Arrow Men Blue Formal Shirt")
    assert client.calls == 1


def test_transient_errors_not_cached(tmp_path):
    class RateLimited(FakeClient):
        def create(self, **kw):
            self.calls += 1
            raise type("RateLimitError", (Exception,), {})("429")
    c = RateLimited()
    ext = Extractor(c, CFG, LABELS, Cache(tmp_path / "c.jsonl"), None, "zero_shot")
    ext.extract(1, "x")
    ext.extract(1, "x")
    assert c.calls == 2  # retried, not served from cache
