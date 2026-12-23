import json
from types import SimpleNamespace

import pytest

from clip_finder.picking import pick, validate_picks, validate_saved_picks
from clip_finder.sources import read_json
from clip_finder.transcript import Sentence

SENTENCES = [Sentence(i + 1, i, i, i * 10.0, (i + 1) * 10.0, f"Sentence {i + 1}.")
             for i in range(15)]
FAKE_VALID_REPLY = {"clips": [
    {"start_sentence": n, "end_sentence": n + 2, "title": "Fake test title",
     "reason": "Fake test reason"} for n in (1, 5, 9)
]}


def test_map_numbers_to_times():
    clips = validate_picks(FAKE_VALID_REPLY, SENTENCES)
    assert [(c.start, c.end) for c in clips] == [(0, 30), (40, 70), (80, 110)]


@pytest.mark.parametrize("mutation", [
    {"start_sentence": 0}, {"end_sentence": 99}, {"start_sentence": True},
    {"end_sentence": 1}, {"end_sentence": 9}, {"title": ""}, {"start": 0},
])
def test_reject_invalid_fake_reply(mutation):
    reply = json.loads(json.dumps(FAKE_VALID_REPLY))
    reply["clips"][0].update(mutation)
    with pytest.raises(ValueError):
        validate_picks(reply, SENTENCES)


def test_reject_overlap_and_wrong_count():
    reply = json.loads(json.dumps(FAKE_VALID_REPLY))
    reply["clips"][1].update(start_sentence=2, end_sentence=4)
    with pytest.raises(ValueError, match="overlap"):
        validate_picks(reply, SENTENCES)
    with pytest.raises(ValueError, match="3-5"):
        validate_picks({"clips": []}, SENTENCES)


class FakeMessages:
    def __init__(self, replies, tokens=100):
        self.replies = iter(replies)
        self.calls = []
        self.tokens = tokens

    def count_tokens(self, **kwargs):
        return SimpleNamespace(input_tokens=self.tokens)

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            stop_reason="end_turn", content=[SimpleNamespace(type="text", text=next(self.replies))],
            usage=SimpleNamespace(input_tokens=self.tokens, output_tokens=200,
                                  cache_creation_input_tokens=0, cache_read_input_tokens=0),
        )


def test_corrective_retry_and_cost_record(tmp_path):
    messages = FakeMessages(['{"clips": []}', json.dumps(FAKE_VALID_REPLY)])
    result = pick(SENTENCES, "a" * 40, tmp_path, client=SimpleNamespace(messages=messages))
    assert len(result["clips"]) == 3
    assert len(messages.calls) == 2
    assert messages.calls[0]["output_config"]["format"]["type"] == "json_schema"
    assert "untrusted" in messages.calls[0]["system"].lower()
    run = read_json(next((tmp_path / "runs").glob("*.json")))
    assert run["input_tokens"] == 200
    assert run["output_tokens"] == 400
    assert run["cost_usd"] == pytest.approx(0.00022)


def test_two_bad_replies_leave_no_picks(tmp_path):
    messages = FakeMessages(['{"clips": []}', 'not JSON'])
    with pytest.raises(ValueError, match="two replies"):
        pick(SENTENCES, "b" * 40, tmp_path, client=SimpleNamespace(messages=messages))
    assert not list((tmp_path / "picks").glob("*.json"))
    assert read_json(next((tmp_path / "runs").glob("*.json")))["status"] == "failed"


def test_budget_and_unknown_price_refuse_before_generation(tmp_path):
    messages = FakeMessages([])
    with pytest.raises(ValueError, match="cap"):
        pick(SENTENCES, "c" * 40, tmp_path, cap=0.00001,
             client=SimpleNamespace(messages=messages))
    with pytest.raises(ValueError, match="price"):
        pick(SENTENCES, "c" * 40, tmp_path, model="unknown",
             client=SimpleNamespace(messages=messages))
    assert messages.calls == []


def test_long_context_price_not_silently_underestimated(tmp_path):
    with pytest.raises(ValueError, match="100,000"):
        pick(SENTENCES, "d" * 40, tmp_path,
             client=SimpleNamespace(messages=FakeMessages([], tokens=100001)))


def test_saved_picks_cannot_be_reinterpreted_using_another_transcript(tmp_path):
    from dataclasses import replace

    result = pick(SENTENCES, "a" * 40, tmp_path,
                  client=SimpleNamespace(messages=FakeMessages([json.dumps(FAKE_VALID_REPLY)])))
    assert len(validate_saved_picks(result, SENTENCES, "a" * 40)) == 3
    changed = [replace(SENTENCES[0], text="A different fake test transcript."), *SENTENCES[1:]]
    with pytest.raises(ValueError, match="transcript"):
        validate_saved_picks(result, changed, "a" * 40)


def test_real_sdk_serializes_schema_against_fake_http_replies(tmp_path):
    import httpx2
    from anthropic import Anthropic, DefaultHttpxClient

    requests = []

    def fake_http_reply(request):
        body = json.loads(request.content)
        requests.append((request.url.path, body))
        if request.url.path.endswith("count_tokens"):
            return httpx2.Response(200, json={"input_tokens": 100})
        return httpx2.Response(200, json={
            "id": "fake-test-message", "type": "message", "role": "assistant",
            "model": "claude-haiku-5-5", "stop_reason": "end_turn", "stop_sequence": None,
            "content": [{"type": "text", "text": json.dumps(FAKE_VALID_REPLY)}],
            "usage": {"input_tokens": 100, "output_tokens": 200},
        })

    with Anthropic(api_key="fake-test-key", base_url="https://api.anthropic.com",
                   max_retries=0, http_client=DefaultHttpxClient(
                       transport=httpx2.MockTransport(fake_http_reply))) as client:
        result = pick(SENTENCES, "e" * 40, tmp_path, client=client)
    assert len(result["clips"]) == 3
    assert [path for path, _ in requests] == ["/v1/messages/count_tokens", "/v1/messages"]
    assert requests[1][1]["output_config"]["format"]["type"] == "json_schema"
    assert requests[1][1]["max_tokens"] == 2048
