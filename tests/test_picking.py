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


class FakeResponses:
    def __init__(self, replies, status="completed"):
        self.replies = iter(replies)
        self.calls = []
        self.status = status

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            status=self.status, output_text=next(self.replies),
            usage=SimpleNamespace(
                input_tokens=100, output_tokens=200,
                input_tokens_details=SimpleNamespace(cached_tokens=40, cache_write_tokens=20)),
        )


def test_corrective_retry_and_cost_record(tmp_path):
    responses = FakeResponses(['{"clips": []}', json.dumps(FAKE_VALID_REPLY)])
    result = pick(SENTENCES, "a" * 40, tmp_path, client=SimpleNamespace(responses=responses))
    assert len(result["clips"]) == 3
    assert len(responses.calls) == 2
    assert responses.calls[0]["text"]["format"]["type"] == "json_schema"
    assert "untrusted" in responses.calls[0]["instructions"].lower()
    run = read_json(next((tmp_path / "runs").glob("*.json")))
    assert run["input_tokens"] == 200
    assert run["output_tokens"] == 400
    assert run["cost_usd"] == pytest.approx(0.0002138)


def test_two_bad_replies_leave_no_picks(tmp_path):
    responses = FakeResponses(['{"clips": []}', 'not JSON'])
    with pytest.raises(ValueError, match="two replies"):
        pick(SENTENCES, "b" * 40, tmp_path, client=SimpleNamespace(responses=responses))
    assert not list((tmp_path / "picks").glob("*.json"))
    assert read_json(next((tmp_path / "runs").glob("*.json")))["status"] == "failed"


def test_budget_and_unknown_price_refuse_before_generation(tmp_path):
    responses = FakeResponses([])
    with pytest.raises(ValueError, match="cap"):
        pick(SENTENCES, "c" * 40, tmp_path, cap=0.00001,
             client=SimpleNamespace(responses=responses))
    with pytest.raises(ValueError, match="price"):
        pick(SENTENCES, "c" * 40, tmp_path, model="unknown",
             client=SimpleNamespace(responses=responses))
    assert responses.calls == []


def test_long_prompt_is_refused_before_generation(tmp_path):
    responses = FakeResponses([])
    long = [*SENTENCES[:-1], Sentence(15, 14, 14, 140.0, 150.0, "a" * 272_000)]
    with pytest.raises(ValueError, match="272,000"):
        pick(long, "d" * 40, tmp_path, client=SimpleNamespace(responses=responses))
    assert responses.calls == []


@pytest.mark.parametrize(("text", "status", "message"), [
    ("", "completed", "refused"), (json.dumps(FAKE_VALID_REPLY), "incomplete", "incomplete"),
])
def test_refused_or_incomplete_reply_writes_no_picks(tmp_path, text, status, message):
    with pytest.raises(ValueError, match=message):
        pick(SENTENCES, "f" * 40, tmp_path,
             client=SimpleNamespace(responses=FakeResponses([text, text], status)))
    assert not (tmp_path / "picks").exists()


def test_saved_picks_cannot_be_reinterpreted_using_another_transcript(tmp_path):
    from dataclasses import replace

    result = pick(SENTENCES, "a" * 40, tmp_path,
                  client=SimpleNamespace(responses=FakeResponses([json.dumps(FAKE_VALID_REPLY)])))
    assert len(validate_saved_picks(result, SENTENCES, "a" * 40)) == 3
    changed = [replace(SENTENCES[0], text="A different fake test transcript."), *SENTENCES[1:]]
    with pytest.raises(ValueError, match="transcript"):
        validate_saved_picks(result, changed, "a" * 40)


def test_real_sdk_serializes_schema_against_fake_http_replies(tmp_path):
    import httpx2
    from openai import DefaultHttpxClient, OpenAI

    requests = []

    def fake_http_reply(request):
        requests.append((request.url.path, json.loads(request.content)))
        return httpx2.Response(200, json={
            "id": "fake-test-response", "object": "response", "created_at": 0,
            "model": "gpt-6-luna", "status": "completed", "parallel_tool_calls": True,
            "tool_choice": "auto", "tools": [],
            "output": [{"id": "fake", "type": "message", "role": "assistant",
                        "status": "completed", "content": [
                            {"type": "output_text", "text": json.dumps(FAKE_VALID_REPLY),
                             "annotations": []}]}],
            "usage": {"input_tokens": 100, "output_tokens": 200, "total_tokens": 300,
                      "input_tokens_details": {"cached_tokens": 0},
                      "output_tokens_details": {"reasoning_tokens": 0}},
        })

    with OpenAI(api_key="fake-test-key", max_retries=0, http_client=DefaultHttpxClient(
            transport=httpx2.MockTransport(fake_http_reply))) as client:
        result = pick(SENTENCES, "e" * 40, tmp_path, client=client)
    assert len(result["clips"]) == 3
    assert [path for path, _ in requests] == ["/v1/responses"]
    assert requests[0][1]["text"]["format"]["strict"] is True
    assert requests[0][1]["max_output_tokens"] == 8192
