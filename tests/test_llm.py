import json

import httpx2
import openai
import pytest

from ask_pavle.llm import EMBED_BATCH, GatewayLLM, Usage


def test_embeddings_go_through_the_gateway_in_batches_and_keep_their_order() -> None:
    requests: list[httpx2.Request] = []

    def gateway(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        texts = json.loads(request.content)["input"]
        data = [{"object": "embedding", "index": i, "embedding": [float(t)]} for i, t in enumerate(texts)]
        # The API numbers its results, so their order in the response must not matter.
        return httpx2.Response(
            200,
            json={
                "object": "list",
                "model": "m",
                "data": data[::-1],
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            },
        )

    llm = GatewayLLM(
        "key",
        chat_model="chat",
        embed_model="m",
        http=openai.DefaultHttpxClient(transport=httpx2.MockTransport(gateway)),
    )
    texts = [str(i) for i in range(EMBED_BATCH + 1)]
    assert llm.embed(texts) == [[float(t)] for t in texts]
    assert [str(r.url) for r in requests] == ["https://ai-gateway.vercel.sh/v1/embeddings"] * 2
    assert [len(json.loads(r.content)["input"]) for r in requests] == [EMBED_BATCH, 1]
    assert json.loads(requests[0].content)["model"] == "m"


def test_no_texts_means_no_request() -> None:
    def gateway(request: httpx2.Request) -> httpx2.Response:
        raise AssertionError("the gateway was called")

    llm = GatewayLLM(
        "key",
        chat_model="chat",
        embed_model="m",
        http=openai.DefaultHttpxClient(transport=httpx2.MockTransport(gateway)),
    )
    assert llm.embed([]) == []


def chat(content: str | None) -> tuple[GatewayLLM, list[httpx2.Request]]:
    """A model that answers every chat request with `content`, and the requests it got."""
    requests: list[httpx2.Request] = []

    def gateway(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        choice = {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}
        usage = {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}
        body = {"id": "1", "object": "chat.completion", "created": 1, "model": "m"}
        return httpx2.Response(200, json=body | {"choices": [choice], "usage": usage})

    http = openai.DefaultHttpxClient(transport=httpx2.MockTransport(gateway))
    return GatewayLLM("key", chat_model="chat", embed_model="m", http=http), requests


SCHEMA = {"type": "object", "properties": {}, "required": [], "additionalProperties": False}


def test_a_json_reply_is_asked_for_by_schema_and_without_reasoning() -> None:
    llm, requests = chat('{"a": 1}')
    assert llm.complete_json("sys", "user", schema=SCHEMA, max_tokens=50) == ({"a": 1}, Usage(7, 3))
    [request] = requests
    body = json.loads(request.content)
    assert str(request.url) == "https://ai-gateway.vercel.sh/v1/chat/completions"
    assert body["model"] == "chat" and body["max_tokens"] == 50
    assert body["messages"] == [{"role": "system", "content": "sys"}, {"role": "user", "content": "user"}]
    assert body["response_format"]["json_schema"]["schema"] == SCHEMA
    # Reasoning tokens count towards max_tokens and would cut the reply short.
    assert body["reasoning_effort"] == "none"


@pytest.mark.parametrize("content", [None, "", "not json", "[1]", '{"a": '])
def test_a_reply_that_is_not_a_json_object_is_none(content: str | None) -> None:
    llm, _ = chat(content)
    assert llm.complete_json("sys", "user", schema=SCHEMA, max_tokens=50) == (None, Usage(7, 3))
