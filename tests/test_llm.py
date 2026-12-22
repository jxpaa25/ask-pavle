import json

import httpx2
import openai

from ask_pavle.llm import EMBED_BATCH, GatewayLLM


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
        "key", embed_model="m", http=openai.DefaultHttpxClient(transport=httpx2.MockTransport(gateway))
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
        "key", embed_model="m", http=openai.DefaultHttpxClient(transport=httpx2.MockTransport(gateway))
    )
    assert llm.embed([]) == []
