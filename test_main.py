def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_search(client):

    response = client.get("/search", params={"query": "Transformer", "top_k": 5})
    assert response.status_code == 200
    assert response.json()["query"] == "Transformer"
    assert response.json()["top_k"] == 5
    assert response.json()["results"] == []


def test_get_document(client):
    response = client.get("/documents/abc")

    assert response.status_code == 422


def test_ask_no_citation(client):

    response = client.post(
        "/ask",
        params={
            "question": "Who is Miku?",
            "top_k": 3,
            "rerank": False,
            "temperature": 0.7,
        },
    )

    assert response.status_code == 200
    assert response.json()["answer"] == "No relevant information found."
    assert response.json()["top_k"] == 3
    assert response.json()["rerank"] == False
    assert response.json()["source"] == []
