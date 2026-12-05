"""API contract tests (FastAPI TestClient, isolated temp DB + config)."""


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_dashboard_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Complaint Intelligence" in r.text


def test_classify_and_fetch(client):
    r = client.post("/api/v1/classify", json={"text": "मेरा प्रोडक्ट अभी तक डिलीवर नहीं हुआ।", "customer_id": "C-1", "channel": "app"})
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_category"] == "Delivery Issue"
    assert body["detected_language"]["code"] == "hi"
    assert body["id"].startswith("CMP-")
    got = client.get(f"/api/v1/complaints/{body['id']}").json()
    assert got["customer_id"] == "C-1" and got["original_text"] == body["original_text"]


def test_validation_error(client):
    assert client.post("/api/v1/classify", json={"text": ""}).status_code == 422


def test_batch(client):
    texts = ["Product is not working properly.", "Payment deducted but order not confirmed.", "asdf qwerty"]
    r = client.post("/api/v1/classify/batch", json={"complaints": [{"text": t} for t in texts]})
    body = r.json()
    assert r.status_code == 200 and body["count"] == 3
    assert body["needs_review"] >= 1
    assert [x["original_text"] for x in body["results"]] == texts


def test_review_loop_feeds_training(client):
    r = client.post("/api/v1/classify", json={"text": "hello?? anyone there"}).json()
    assert r["status"] == "needs_review"
    queue = client.get("/api/v1/review-queue").json()
    assert any(x["id"] == r["id"] for x in queue)

    bad = client.post(f"/api/v1/complaints/{r['id']}/review", json={"category_ids": ["nope"]})
    assert bad.status_code == 422

    ok = client.post(f"/api/v1/complaints/{r['id']}/review",
                     json={"category_ids": ["other"], "reviewer": "qa", "add_to_training": True})
    assert ok.status_code == 200 and ok.json()["status"] == "reviewed"
    assert all(x["id"] != r["id"] for x in client.get("/api/v1/review-queue").json())
    assert client.get("/api/v1/stats").json()["feedback_examples"] >= 1


def test_category_crud_and_retrain(client):
    before = len(client.get("/api/v1/categories").json())
    new = {
        "name": "Warranty Issue",
        "description": "Warranty claims rejected, warranty card missing, extended warranty not registered",
        "team": "Warranty Desk",
        "examples": [
            "My warranty claim was rejected without reason",
            "वारंटी कार्ड बॉक्स में नहीं था",
            "extended warranty registration failed",
            "वॉरंटी क्लेम नाकारला",
        ],
    }
    r = client.post("/api/v1/categories", json=new)
    assert r.status_code == 201 and r.json()["retrained"]["categories"] == before + 1
    pred = client.post("/api/v1/classify", json={"text": "they refused my warranty claim", "store": False}).json()
    assert pred["suggested_categories"][0]["id"] == "warranty_issue"

    assert client.post("/api/v1/categories/warranty_issue/examples", json={"examples": ["warranty not honoured"]}).status_code == 200
    assert client.delete("/api/v1/categories/warranty_issue").status_code == 200
    assert client.delete("/api/v1/categories/other").status_code == 422  # fallback is protected
    names = [c["name"] for c in client.get("/api/v1/categories").json()]
    assert "Warranty Issue" not in names and len(names) == before


def test_category_needs_examples(client):
    r = client.post("/api/v1/categories", json={"name": "X", "examples": ["only one"]})
    assert r.status_code == 422
    # numbers / duplicates are not training examples
    r = client.post("/api/v1/categories", json={"name": "X", "examples": ["4", "3", "3"]})
    assert r.status_code == 422


def test_stats_and_model_info(client):
    s = client.get("/api/v1/stats").json()
    assert s["total_complaints"] >= 1 and "by_language" in s
    info = client.get("/api/v1/model/info").json()
    assert info["embedding_model"] and len(info["categories"]) == len(client.get("/api/v1/categories").json())
