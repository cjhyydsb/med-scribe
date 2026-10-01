from __future__ import annotations


def test_list_initially_empty(make_client):
    with make_client() as client:
        resp = client.get("/api/consultations")

    assert resp.status_code == 200
    assert resp.json() == []
