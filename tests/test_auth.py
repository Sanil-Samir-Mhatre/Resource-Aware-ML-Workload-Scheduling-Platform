from fastapi.testclient import TestClient
from api.main import app
from metrics.storage import Store

def test_owner_isolation(tmp_path, monkeypatch):
    monkeypatch.setenv("WAITGUARD_TOKENS", '{"token-a":"alice","token-b":"bob"}')
    monkeypatch.setattr("api.service.Store", lambda: Store(tmp_path / "auth.sqlite"))
    with TestClient(app) as c:
        assert c.get("/state").status_code == 401
        a = {"Authorization":"Bearer token-a"}
        b = {"Authorization":"Bearer token-b"}
        c.post("/reset", headers=a, json={"policies":["fifo","waitguard"],"count":1})
        ids = c.post("/save", headers=a).json()["ids"]
        assert c.get("/runs", headers=b).json() == []
        assert c.get(f"/runs/{ids[0]}", headers=b).status_code == 404
        assert c.get("/runs", headers=a).json()
