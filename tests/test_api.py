from fastapi.testclient import TestClient
from api.main import app
from api.service import Session
from metrics.storage import Store, comparison_csv, summary

def test_api_and_switch_segments(tmp_path, monkeypatch):
    monkeypatch.setattr("api.service.Store", lambda: Store(tmp_path / "runs.sqlite"))
    with TestClient(app) as client:
        assert client.get("/policies").status_code == 200
        res = client.post("/reset", json={"mode":"switch","policies":["fifo"],"count":2,
                          "round_seconds":5})
        assert res.status_code == 200, res.text
        assert client.post("/switch", json={"scheduler":"srtf"}).status_code == 200
        state = client.get("/state").json()
        assert len(state["runs"][0]["segments"]) == 2
        assert client.post("/save").status_code == 200
        assert client.get("/runs").json()
        assert client.get("/export/csv").status_code == 200
        assert client.post("/reset", json={"policies":["fifo","waitguard"],"count":2}).status_code == 200
        assert client.post("/jobs", json={"id":"extra","arrival":0,"iterations":20,"gpus":1,
                           "memory":4,"throughput":{"fast":2,"slow":1}}).status_code == 200
        assert client.post("/jobs/extra/cancel").status_code == 200

def test_store_and_exports(tmp_path):
    from sim.engine import Simulator
    from sim.workloads import default_nodes, synthetic
    run = Simulator(default_nodes(), synthetic(4, 2), "fifo").run()
    store = Store(tmp_path / "store.sqlite")
    rid = store.save(run, 4, {"test":True})
    record = store.get(rid)
    assert record["scheduler"] == "fifo" and record["version"].startswith("0.1.0+")
    assert record["events"]
    rows = [("fifo", record["metrics"])]
    assert "avg_completion" in comparison_csv(rows)
    assert "# Comparison summary" in summary(rows)
