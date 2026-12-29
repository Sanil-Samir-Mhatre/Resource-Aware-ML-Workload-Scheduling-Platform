import json
from profiler.published import solo_rates, gavel_workload, gavel_nodes
from experiments.philly import convert, stream_objects
from sim.engine import Simulator

def test_published_data():
    assert len(solo_rates()) > 0
    jobs = gavel_workload(7, 3, .5, 8)
    assert jobs == gavel_workload(7, 3, .5, 8)
    assert Simulator(gavel_nodes(), jobs, "fifo").run().done

def test_philly_conversion(tmp_path):
    path = tmp_path / "log"
    path.write_text(json.dumps([{"jobid":"j","status":"Pass","submitted_time":"2020-01-01 00:00:00",
        "attempts":[{"start_time":"2020-01-01 00:00:10","end_time":"2020-01-01 00:00:20",
                     "detail":[{"gpus":["gpu0"]}]}]}]), encoding="utf-8")
    assert len(list(stream_objects(path))) == 1
    rows = convert(path, seed=1, memory=8)
    assert len(rows) == 1 and rows[0]["arrival"] == 0 and rows[0]["gpus"] == 1
