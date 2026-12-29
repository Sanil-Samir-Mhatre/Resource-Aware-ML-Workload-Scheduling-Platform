from pathlib import Path
from jobsdk.checkpoint import Checkpoint

def test_resume_without_lost_iterations(tmp_path):
    c = Checkpoint(tmp_path, "test", 0)
    c.stopping = True
    assert c.poll(12, lambda p: Path(p).write_text("12"))
    values = []
    assert c.resume(lambda p: values.append(Path(p).read_text())) == 12
    assert values == ["12"]
