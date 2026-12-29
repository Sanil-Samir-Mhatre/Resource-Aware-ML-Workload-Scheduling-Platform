import pytest
from education.gavel_round import max_min_shares, round_priorities, schedule_round

def test_teaching_max_min_homogeneous():
    shares = max_min_shares([[1], [1]], [1], [1, 1], [1, 1])
    assert shares[:, 0] == pytest.approx([.5, .5])

def test_teaching_round_priorities_and_conflicts():
    targets = {("A", "fast"): .5, ("B", "fast"): .5}
    seconds = {("A", "fast"): 8, ("B", "fast"): 2}
    priorities = round_priorities(targets, seconds)
    assert priorities["B", "fast"] > priorities["A", "fast"]
    candidates = {"A": {"jobs": ["A"], "gpus": 1}, "B": {"jobs": ["B"], "gpus": 1}}
    assert schedule_round(targets, seconds, candidates, {"fast": 1}) == [("B", "fast")]
