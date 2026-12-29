"""Independent clusters advance on a shared clock and immutable workload."""
from sim.engine import Simulator

class Comparison:
    def __init__(self, nodes, jobs, policies, **config):
        if not 1 <= len(policies) <= 4:
            raise ValueError("Choose one to four schedulers")
        self.runs = [Simulator(nodes, jobs, p, **config) for p in policies]
        self.now = 0.0
        self.round = self.runs[0].config["round_seconds"]

    @property
    def done(self):
        return all(r.done for r in self.runs)

    def step(self, *, snapshots=True):
        for r in self.runs:
            if not r.done:
                r.step()
        self.now += self.round
        for r in self.runs:
            r.now = self.now
        if snapshots:
            return [r.snapshot() for r in self.runs]

    def run(self, max_rounds=10000):
        for _ in range(max_rounds):
            if self.done:
                break
            self.step(snapshots=False)
        return self
