from core.policies.base import OrderedPolicy
from core.policies.shares import SharePolicy

LABELS = {
    "kubernetes": ("Kubernetes default", "Approximation"),
    "fifo": ("FIFO", "Reimplemented"),
    "srtf": ("Shortest remaining time", "Reimplemented, assumes known job length"),
    "las": ("Least attained service", "Simplified reimplementation"),
    "fairness": ("Gavel fairness", "Reimplemented"),
    "efficiency": ("Efficiency, no guard", "Ablation"),
    "waitguard": ("WaitGuard", "Ours"),
}

def make_policy(name, w_max=300, objective="efficiency"):
    if name == "waitguard_plus":
        from core.policies.enhanced import EnhancedPolicy
        return EnhancedPolicy(objective, w_max)
    if name in ("kubernetes", "fifo", "srtf", "las"):
        return OrderedPolicy(name)
    if name == "fairness":
        return SharePolicy("fairness")
    if name == "efficiency":
        return SharePolicy("efficiency")
    if name == "waitguard":
        return SharePolicy(objective, w_max)
    raise ValueError(f"Unknown scheduler: {name}")
