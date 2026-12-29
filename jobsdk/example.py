"""Small CPU/GPU-capable PyTorch training example with resumable optimizer state."""
import os
import torch
from jobsdk.checkpoint import Checkpoint

def main():
    torch.manual_seed(17)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world > 1:
        import torch.distributed as dist
        dist.init_process_group("nccl" if device == "cuda" else "gloo")
    model = torch.nn.Linear(8, 1).to(device)
    if world > 1:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[0] if device == "cuda" else None)
    optimizer = torch.optim.Adam(model.parameters())
    torch.manual_seed(17 + rank)
    checkpoint = Checkpoint().install()
    def save(path):
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if device == "cuda" else []}, path)
    def load(path):
        state = torch.load(path, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"].cpu())
        if device == "cuda" and state.get("cuda_rng"):
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    iteration = checkpoint.resume(load)
    total = int(os.environ.get("MLJOB_ITERATIONS", "1000"))
    while iteration < total:
        x = torch.randn(16, 8, device=device)
        loss = model(x).square().mean()
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        iteration += 1
        stopping = checkpoint.stopping
        if world > 1:
            flag = torch.tensor(int(stopping), device=device)
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            stopping = bool(flag.item())
        if stopping:
            checkpoint.save(iteration, save)
            return
        if iteration % 50 == 0:
            checkpoint.save(iteration, save)
    checkpoint.save(iteration, save)
    from jobsdk.checkpoint import atomic_json
    atomic_json(checkpoint.directory / f"rank-{checkpoint.rank}.done", {"iteration": iteration})
    if world > 1:
        dist.destroy_process_group()

if __name__ == "__main__":
    try:
        main()
    except torch.cuda.OutOfMemoryError:
        Checkpoint().report_oom()
        raise
