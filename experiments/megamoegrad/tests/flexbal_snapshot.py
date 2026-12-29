"""Translate FlexBal's device planner output into the independent Grad test ABI."""
import torch

from .reference import Batch


def physical_rows(ids, physical, mapping):
    world, tokens, k = ids.shape
    if (mapping.ndim != 2 or mapping.shape[0] != world or mapping.shape[1] % 2
            or physical.shape != ids.shape or any(t.dtype != torch.int32 for t in (ids, physical, mapping))):
        raise ValueError("invalid FlexBal route tensors")
    slots = mapping.shape[1]
    local = slots // 2
    home = torch.arange(world * local).view(world, local)
    copies = mapping[:, local:].contiguous()
    if (not torch.equal(mapping[:, :local], home) or (copies < -1).any()
            or (copies >= world * local).any()
            or (copies // local == torch.arange(world)[:, None]).any()):
        raise ValueError("invalid home or replica map")
    sorted_copies = copies.sort(1).values
    if ((sorted_copies[:, 1:] >= 0) & (sorted_copies[:, 1:] == sorted_copies[:, :-1])).any():
        raise ValueError("duplicate replica on a worker")
    flat = physical.flatten().long()
    if ((flat < 0).any() or (flat >= mapping.numel()).any() or (ids < 0).any()
            or not torch.equal(mapping.flatten()[flat], ids.flatten())):
        raise ValueError("physical IDs do not resolve to the supplied logical IDs")
    # Stable sorting keeps source rank, token and TopK position within each slot.
    order = torch.argsort(flat, stable=True)
    rows = torch.stack((flat[order] % slots, order // (tokens * k),
                        order // k % tokens, order % k), dim=1).int()
    counts = torch.bincount(flat, minlength=world * slots).view(world, slots)
    active = copies[counts[:, local:] > 0]
    returns = int(torch.bincount(active.long() // local, minlength=world).max())
    return copies, list(rows.split(counts.sum(1).tolist())), returns


def snapshot_info(part):
    return {key: part[key] for key in ("session", "seed", "routing", "profile", "proportional", "capacity")}


def load_snapshot(directory, cfg, world):
    parts = [torch.load(directory / f"rank{r}.pt", map_location="cpu", weights_only=True, mmap=True)
             for r in range(world)]
    info = snapshot_info(parts[0])
    mapping = parts[0]["mapping"]
    if mapping.shape != (world, 2 * cfg.local):
        raise ValueError("expected FlexBal [EP, 2*local] mapping")
    for rank, part in enumerate(parts):
        if (part["rank"] != rank or part["world"] != world or not torch.equal(part["mapping"], mapping)
                or any(part[key] != value for key, value in info.items())):
            raise ValueError("mixed FlexBal snapshots or inconsistent mapping")
        for name, width, dtype in (("ids", cfg.topk, torch.int32), ("physical", cfg.topk, torch.int32),
                                   ("p", cfg.topk, torch.float32), ("x", cfg.h, torch.bfloat16),
                                   ("dy", cfg.h, torch.bfloat16)):
            if part[name].shape != (cfg.capacity, width) or part[name].dtype != dtype:
                raise ValueError(f"rank {rank}: bad {name} shape or dtype")
        for key, n in (("weights", cfg.local), ("shared", 1)):
            for (data, scale), (h, w) in zip(part[key], ((cfg.h, 2 * cfg.i), (cfg.i, cfg.h)), strict=True):
                if (data.shape != (n, h, w) or scale.shape != (n, h // 32, w)
                        or data.dtype != torch.uint8 or scale.dtype != torch.uint8):
                    raise ValueError(f"rank {rank}: bad {key} MXFP8 planes")

    def stack(key):
        return torch.stack([part[key] for part in parts])

    ids = stack("ids")
    copies, rows, returns = physical_rows(ids, stack("physical"), mapping)
    if max(map(len, rows)) > info["capacity"]:
        raise ValueError("device plan exceeds receive capacity")
    batch = Batch(stack("x"), stack("dy"), ids, stack("p"), copies, rows, info["seed"],
                  [(p["weights"], p["shared"]) for p in parts])
    return batch, returns, info
