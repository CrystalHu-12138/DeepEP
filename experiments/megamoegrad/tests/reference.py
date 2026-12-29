"""Independent CPU reference. Only the test fixture constructs synthetic forward rows."""

from dataclasses import dataclass

import torch


def mx(x):
    """MXFP8 round trip on the last axis. The last group may have fewer than 32 values."""
    width = x.shape[-1]
    groups = torch.nn.functional.pad(x.float(), (0, -width % 32)).unflatten(-1, (-1, 32))
    peak = groups.abs().amax(-1, keepdim=True)
    scale = torch.where(peak == 0, 1.0, 2.0 ** torch.ceil(torch.log2(peak / 448)))
    return ((groups / scale).to(torch.float8_e4m3fn).float() * scale).flatten(-2)[..., :width]


def ref(x, dy, w1, w2, p, gate=None, shared=False, limit=1.0):
    """One physical slot. Wgrad's token-axis MX groups restart at each slot."""
    xh, d = mx(x), mx(dy)
    if gate is None:
        gate = (xh @ w1).bfloat16()
    g, v = gate.float().chunk(2, -1)
    gc, vc = g.clamp(max=limit), v.clamp(-limit, limit)
    act = torch.nn.functional.silu(gc) * vc
    du = d @ mx(w2).T
    dp = (du * act).sum(-1)
    sig = gc.sigmoid()
    dg = du * p * vc * sig * (1 + gc * (1 - sig)) * (g <= limit)
    dv = du * p * torch.nn.functional.silu(gc) * (v.abs() <= limit)
    z = torch.cat((dg, dv), -1)
    dx = mx(z) @ mx(w1).T
    dw1 = mx((x if shared else xh).T) @ mx(z.T).T
    dw2 = mx((p * act).T) @ mx(d.T).T
    return dx, dp, dw1, dw2


MODES = ("balanced", "random", "imbalanced", "rank-balanced-random", "rank-balanced-empty", "rank-balanced-tails")


def routes(cfg, world, mode, seed):
    t, k, local = cfg.capacity, cfg.topk, cfg.local
    n = world * local
    if mode not in MODES or k > n:
        raise ValueError("invalid routing mode or too few logical experts")
    gen = torch.Generator().manual_seed(seed)
    token = torch.arange(world * t).reshape(world, t, 1)
    lane = torch.arange(k)
    if mode == "balanced":
        ids = (token * k + lane) % n
    elif mode == "random":
        ids = torch.rand(world, t, n, generator=gen).topk(k).indices
    elif mode == "imbalanced":
        # All ranks contribute to logical expert zero. Drop one lane at the tail.
        ids = torch.rand(world, t, n - 1, generator=gen).topk(k - 1).indices + 1
        ids = torch.cat((torch.zeros_like(token), ids), dim=2)
        if k > 1:
            ids[:, -1, -1] = -1
    else:
        if local < 2 or k > world:
            raise ValueError("rank-balanced cases need >=2 local experts and topk <= world")
        dst = (torch.arange(world)[:, None, None] + token % t + lane) % world
        if mode == "rank-balanced-random":
            slot = torch.randint(local, (world, t, k), generator=gen)
        else:
            slot = 0 if mode == "rank-balanced-empty" else (token % t > 0).long()
        ids = dst * local + slot
    return ids.int()


def placement(ids, local, replicas, hot=False):
    """Split logical occurrences in source order, then save each rank's physical row order."""
    world = ids.shape[0]
    if ids.dtype != torch.int32 or (ids < -1).any() or (ids >= world * local).any():
        raise ValueError("invalid logical route")
    sorted_ids = ids.sort(-1).values
    if ((sorted_ids[..., 1:] >= 0) & (sorted_ids[..., 1:] == sorted_ids[..., :-1])).any():
        raise ValueError("duplicate logical expert")
    plan = torch.full((world, local), -1, dtype=torch.int32)
    rows = [[] for _ in range(world)]
    for g in range(world * local):
        owner, slot = divmod(g, local)
        locations = [(owner, slot)]
        if replicas and world > 1:
            if hot and g == 0:
                locations += [(r, local) for r in range(1, world)]
            elif not hot:
                locations.append(((owner + 1 + slot % (world - 1)) % world, local + slot))
        occurrences = (ids == g).nonzero()
        for i, (rank, physical) in enumerate(locations):
            take = occurrences[i :: len(locations)]
            if not len(take):
                continue
            if physical >= local:
                plan[rank, physical - local] = g
            rows[rank].append(torch.cat((torch.full_like(take[:, :1], physical), take), dim=1))
    result = []
    for parts in rows:
        table = torch.cat(parts).int() if parts else torch.empty((0, 4), dtype=torch.int32)
        result.append(table[table[:, 0].argsort(stable=True)])
    return plan, result


def weight_pair(h, mid, seed):
    """Generate representable masters and nonuniform first-axis E8M0 scales."""
    gen = torch.Generator().manual_seed(seed)
    out = []
    for shape in ((h, 2 * mid), (mid, h)):
        data = torch.randint(-4, 5, shape, generator=gen).float()
        exp = torch.randint(-7, -3, (shape[0] // 32, shape[1]), generator=gen)
        out.append(
            (
                data * (2.0 ** exp.repeat_interleave(32, 0)),
                data.to(torch.float8_e4m3fn).view(torch.uint8),
                (exp + 127).byte(),
            )
        )
    return out


@dataclass
class Batch:
    x: torch.Tensor
    dy: torch.Tensor
    ids: torch.Tensor
    prob: torch.Tensor
    plan: torch.Tensor
    rows: list
    seed: int
    planes: list | None = None


def make_batch(cfg, world, mode, seed, replicas=True, ids=None):
    ids = routes(cfg, world, mode, seed) if ids is None else ids
    if tuple(ids.shape) != (world, cfg.capacity, cfg.topk):
        raise ValueError("expected logical routes [world, seq, topk]")
    plan, rows = placement(ids, cfg.local, replicas, mode == "imbalanced")
    gen = torch.Generator().manual_seed(seed + 1)
    shape = (world, cfg.capacity, cfg.h)
    x, dy = (torch.randn(shape, generator=gen).bfloat16() for _ in range(2))
    p = torch.rand(ids.shape, generator=gen)
    p[:, 0, 0] = 0
    return Batch(x, dy, ids, p, plan, rows, seed)


def batch_weights(batch, cfg, rank, slot=None):
    if batch.planes is None:
        expert = len(batch.rows) * cfg.local + rank if slot is None else rank * cfg.local + slot
        return weight_pair(cfg.h, cfg.i, batch.seed + 100 + expert)
    result = []
    for data, scale in batch.planes[rank][int(slot is None)]:
        index = 0 if slot is None else slot
        q, sf = data[index], scale[index]
        values = q.view(torch.float8_e4m3fn).float()
        values.unflatten(0, (-1, 32)).mul_(torch.exp2(sf.float() - 127)[:, None, :])
        result.append((values, q, sf))
    return result


def slot_inputs(batch, cfg, rank, slot):
    rows = batch.rows[rank]
    src, t, lane = rows[rows[:, 0] == slot, 1:].long().T
    if not len(src):
        return None
    g = rank * cfg.local + slot if slot < cfg.local else int(batch.plan[rank, slot - cfg.local])
    if g < 0 or not (batch.ids[src, t, lane] == g).all():
        raise ValueError("physical slot does not match logical route")
    w1, w2 = batch_weights(batch, cfg, *divmod(g, cfg.local))
    return g, (src, t, lane), (batch.x[src, t], batch.dy[src, t], w1[0], w2[0], batch.prob[src, t, lane, None])


def saved_gate(batch, cfg, rank):
    parts = []
    for slot in range(2 * cfg.local):
        item = slot_inputs(batch, cfg, rank, slot)
        if item:
            x, _, w1, _, _ = item[2]
            parts.append((mx(x) @ w1).bfloat16())
    return torch.cat(parts) if parts else torch.empty(0, 2 * cfg.i, dtype=torch.bfloat16)


def shared_weights(batch, cfg, rank):
    return batch_weights(batch, cfg, rank)


def reference(batch, cfg, rank, *, shared, limit, accumulate=False):
    """Fold by owner after per-slot MX. No device code or collectives are needed."""
    dx = torch.zeros(cfg.capacity, cfg.topk, cfg.h)
    dp = torch.zeros_like(batch.prob[rank])
    dw1 = torch.full((cfg.local, cfg.h, 2 * cfg.i), float(accumulate))
    dw2 = torch.full((cfg.local, cfg.i, cfg.h), float(accumulate))
    seen = torch.zeros_like(dp, dtype=torch.bool)
    # Only local dW and routes sourced here are needed. Process homes first.
    for peer in [rank, *(r for r in range(len(batch.rows)) if r != rank)]:
        for slot in range(2 * cfg.local):
            item = slot_inputs(batch, cfg, peer, slot)
            if not item:
                continue
            g, (src, t, lane), args = item
            owner, home = divmod(g, cfg.local)
            mask = src == rank
            if owner != rank and not mask.any():
                continue
            xj, pj, w1j, w2j = ref(*args, limit=limit)
            index = t[mask], lane[mask]
            if seen[index].any() or (t[mask] * cfg.topk + lane[mask]).unique().numel() != index[0].numel():
                raise ValueError("duplicate inverse route")
            seen[index] = True
            dx[index], dp[index] = xj[mask], pj[mask]
            if owner == rank:
                dw1[home] += w1j
                dw2[home] += w2j
    if not torch.equal(seen, batch.ids[rank] >= 0):
        raise ValueError("missing inverse route")
    out = dict(dp=dp, dw1=dw1, dw2=dw2)
    sx = torch.zeros_like(dx[:, 0])
    if shared:
        w1, w2 = shared_weights(batch, cfg, rank)
        sx, _, s1, s2 = ref(batch.x[rank], batch.dy[rank], w1[0], w2[0], 1, shared=True, limit=limit)
        out.update(shared_dw1=s1 + int(accumulate), shared_dw2=s2 + int(accumulate))
    # A7 transfers each contribution in BF16. Reduce in fixed lane order in FP32.
    combined = sx.clone()
    for lane in range(cfg.topk):
        combined += dx[:, lane].bfloat16().float()
    out["dx"] = combined.bfloat16()
    return out
