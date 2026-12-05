"""Zero-row solver (lesson from G2): from the VISIBLE stations' first non-zero columns and anchor-frame positions, find the
focus (x, y) and origin t0 that best explain when each started; stations still silent must not be reached yet. No catalogue.
Returns per node: solved distance to the focus (km), predicted start time (s on the event clock)."""
import torch
V = 7.0                                                      # km/s apparent front speed (tuned on Train earthquakes only)
_GX = torch.linspace(-300, 300, 61)
GRID = torch.stack(torch.meshgrid(_GX, _GX, indexing="xy"), -1).reshape(-1, 2)


@torch.no_grad()
def solve(xy, first, t, sensor, valid, tau=4.0):
    B, N, _ = xy.shape; grid = GRID.to(xy.device)
    clock = torch.where(t == 20, torch.full_like(t, 60), 3 * (t + 1)).float()
    seen = sensor & valid & (first <= torch.where(t == 20, torch.full_like(t, 19), t)[:, None])
    silent = sensor & valid & ~seen
    ts = 3.0 * first + 1.5                                                         # start ~ centre of its first column
    tt = torch.cdist(grid[None].expand(B, -1, -1), xy) / V                        # (B, grid, N) travel times
    w = seen.float()[:, None]; t0 = ((ts[:, None] - tt) * w).sum(-1) / w.sum(-1).clamp(min=1)
    cost = ((ts[:, None] - t0[..., None] - tt) ** 2 * w).sum(-1)
    cost = cost + (((clock[:, None, None] - (t0[..., None] + tt)).clamp(min=0) * silent.float()[:, None]) ** 2).sum(-1)
    cost = cost + 1e-4 * (grid ** 2).sum(-1)[None]                                 # tiny pull to the anchor when undetermined
    p = torch.softmax(-cost / tau, -1); foc = p @ grid; T0 = (p * t0).sum(-1)
    R = torch.linalg.norm(xy - foc[:, None], dim=-1)
    return R, T0[:, None] + R / V, foc
