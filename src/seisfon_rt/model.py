"""SEISFON-RT models.

SeisfonRT (v3b) is the earlier model, kept as the base class: SeisfonGeo inherits its layers, so the saved weights load
by name. SeisfonGeo is the final model (below). The v3b description:
SEISFON-RT (v3b): site-deconvolved, delay-aware convex transfer with a self-located focus.

For a hidden site i at clock step t (target: its spectrum at t):
  1. focus from the zero rows (solver.py): R_i = solved distance, a_i = predicted start time
  2. copy on the hidden site's own clock: donor j read at column q_ij = t - (a_i - a_j)/3 (never after t),
     scaled by the solved-distance law exp(beta_p (log R_j - log R_i))
  3. station terms:  Y_i = s_i + sum_j w_ij (Ycopy_ij - s_j) + trend_i + eps_i,   w = softmax over recording donors (convex)
     s = low-rank learned station term + Vs30 part; trend = event-specific trend fitted on the recording stations (leave-self-out)
  4. arrival gate: prediction x sigmoid(gate) (has the shaking reached this site yet?)
Recording (visible, started) stations return their own value."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from .core import NP, EPS, raw_, lg_, to_tr
from .layers import GATv2Dense
from . import solver


class SeisfonRT(nn.Module):
    def __init__(s, nvoc, H=96, heads=4, layers=3, rank=32, drop=0.2, site_drop=0.3, rot=True,
                 use_site=True, use_solver=True, use_copy=True, use_law=True, use_gate=True, use_eps=True, adapt=True):
        super().__init__()
        s.cfg = dict(use_site=use_site, use_solver=use_solver, use_copy=use_copy, use_law=use_law, use_gate=use_gate, use_eps=use_eps, adapt=adapt)
        s.site_drop, s.rot, s.drop = site_drop, rot, nn.Dropout(drop)
        s.z = nn.Embedding(nvoc, rank); nn.init.zeros_(s.z.weight); s.Bs = nn.Linear(rank, NP, bias=False); s.vs = nn.Linear(1, rank, bias=False)   # station term
        s.inp = nn.Linear(3 + NP + 2 + 2 + 3, H)
        s.gat = nn.ModuleList([GATv2Dense(H, H, heads) for _ in range(layers)]); s.ln = nn.ModuleList([nn.LayerNorm(H) for _ in range(layers)])
        s.q, s.k = nn.Linear(H, 64), nn.Linear(H, 64); s.eb = nn.Linear(5 + 1, 1)                     # transfer weights
        s.beta = nn.Parameter(torch.zeros(NP))                                                          # solved-distance law, per period
        s.gate = nn.Sequential(nn.Linear(H, 64), nn.GELU(), nn.Linear(64, NP))
        s.eps = nn.Sequential(nn.Linear(H, H), nn.GELU(), nn.Linear(H, NP)); nn.init.zeros_(s.eps[2].weight); nn.init.zeros_(s.eps[2].bias)
        s.loglamr = nn.Parameter(torch.full((6,), 3.0))                                                 # ridge strengths of the trend

    def forward(s, b):
        c = s.cfg; x, valid, obs, sensor, t, ea = b["x"], b["valid"], b["started"], b["sensor"], b["t"], b["ea"]
        B, N, _ = x.shape; dev = x.device; tf = t.float()[:, None].expand(B, N) / 20
        xy = b["ra"][..., None] * x[..., :2]                                                          # anchor-frame km
        R, ta = (solver.solve(xy, b["first"], t, sensor, valid)[:2]) if c["use_solver"] else (b["ra"], torch.zeros(B, N, device=dev))
        clock = torch.where(t == 20, torch.full_like(t, 60), 3 * (t + 1)).float()[:, None]
        if s.training and s.rot:                                                                      # random rotation / mirror of the anchor frame
            a = torch.rand(B, 1, device=dev) * 6.2832; cs, sn = torch.cos(a), torch.sin(a); fl = (torch.rand(B, 1, device=dev) < 0.5).float() * 2 - 1
            x = x.clone(); cx, sx = x[..., 0], x[..., 1] * fl; x[..., 0], x[..., 1] = cs * cx - sn * sx, sn * cx + cs * sx
            ea = ea.clone(); ea[..., 3] = ea[..., 3] * fl[:, :, None]
        since = b["since"]; sf = torch.where(since >= 0, since / 20, torch.full_like(since, -0.5))
        feat = torch.stack([torch.log1p(R / 20), ((clock - ta) / 30).clamp(-1, 2), (ta <= clock).float()], -1) * valid[..., None] * float(c["use_solver"])
        h = s.drop(s.inp(torch.cat([x, sf[..., None], tf[..., None], feat], -1))); adj = b["pair"] | torch.diag_embed(valid)
        for g, n in zip(s.gat, s.ln): h = h + s.drop(F.gelu(n(g(h, ea, adj))))
        zz = s.z(b["sidx"])                                                                           # station terms
        if s.training and s.site_drop > 0: zz = zz * (torch.rand(B, N, 1, device=dev) > s.site_drop).float()
        site = s.Bs(zz + s.vs(x[..., 2:3])) if c["use_site"] else torch.zeros(B, N, NP, device=dev)
        Yh = b["Yhist"]                                                                               # (B, N, 21, P), hidden donors zeroed
        if c["use_copy"] and c["use_solver"]:                                                         # donor j on target i's clock
            tt = torch.where(t == 20, torch.full_like(t, 19), t).float()[:, None, None]
            q = (tt - (ta[:, :, None] - ta[:, None, :]) / 3).clamp(max=tt.expand(B, N, N)).clamp(min=-1)
            i0 = q.floor(); fr = (q - i0)[..., None]
            bi = torch.arange(B, device=dev)[:, None, None].expand(B, N, N); ji = torch.arange(N, device=dev)[None, None, :].expand(B, N, N)
            look = lambda idx: Yh[bi, ji, idx.clamp(min=0).long()] * (idx >= 0).float()[..., None]
            Yc = (1 - fr) * look(i0) + fr * look((i0 + 1).clamp(max=19))
            Yc = torch.where((t == 20)[:, None, None, None], Yh[:, None, :, 20].expand(B, N, N, NP), Yc)
        else:
            Yc = b["Yt"][:, None].expand(B, N, N, NP)
        if c["use_law"] and c["use_solver"]:
            lr = torch.log(R + 5.0); Yc = Yc * torch.exp(s.beta.clamp(-2, 2) * (lr[:, None, :, None] - lr[:, :, None, None]))
        dl = (ta[:, :, None] - ta[:, None, :]).abs()[..., None] / 30 * float(c["use_solver"])
        sc = (s.q(h)[:, :, None] * s.k(h)[:, None]).sum(-1) / 8 + s.eb(torch.cat([ea, dl], -1))[..., 0]
        ok = obs[:, None, :].expand(B, N, N); w = torch.softmax(sc.masked_fill(~ok, -1e9), -1) * ok.float()
        resid = Yc - site[:, None]
        pred = site + torch.einsum("bij,bijp->bip", w, resid)
        if c["adapt"]:                                                                                # event trend from the recording stations
            ok2 = ok & ~torch.eye(N, dtype=torch.bool, device=dev)[None]; w2 = torch.softmax(sc.masked_fill(~ok2, -1e9), -1) * ok2.float()
            loo = site + torch.einsum("bij,bijp->bip", w2, resid); has = ok2.any(-1) & obs
            Rr = (b["Yt"] - loo) * has[..., None]
            Phi = torch.stack([torch.ones(B, N, device=dev), torch.log1p(b["ra"] / 20), x[..., 0], x[..., 1], x[..., 2]], -1) * valid[..., None]
            Pw = Phi * has[..., None]
            theta = torch.linalg.solve(Pw.transpose(1, 2) @ Pw + torch.diag_embed(torch.exp(s.loglamr[:5]))[None], Pw.transpose(1, 2) @ Rr)
            pred = pred + (Phi @ theta) * (~obs)[..., None]
        if c["use_eps"]: pred = pred + s.eps(h)
        if c["use_gate"]: pred = torch.sigmoid(s.gate(h) + 3.0) * pred
        return torch.where(obs[..., None], b["Yt"], pred)


ACT_FN = {"gelu": F.gelu, "relu": F.relu, "silu": F.silu}
ACT_MOD = {"gelu": nn.GELU, "relu": nn.ReLU, "silu": nn.SiLU}


class SeisfonGeo(SeisfonRT):
    """Final SEISFON-RT: geometric transfer in log units, with a chosen activation.

    For a hidden site i at clock step t:
      1. focus from the zero rows (solver.py): R = solved distance to the focus, ta = predicted start time
      2. each recording donor j is read on i's own clock and moved to i's distance in log units:
         L_ij = ln Sa_j(q_ij) + beta2_p (ln(R_j + 5) - ln(R_i + 5))
      3. ln Sa_i = s_i + sum_j w_ij (L_ij - s_j) + event trend_i + eps_i,  w = softmax over donors already shaking
         (a weighted geometric mean of Sa); s = station log-amplification (learned term + Vs30 part)
      4. arrival gate: Sa_i x sigmoid(gate)
    Recording stations return their own value. act: activation of the GAT stack, gate and eps ("gelu", "relu", "silu")."""

    def __init__(s, nvoc, act="gelu", **cfg):
        super().__init__(nvoc, **cfg)
        s.beta2 = nn.Parameter(torch.zeros(NP))                                     # distance law, log units, per period
        s.act = act
        for mod in s.modules():                                                     # swap GELU modules (gate, eps) for the chosen one
            for cn, ch in list(mod.named_children()):
                if isinstance(ch, nn.GELU): setattr(mod, cn, ACT_MOD[act]())

    def forward(s, b):
        act = ACT_FN[s.act]
        x, valid, obs, sensor, t, ea = b["x"], b["valid"], b["started"], b["sensor"], b["t"], b["ea"]
        B, N, _ = x.shape; dev = x.device; tf = t.float()[:, None].expand(B, N) / 20

        # focus and start times from the stations already recording (no catalogue)
        xy = b["ra"][..., None] * x[..., :2]; R, ta = solver.solve(xy, b["first"], t, sensor, valid)[:2]
        clock = torch.where(t == 20, torch.full_like(t, 60), 3 * (t + 1)).float()[:, None]

        # training only: random rotation / mirror of the anchor frame
        if s.training and s.rot:
            a = torch.rand(B, 1, device=dev) * 6.2832; cs, sn = torch.cos(a), torch.sin(a); fl = (torch.rand(B, 1, device=dev) < 0.5).float() * 2 - 1
            x = x.clone(); cx, sx = x[..., 0], x[..., 1] * fl; x[..., 0], x[..., 1] = cs * cx - sn * sx, sn * cx + cs * sx
            ea = ea.clone(); ea[..., 3] = ea[..., 3] * fl[:, :, None]

        # node embedding: features + time since start + solver outputs, then the GAT stack
        since = b["since"]; sf = torch.where(since >= 0, since / 20, torch.full_like(since, -0.5))
        feat = torch.stack([torch.log1p(R / 20), ((clock - ta) / 30).clamp(-1, 2), (ta <= clock).float()], -1) * valid[..., None]
        h = s.drop(s.inp(torch.cat([x, sf[..., None], tf[..., None], feat], -1))); adj = b["pair"] | torch.diag_embed(valid)
        for g, n in zip(s.gat, s.ln): h = h + s.drop(act(n(g(h, ea, adj))))

        # station log-amplification
        zz = s.z(b["sidx"])
        if s.training and s.site_drop > 0: zz = zz * (torch.rand(B, N, 1, device=dev) > s.site_drop).float()
        site = s.Bs(zz + s.vs(x[..., 2:3]))

        # donor j read on target i's clock: column q_ij = t - (ta_i - ta_j) / 3, never after t
        Yh = b["Yhist"]; tt = torch.where(t == 20, torch.full_like(t, 19), t).float()[:, None, None]
        q = (tt - (ta[:, :, None] - ta[:, None, :]) / 3).clamp(max=tt.expand(B, N, N)).clamp(min=-1); i0 = q.floor(); fr = (q - i0)[..., None]
        bi = torch.arange(B, device=dev)[:, None, None].expand(B, N, N); ji = torch.arange(N, device=dev)[None, None, :].expand(B, N, N)
        look = lambda idx: Yh[bi, ji, idx.clamp(min=0).long()] * (idx >= 0).float()[..., None]
        Yc = (1 - fr) * look(i0) + fr * look((i0 + 1).clamp(max=19))
        Yc = torch.where((t == 20)[:, None, None, None], Yh[:, None, :, 20].expand(B, N, N, NP), Yc)

        # geometric transfer over donors already shaking on the hidden clock
        lr = torch.log(R + 5.0); Lc = lg_(Yc) + s.beta2.clamp(-5, 5) * (lr[:, None, :, None] - lr[:, :, None, None])
        dl = (ta[:, :, None] - ta[:, None, :]).abs()[..., None] / 30
        sc = (s.q(h)[:, :, None] * s.k(h)[:, None]).sum(-1) / 8 + s.eb(torch.cat([ea, dl], -1))[..., 0]
        ok = obs[:, None, :].expand(B, N, N) & (raw_(Yc).amax(-1) > 1e-6)
        w = torch.softmax(sc.masked_fill(~ok, -1e9), -1) * ok.float(); hasd = ok.any(-1)
        resid = Lc - site[:, None]; pred = site + torch.einsum("bij,bijp->bip", w, resid)
        pred = torch.where(hasd[..., None], pred, torch.full_like(pred, float(np.log(EPS))))

        # event trend fitted on the recording stations (leave-self-out residuals), applied to hidden ones
        eye = torch.eye(N, dtype=torch.bool, device=dev)[None]; ok2 = ok & ~eye; w2 = torch.softmax(sc.masked_fill(~ok2, -1e9), -1) * ok2.float()
        loo = site + torch.einsum("bij,bijp->bip", w2, resid); has = ok2.any(-1) & obs; Rr = (lg_(b["Yt"]) - loo) * has[..., None]
        Phi = torch.stack([torch.ones(B, N, device=dev), torch.log1p(b["ra"] / 20), x[..., 0], x[..., 1], x[..., 2]], -1) * valid[..., None]; Pw = Phi * has[..., None]
        theta = torch.linalg.solve(Pw.transpose(1, 2) @ Pw + torch.diag_embed(torch.exp(s.loglamr[:5]))[None], Pw.transpose(1, 2) @ Rr)
        pred = pred + (Phi @ theta) * (~obs)[..., None] + s.eps(h)

        # back to Sa, arrival gate, and the Tr space of the targets
        rawp = (torch.exp(pred.clamp(max=3.0)) - EPS).clamp(min=0) * torch.sigmoid(s.gate(h) + 3.0)
        return torch.where(obs[..., None], b["Yt"], to_tr(rawp))
