"""Data for training and evaluation, the spectral transforms, and the version-1 score.

One sample = (earthquake graph, one of its hidden-station sets, clock step t). The target at a hidden station is its
cumulative spectrum at that same step (t = 0..19 -> 3..60 s, t = 20 -> end of shaking). All graphs are held as dense
padded tensors (at most 20 stations) on one device."""
import pickle, numpy as np, torch

NMAX, NT, NP = 20, 21, 86
BINS = ["4.0-5.0", "5.1-5.5", "5.6-6.0", "6.1-6.5", "6.6-7.0", ">7.0"]
LAB = [str(3 * (t + 1)) for t in range(20)] + ["EoS"]                 # clock labels, s

# ---- transforms: graphs store Tr(SA) = e SA^(1/e) / 2; scores and losses use ln(SA + 1e-4 g) ----
EPS = 1e-4
_E = float(np.e)
raw_ = lambda y: (2.0 * y.clamp(min=0) / _E) ** _E                     # Tr -> SA in g
lg_ = lambda y: torch.log(raw_(y) + EPS)                                # Tr -> ln(SA + 1e-4 g)
to_tr = lambda x: _E * (x.clamp(min=0) + 1e-12) ** (1 / _E) / 2        # SA in g -> Tr


class Data:
    def __init__(self, path, device="cpu"):
        G = pickle.load(open(path, "rb")); self.eids = sorted(G); E = len(self.eids); self.dev = device
        Y = torch.zeros(E, NMAX, NT, NP); geom = torch.zeros(E, NMAX, 3); ea = torch.zeros(E, NMAX, NMAX, 5)
        valid = torch.zeros(E, NMAX, dtype=torch.bool); ra = torch.zeros(E, NMAX)
        self.split, self.bin, self.country, self.mag = [], [], [], []
        masks = {"Train": [], "Val": [], "Test": []}

        # station vocabulary from Train earthquakes only; 0 = station never seen in Train
        self.voc = {}
        for e in self.eids:
            if G[e]["split"] == "Train":
                for st in G[e]["stations"]: self.voc.setdefault(st, len(self.voc) + 1)
        self.nvoc = len(self.voc) + 1

        sidx = torch.zeros(E, NMAX, dtype=torch.long)
        for k, e in enumerate(self.eids):
            g = G[e]; n = len(g["stations"]); valid[k, :n] = True
            Y[k, :n] = torch.tensor(g["Y"]); geom[k, :n] = torch.tensor(g["geom"])
            ra[k, :n] = torch.tensor(g["info"]["r_from_anchor_km"], dtype=torch.float32)
            s_, d_ = g["edge_index"]; ea[k, s_, d_] = torch.tensor(g["edge_attr"])
            for i, st in enumerate(g["stations"]): sidx[k, i] = self.voc.get(st, 0)
            self.split.append(g["split"]); self.bin.append(g["bin"]); self.country.append(g["country"]); self.mag.append(g["info"]["magnitude"])
            pos = {s: i for i, s in enumerate(g["stations"])}
            for m in g["masks"]:
                mm = np.zeros(NMAX, bool); mm[[pos[s] for s in m]] = True; masks[g["split"]].append((k, mm))
        self.split, self.bin, self.country, self.mag = map(np.array, (self.split, self.bin, self.country, self.mag))

        # a station is recording once its sheet is non-zero; first = first recording step (99 = never within 60 s)
        started = (Y > 0).any(-1); started[:, :, -1] |= valid
        first = torch.where(started[..., :20].any(-1), started[..., :20].float().argmax(-1), torch.full((E, NMAX), 99.))

        # fixed scalers from Train earthquakes
        tr = torch.tensor(self.split == "Train"); v = valid[tr]
        self.vs_mu, self.vs_sd = geom[tr][..., 2][v].mean(), geom[tr][..., 2][v].std()
        ee = ea[tr][v[:, :, None] & v[:, None, :] & ~torch.eye(NMAX, dtype=torch.bool)]
        self.ea_mu, self.ea_sd = ee.mean(0), ee.std(0).clamp(min=1e-3)

        to = lambda x: x.to(device)
        self.Y, self.geom, self.ea, self.valid, self.ra, self.sidx, self.started, self.first = map(to, (Y, geom, ea, valid, ra, sidx, started, first))
        self.vs_mu, self.vs_sd, self.ea_mu, self.ea_sd = map(to, (self.vs_mu, self.vs_sd, self.ea_mu, self.ea_sd))
        self.M = {s: (torch.tensor([a for a, _ in v_], device=device), torch.tensor(np.stack([b for _, b in v_]), device=device)) for s, v_ in masks.items()}

        # spread of ln Sa per (step, period) over Train stations: the weights of the log-matched loss
        self.varl = lg_(self.Y[tr.to(device)][self.valid[tr.to(device)]]).var(0).clamp(min=1e-4)

    def batch(self, ev, mask, t):
        """ev (B,), mask (B, N) bool, t (B,) -> dict of tensors. Node features = [geom 3, spectrum so far 86, sensor, started]."""
        dev = self.dev; B = len(ev); ar = torch.arange(B, device=dev); eye = torch.eye(NMAX, dtype=torch.bool, device=dev)
        valid = self.valid[ev]; masked = mask & valid; sensor = valid & ~masked
        started = sensor & self.started[ev][ar, :, t]
        Yall = self.Y[ev]; Yt = Yall[ar, :, t] * started[..., None]
        geom = self.geom[ev].clone(); geom[..., 2] = (geom[..., 2] - self.vs_mu) / self.vs_sd * valid
        x = torch.cat([geom, Yt, sensor[..., None].float(), started[..., None].float()], -1)
        pair = valid[:, :, None] & valid[:, None, :] & ~eye
        ea = (self.ea[ev] - self.ea_mu) / self.ea_sd * pair[..., None]
        first = self.first[ev]
        since = torch.where(first <= t[:, None].float(), t[:, None].float() - first, torch.full_like(first, -1.))
        since = torch.where(sensor, since, torch.full_like(since, -1.))           # a hidden station's start time is unknown
        return dict(x=x, Yt=Yt, ea=ea, pair=pair, valid=valid, masked=masked, sensor=sensor, started=started, t=t, ev=ev,
                    y=Yall[ar, :, t], sidx=self.sidx[ev] * valid, ra=self.ra[ev], first=first, since=since, Yhist=Yall * sensor[..., None, None])


def r2(p, y):
    """R2 per period, pooled over the hidden stations given."""
    return 1 - ((y - p) ** 2).sum(0) / (((y - y.mean(0)) ** 2).sum(0) + 1e-12)


@torch.no_grad()
def predict_ln(D, model, split, every=1, bs=256, ts=range(NT)):
    """Predictions at hidden stations in ln(SA + 1e-4 g): {t: (pred, true, earthquake index)} as numpy.
    `model` is any callable batch -> Tr-space prediction (SEISFON-RT or a benchmark)."""
    was_training = getattr(model, "training", False)
    if hasattr(model, "eval"): model.eval()
    ev, mk = D.M[split]; ev, mk = ev[::every], mk[::every]; out = {}
    for t in ts:
        P, Y, E = [], [], []
        for a in range(0, len(ev), bs):
            b = D.batch(ev[a:a + bs], mk[a:a + bs], torch.full((len(ev[a:a + bs]),), t, device=D.dev)); m = b["masked"] & b["valid"]
            P.append(lg_(model(b))[m].cpu()); Y.append(lg_(b["y"])[m].cpu()); E.append(b["ev"][:, None].expand_as(m)[m].cpu())
        out[t] = (torch.cat(P).numpy(), torch.cat(Y).numpy(), torch.cat(E).numpy())
    if was_training: model.train()                                         # back to the mode it was in
    return out


def version1(D, model, split, every=2):
    """The paper's score: R2 per period in ln(SA + 1e-4 g) over the split's hidden stations, at each step, averaged
    over periods and steps. Returns (score, per-step array NT x NP)."""
    res = predict_ln(D, model, split, every)
    per = np.stack([r2(*res[t][:2]) for t in range(NT)])
    return float(per.mean()), per
