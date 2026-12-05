"""Edge-conditioned GATv2 on a dense padded graph, and the 86 periods."""
import torch, torch.nn as nn, torch.nn.functional as F

PERIODS = [0, .01, .02, .03, .04, .05, .06, .07, .08, .09, .1, .115, .13, .145, .16, .175, .19, .205, .22, .235, .25, .265, .28, .295, .31, .325, .34, .355, .37, .385, .4, .42, .44, .46, .48, .5, .525, .55, .575, .6, .625, .65, .675, .7, .725, .75, .775, .8, .825, .85, .875, .9, .925, .95, .975, 1, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.35, 1.4, 1.45, 1.5, 1.6, 1.7, 1.8, 1.9, 2, 2.1, 2.2, 2.3, 2.4, 2.5, 2.75, 3, 3.25, 3.5, 3.75, 4, 4.25, 4.5, 4.75, 5]


class GATv2Dense(nn.Module):
    def __init__(s, din, dout, heads, de=5):
        super().__init__(); s.h, s.d = heads, dout // heads
        s.ws, s.wt, s.we = nn.Linear(din, dout), nn.Linear(din, dout), nn.Linear(de, dout, bias=False)
        s.a = nn.Parameter(torch.randn(heads, s.d) * 0.1)

    def forward(s, h, ea, adj):
        B, N, _ = h.shape
        hs, ht, he = s.ws(h).view(B, N, s.h, s.d), s.wt(h).view(B, N, s.h, s.d), s.we(ea).view(B, N, N, s.h, s.d)
        e = (F.leaky_relu(hs[:, :, None] + ht[:, None] + he, 0.2) * s.a).sum(-1).masked_fill(~adj[..., None], -1e9)   # score i <- j
        a = torch.softmax(e, 2) * adj[..., None]
        return torch.einsum("bijh,bjhd->bihd", a, ht).reshape(B, N, -1)
