"""Loading the trained SEISFON model (compiled; runs on the CPU)."""
from pathlib import Path
import torch

MODEL_FILE = Path(__file__).resolve().parents[2] / "weights" / "seisfon_model.pt"
INPUTS = ("x", "valid", "started", "sensor", "t", "ea", "ra", "first", "since", "pair", "sidx", "Yhist", "Yt")


class Seisfon:
    """The trained model. Call it with a batch made by core.Data.batch: it returns the spectra of every station of the batch
    (recorded values at the triggered observed stations, estimates elsewhere), in the transformed space of the targets."""
    training = False

    def __init__(self, file=None):
        self.net = torch.jit.load(str(file or MODEL_FILE), map_location="cpu"); self.net.eval()

    @torch.no_grad()
    def __call__(self, batch):
        out = self.net(*[batch[k].cpu() for k in INPUTS])
        return out.to(batch["x"].device)

    def eval(self): return self
    def train(self, mode=True): return self
    def n_parameters(self): return sum(p.numel() for p in self.net.parameters())


def load_seisfon(file=None):
    return Seisfon(file)
