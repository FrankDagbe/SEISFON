"""Loading the trained SEISFON model."""
from pathlib import Path
import torch
from .model import SeisfonGeo

WEIGHTS = Path(__file__).resolve().parents[2] / "weights" / "seisfon_rt_best.pt"
ARCH = dict(act="silu", H=96, drop=0.2)


def load_seisfon(weights=None, device="cpu"):
    """The trained model, ready for estimation (evaluation mode). The number of stations with a learned station term is read from the file."""
    state = torch.load(weights or WEIGHTS, map_location=device)
    model = SeisfonGeo(state["z.weight"].shape[0], **ARCH).to(device)
    model.load_state_dict(state); model.eval()
    return model
