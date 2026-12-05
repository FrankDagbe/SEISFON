import numpy as np
import matplotlib.pyplot as plt


# ── Core helpers ─────────────────────────────────────────────────────────────

def softplus(x):
    return np.log1p(np.exp(x))


def weight_distance(R, alpha=0.08):
    """
    Smooth distance weighting anchored at w(100 km) = 1.
    """
    R    = np.asarray(R, dtype=float)
    R0   = 60.0
    s    = 12.0
    a    = 40 * alpha
    g     = softplus((R0 - R)     / s)
    g_ref = softplus((R0 - 100.0) / s)
    return np.exp(a * (g - g_ref))


def weight_pga(P, gamma=12.0):
    """
    Smooth PGA weighting with accelerating importance at high PGA.
    """
    P    = np.asarray(P, dtype=float)
    P0   = 0.12
    s    = 0.07
    p    = 1.6
    c    = gamma / (12.0 ** p)
    g     = softplus((P - P0) / s)
    g_ref = softplus((0.1 - P0) / s)
    return np.exp(c * (g ** p - g_ref ** p))


# ── Diagnostic plots ─────────────────────────────────────────────────────────

def plot_distance_weight(alpha=0.08):
    R   = np.linspace(0, 200, 2000)
    w_R = weight_distance(R, alpha=alpha)

    plt.figure(figsize=(7.2, 5.2))
    plt.plot(R, w_R, color="black", lw=2)
    plt.yscale("log")
    plt.xlabel("Epicentral Distance R (km)")
    plt.ylabel(r"Weight $w_R$")
    plt.title("Distance Weighting")
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_pga_weight(gamma=12.0):
    PGA   = np.linspace(0, 1.0, 2000)
    w_PGA = weight_pga(PGA, gamma=gamma)

    plt.figure(figsize=(7.2, 5.2))
    plt.plot(PGA, w_PGA, color="black", lw=2)
    plt.yscale("log")
    plt.xlabel("PGA (g)")
    plt.ylabel(r"Weight $w_{\mathrm{PGA}}$")
    plt.title("PGA Weighting")
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.show()