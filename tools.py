"""
Optical property tools for light-absorbing carbonaceous aerosols.

Conversions between the imaginary refractive index (k), its spectral
dependence (w = -d ln k / d ln lam), the absorption function E(m),
the mass absorption cross-section (MAC), and the absorption Angstrom
exponent (AAE), together with Tauc-type band-gap models (standard,
Urbach-tailed, lognormally dispersed, and BrC/BC mixtures).

Units: wavelengths in nm, densities in kg/m3, MAC in m2/g, energies in eV.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from scipy.optimize import newton, minimize_scalar
from scipy.special import erfc

try:
    import PyMieScatt as ps  # optional, only needed for the mie_* functions
except ImportError:
    ps = None


# ==== CONSTANTS ================================================
h = 6.62607015e-34  # Planck's constant [J s]
c = 2.99792458e8    # speed of light [m/s]
e = 1.602176634e-19  # elementary charge [C]
HBARC = h * c / (2*np.pi) / e * 1e2  # reduced Planck's constant * speed of light [eV cm]

RHOM = 1800  # default material density [kg/m3]
LAM = 550    # default wavelength [nm]
N = 1.6      # default real refractive index
H = 1.1      # MAC/absorption RGD-FA correction
# NOTE: K0 is defined below (after mac2k) from a MAC of 8 m2/g.


# ==== UNIT CONVERSIONS =========================================
def lam2E(lam):
    """Convert wavelength [nm] to photon energy [eV]."""
    return h * c / e / (lam * 1e-9)

def E2lam(E):
    """Convert photon energy [eV] to wavelength [nm]."""
    return 1e9 * h * c / e / E


# ==== ABSORPTION FUNCTION, E(m) ================================
def zeta(n, k):
    """Ratio E(m) / (2/3 k), i.e., the local-field factor of the absorption function."""
    return 9 * n / ((n**2 - k**2 + 2)**2 + 4 * n**2 * k**2)

def zeta_prime(n, k):
    """Logarithmic derivative of zeta with respect to k."""
    return -(4 * k**2 * (-2 + k**2 + n**2)) / (k**4 + 2 * k**2 * (-2 + n**2) + (2 + n**2)**2)

def Em(n, k):
    """Absorption function E(m) from the complex refractive index m = n + ik."""
    return k * zeta(n, k) * (2/3)

def k2Em(k, n=N):
    """Absorption function E(m) from k (argument-order bridge to Em)."""
    return Em(n, k)

def Em2k(Em_vec, n=N):
    """
    Invert E(m) for k at fixed n (vectorized Newton solve).
    Returns NaN where E(m) exceeds its maximum for the given n.
    """
    Em_vec = np.atleast_1d(Em_vec)

    def objective(k, n, target_Em):
        return Em(n, k) - target_Em

    # Only values below the peak of E(m) are solved (lower branch).
    kmax = minimize_scalar(lambda x: -Em(n, x))['x']
    Em_split = Em(n, kmax)
    mask = Em_vec < Em_split

    x0 = np.full_like(Em_vec[mask], Em_split / 3, dtype=float)

    x1 = np.nan * np.ones_like(Em_vec)
    if np.any(mask):
        x1[mask] = newton(objective, x0, args=(n, Em_vec[mask]), tol=1e-6, maxiter=100)

    return x1


# ==== MAC, AAE, AND RELATED CONVERSIONS ========================
def mac2Em(mac, lam=LAM, rho=RHOM, h=H):
    """E(m) from MAC [m2/g] under Rayleigh (RDG-FA) theory."""
    return rho * lam / (6 * np.pi * h) * mac * 1e-6

def Em2mac(Em, lam=LAM, rho=RHOM, h=H):
    """MAC [m2/g] from E(m) under Rayleigh (RDG-FA) theory."""
    return 1e6 * 6*np.pi*h * Em / (rho * lam)

def mac2k(mac, lam=LAM, rho=RHOM, n=N, h=H):
    """k from MAC [m2/g] under Rayleigh (RDG-FA) theory."""
    Em = mac2Em(mac, lam, rho, h)
    return Em2k(np.atleast_1d(Em), n)

def k2mac(k, lam=LAM, rho=RHOM, n=N, h=H):
    """MAC [m2/g] from k under Rayleigh (RDG-FA) theory."""
    Em = k2Em(k, n)
    return Em2mac(Em, lam, rho, h)

def k_w2mac_aae(k, w, lam=LAM, rho=RHOM, n=N, h=H):
    """Convert (k, w) to (MAC, AAE) under Rayleigh theory (AAE = w + 1)."""
    aae = w + 1
    mac = k2mac(k, lam, rho, n, h)
    return mac, aae

def mac_aae2k_w(mac, aae, lam=LAM, rho=RHOM, n=N, h=H):
    """Convert (MAC, AAE) to (k, w) under Rayleigh theory (w = AAE - 1)."""
    w = aae - 1
    k = mac2k(mac, lam, rho, n, h)
    return k, w

def qabs2mac(qabs, d=300, rho=RHOM):
    """MAC [m2/g] from absorption efficiency for a sphere of diameter d [nm]."""
    return (6/4 / rho / d) * 1e6 * qabs

def aae2lamg(aae0=1, lam0=550):
    """Tauc gap wavelength [nm] implied by a local AAE at lam0."""
    return lam0 * (aae0 + 1) / (aae0 - 1)

def B2k(B, rho=None):
    """k from Tauc parameter B ([1/cm/eV], or [cm2/g/eV] if rho is given)."""
    if rho is not None:
        return HBARC / 2 * B**2 * rho/1000
    else:
        return HBARC / 2 * B**2

def k2B(k, rho=None):
    """Tauc parameter B from k ([1/cm/eV], or [cm2/g/eV] if rho is given)."""
    if rho is not None:
        return np.sqrt(k / HBARC * 2 / (rho/1000))
    else:
        return np.sqrt(k / HBARC * 2)


# Reference k for mature soot (MAC = 8 m2/g at 550 nm).
K0 = mac2k(8.0, lam=550, rho=RHOM, n=N)[0]


# ==== POWER LAW ================================================
def kw_power(lam, k0, w, lam0=LAM):
    """Power-law k(lam) = k0 * (lam / lam0)^(-w)."""
    return k0 * (lam / lam0) ** (-w)


# ==== TAUC / URBACH MODELS =====================================
def tauc(lam, k0=K0, lam_g=np.inf):
    """Standard Tauc model, k = k0 * (1 - lam / lam_g)^2 (zero beyond lam_g)."""
    lam = np.atleast_1d(lam)
    k = k0 * (1 - lam / lam_g) ** 2
    k[lam > lam_g] = 0
    return k

def urbach(lam, k0, lam_g, lam_u, lam_c):
    """Urbach (exponential) tail, matched to the Tauc model at lam_c."""
    ku = tauc(lam_c, k0, lam_g)
    return ku * (lam / lam_c) * np.exp(lam_u * (1/lam - 1/lam_c))

def lam_c_fun(lam_g, lam_u):
    """Tauc/Urbach crossover wavelength giving a continuous first log-derivative."""
    return 1/2 * (np.sqrt(lam_g**2 + 6 * lam_g * lam_u + lam_u**2) - (lam_g + lam_u))

def tauc_urbach(lam, k0, lam_g, lam_u, lam_c=None):
    """
    Tauc model with an Urbach tail beyond lam_c.
    If lam_c is not given, it is chosen for a continuous log-derivative.
    Returns (k, lam_c).
    """
    if lam_c is None:
        lam_c = lam_c_fun(lam_g, lam_u)

    lam_c = np.ones_like(lam) * lam_c  # handle dimension mismatch with lam
    lam = np.ones_like(lam_c) * lam

    k = tauc(lam, k0, lam_g)
    k[lam > lam_c] = urbach(lam, k0, lam_g, lam_u, lam_c)[lam > lam_c]
    return k, lam_c

def w_tauc(lam, lam_g):
    """Spectral dependence w for the standard Tauc model."""
    return 2 * lam / (lam_g - lam)

def w2k_tauc(w, k0=K0):
    """k from w along the standard Tauc curve."""
    return k0 * (2 / (w + 2)) ** 2

def k2w_tauc(k, k0=K0):
    """w from k along the standard Tauc curve."""
    return 2 * (np.sqrt(k0 / k) - 1)


# ==== LOGNORMAL TAUC MODEL =====================================
def Phi(z):
    """Complementary standard normal cdf, 1 - Φ(z) (via erfc for tail accuracy)."""
    return 0.5 * erfc(z / np.sqrt(2.0))

def logn_terms(lam_r_hat, sg):
    """Normal-tail terms and moment ratios shared by k_logn and w_logn."""
    s = np.log(sg)
    s2 = s**2

    # Term related to negative moment.
    m1 = np.exp(0.5 * s2)

    # Geometric-mean-normalized wavelength.
    lam_r = lam_r_hat / m1

    # Intermediate arguments (z-scores).
    with np.errstate(divide='ignore', invalid='ignore'):
        log_lam_r = np.log(lam_r)
    zeta0 = (log_lam_r) / s
    zeta1 = (log_lam_r + 1 * s2) / s
    zeta2 = (log_lam_r + 2 * s2) / s

    Phi0 = Phi(zeta0)
    R1 = Phi(zeta1) / Phi(zeta0)
    R2 = Phi(zeta2) / Phi(zeta0)

    return Phi0, R1, R2, m1, lam_r

def k_logn(lam_g_hat, sg=None, lam=LAM, k0=K0):
    """
    k for the lognormally dispersed Tauc model.
    If sg is None, uses the empirical relation sg = 1.25 * (lam_g_hat / 550)^(-1/4).
    """
    if sg is None:
        sg = 1.25 * (lam_g_hat / 550) ** (-1/4)

    lam_r_hat = lam / lam_g_hat
    Phi0, R1, R2, m1, lam_r = logn_terms(lam_r_hat, sg)

    k = k0 * Phi0 * (1.0 - 2.0 * R1 * lam_r_hat + m1**2 * R2 * (lam_r_hat ** 2))
    k[np.isnan(k)] = 0  # values far enough in the tail are effectively zero

    return k

def w_logn(lam_g_hat, sg=None, lam=LAM):
    """
    w = -d(ln k) / d(ln lam) for the lognormally dispersed Tauc model.
    If sg is None, uses the empirical relation sg = 1.25 * (lam_g_hat / 550)^(-1/4).
    """
    if sg is None:
        sg = 1.25 * (lam_g_hat / 550) ** (-1/4)

    lam_r_hat = lam / lam_g_hat
    Phi0, R1, R2, m1, lam_r = logn_terms(lam_r_hat, sg)

    numerator = R1 - m1**2 * R2 * lam_r_hat
    denominator = 1.0 - 2.0 * R1 * lam_r_hat + m1**2 * R2 * (lam_r_hat ** 2)

    with np.errstate(divide='ignore', invalid='ignore'):
        w = 2 * lam_r_hat * numerator / denominator
    w[denominator == 0] = 0

    return w

def solver_lam(target, model, max_iter=50, z_low=-10.0, z_high=10.0):
    """Vectorized log-space bisection solving model(x) = target for x (e.g., lam / lam_g_hat)."""
    z_low = np.full_like(target, z_low)
    z_high = np.full_like(target, z_high)

    def evaluate_model(z):
        return model(np.exp(z))

    f_low = evaluate_model(z_low) - target

    for _ in range(max_iter):
        z_mid = 0.5 * (z_low + z_high)
        f_mid = evaluate_model(z_mid) - target

        # Keep the half-interval containing the sign change.
        same_sign = np.sign(f_mid) == np.sign(f_low)
        z_low = np.where(same_sign, z_mid, z_low)
        f_low = np.where(same_sign, f_mid, f_low)
        z_high = np.where(same_sign, z_high, z_mid)

    z_sol = 0.5 * (z_low + z_high)
    return np.exp(z_sol)

def k2lamg_logn(k_target, sg, lam, k0=K0):
    """
    Solve for lam_g_hat given k (lognormal Tauc model).
    k_target, sg and lam are broadcast together; returns inf where k >= k0.
    """
    k_target, sg, lam = np.broadcast_arrays(np.asarray(k_target, dtype=float),
                                            np.asarray(sg, dtype=float),
                                            np.asarray(lam, dtype=float))
    mask = k_target < k0
    lam_hat = np.full(k_target.shape, np.inf, dtype=float)

    if np.any(mask):
        sg_m = sg[mask]
        lam_r_hat = solver_lam(k_target[mask], lambda lam_r_hat: k_logn(1, sg_m, lam_r_hat, k0=k0))
        lam_hat[mask] = lam[mask] / lam_r_hat

    return lam_hat

def w2lamg_logn(w_target, sg, lam):
    """Solve for lam_g_hat given w (lognormal Tauc model)."""
    w = w_target.copy()
    lam_r_hat = solver_lam(w, lambda lam_r_hat: w_logn(1, sg, lam_r_hat))
    return lam / lam_r_hat

def k2sg_logn(k_target, lam_r_hat, k0=K0):
    """Solve for sg given k and lam_r_hat = lam / lam_g_hat (lognormal Tauc model)."""
    k = k_target.copy()
    return solver_lam(k, lambda sg: k_logn(1, sg, lam_r_hat, k0=k0), z_low=0)

def k2w_logn(k, sg, lam, k0=K0):
    """w from k at fixed sg (lognormal Tauc model)."""
    lam_g_hat = k2lamg_logn(k, sg, lam, k0=k0)
    return w_logn(lam_g_hat, sg, lam)

def w2k_logn(w, sg, lam, k0=K0):
    """k from w at fixed sg (lognormal Tauc model)."""
    lam_g_hat = w2lamg_logn(w, sg, lam)
    return k_logn(lam_g_hat, sg, lam, k0=k0)

def kw2lamg_sg_logn(k, w, lam, k0=K0, sg_low=1.0 + 1e-6, sg_high=20.0,
                    max_iter=60, tol=1e-10):
    """
    Solve k = k_logn(lam_g_hat, sg, lam) and w = w_logn(lam_g_hat, sg, lam)
    for (lam_g_hat, sg).

    k, w and lam may be scalars or arrays of any shape (e.g. 2-d meshgrids);
    they are broadcast together and the outputs have the broadcast shape.

    No closed form exists (Gaussian tail integrals), so use a nested solve:
      inner: for a trial sg, lam_g_hat(sg) is fixed by k (k2lamg_logn)
      outer: bisection on log(sg) so that w_logn(lam_g_hat(sg), sg) = w
    At fixed k, w decreases monotonically with sg, so the root is unique.

    Only entries that can have a solution are carried through the iterations,
    so cost scales with the number of valid points.

    Returns (lam_g_hat, sg); NaN where (k, w) lies outside the model's range.
    """
    k, w, lam = np.broadcast_arrays(*(np.atleast_1d(np.asarray(x, dtype=float))
                                      for x in (k, w, lam)))
    shape = k.shape
    k, w, lam = k.ravel(), w.ravel(), lam.ravel()

    lam_g = np.full(k.shape, np.nan)
    sg = np.full(k.shape, np.nan)

    def w_of_sg(k_, lam_, sg_):
        return w_logn(k2lamg_logn(k_, sg_, lam_, k0=k0), sg_, lam_)

    # Entries with a possible solution.
    idx = np.flatnonzero(np.isfinite(k) & np.isfinite(w) & (k > 0) & (k < k0))
    if idx.size:
        kv, wv, lv = k[idx], w[idx], lam[idx]

        # Keep entries whose target w is bracketed by the sg bounds (w decreasing in sg).
        w_lo = w_of_sg(kv, lv, np.full(kv.shape, sg_low))
        w_hi = w_of_sg(kv, lv, np.full(kv.shape, sg_high))
        keep = (w_lo >= wv) & (w_hi <= wv)
        idx, kv, wv, lv = idx[keep], kv[keep], wv[keep], lv[keep]

    if idx.size:
        # Bisection in log(sg) for numerical uniformity.
        lo = np.full(kv.shape, np.log(sg_low))
        hi = np.full(kv.shape, np.log(sg_high))
        for _ in range(max_iter):
            mid = 0.5 * (lo + hi)
            too_high = w_of_sg(kv, lv, np.exp(mid)) > wv  # w too large -> need larger sg
            lo = np.where(too_high, mid, lo)
            hi = np.where(too_high, hi, mid)
            if np.all(hi - lo < tol):
                break

        sg_v = np.exp(0.5 * (lo + hi))
        sg[idx] = sg_v
        lam_g[idx] = k2lamg_logn(kv, sg_v, lv, k0=k0)

    return lam_g.reshape(shape), sg.reshape(shape)

def taucplot_logn(E, Eg_bar, sg, k0=K0):
    """
    Tauc-plot ordinate (alpha * E)^(1/2) for the lognormal Tauc model.

    E : photon energy [eV]; Eg_bar : mean band gap [eV];
    sg : geometric standard deviation; k0 : absorption constant.
    """
    E = np.asarray(E, dtype=float)

    lam_g_hat = E2lam(Eg_bar)
    lam = E2lam(E)

    k = k_logn(lam_g_hat, sg, lam, k0=k0)
    alp = 4 * np.pi / (lam) * k

    return np.sqrt(alp * E)


# ==== BrC/BC MIXTURES ==========================================
def k_mix(lam_g, f_brC, lam, k0=K0):
    """k for a mixture: (1 - f_brC) flat BC plus f_brC Tauc BrC with gap lam_g."""
    return k0 * (1 - f_brC + f_brC * (1 - lam / lam_g)**2)

def k2w_mix(k, f_brC, k0=K0):
    """w from k for the BrC/BC mixture model."""
    K = k / k0
    term = K - 1.0 + f_brC
    term = np.maximum(term, 0.0)  # guard against negative values

    return (2.0 / K) * (np.sqrt(f_brC * term) - term)

def w2k_mix(w, f_brC, k0=K0, branch="plus"):
    """k from w for the BrC/BC mixture model (choose root via branch)."""
    w_plus_2 = w + 2.0

    discriminant = f_brC * (f_brC - w * w_plus_2 * (1.0 - f_brC))
    discriminant = np.maximum(discriminant, 0.0)

    sqrt_disc = np.sqrt(discriminant) if branch == "plus" else -np.sqrt(discriminant)

    numerator = (w_plus_2 * (1.0 - f_brC)) + f_brC + sqrt_disc
    K = 2.0 * numerator / (w_plus_2**2)

    return k0 * K

def k2lamg_mix(k, f_brC, lam, k0=K0):
    """Gap wavelength lam_g from k for the BrC/BC mixture model."""
    K = k / k0
    term = (K - 1.0 + f_brC) / f_brC
    term = np.maximum(term, 0.0)  # guard against negative values

    return lam / (1.0 - np.sqrt(term))

def w2lamg_mix(w, f_brC, lam, branch="plus"):
    """Gap wavelength lam_g from w for the BrC/BC mixture model (choose root via branch)."""
    w_plus_2 = w + 2.0
    w_plus_1 = w + 1.0

    discriminant = (w_plus_1 ** 2) - (w * w_plus_2 / f_brC)
    discriminant = np.maximum(discriminant, 0.0)

    sqrt_disc = np.sqrt(discriminant) if branch == "plus" else -np.sqrt(discriminant)

    return lam * w_plus_2 / (w_plus_1 + sqrt_disc)


# ==== MIE THEORY (requires PyMieScatt) =========================
qabs_fun = np.vectorize(lambda m, lam, d: ps.MieQ(m, lam, d, asCrossSection=False)[2])

def mie_mac(lam, d, k, n=N, rho=RHOM):
    """MAC [m2/g] of a sphere of diameter d [nm] from Mie theory."""
    if ps is None:
        raise ImportError('mie_* functions require PyMieScatt (pip install PyMieScatt).')
    m = np.atleast_1d(n) + np.atleast_1d(k) * 1j
    qabs = qabs_fun(m, lam=lam, d=d)
    return qabs2mac(qabs, d=d, rho=rho)

def mie_k(lam, d, k, n=N, rho=RHOM):
    """Apparent (Rayleigh-equivalent) k implied by the Mie MAC of a sphere."""
    return mac2k(mie_mac(lam, d, k, n=n, rho=rho), lam=lam, rho=rho, n=n)

def mie_mac_tauc(lam_g, lam, d, n=N, rho=RHOM, **kwargs):
    """Mie MAC [m2/g] of a sphere with k from the standard Tauc model."""
    k = tauc(lam, lam_g=lam_g, **kwargs)
    return mie_mac(lam, d=d, k=k, n=n, rho=rho)

def mie_mac_logn(lam_g_hat, sg, lam, d, n=N, rho=RHOM, k0=K0):
    """Mie MAC [m2/g] of a sphere with k from the lognormal Tauc model."""
    k = k_logn(lam_g_hat, sg, lam, k0=k0)
    return mie_mac(lam, d=d, k=k, n=n, rho=rho)


# ==== PLOTTING =================================================
def add_saleh_boxes(as_mac_aae=False, colors="bright", w_offset=0, alpha=0.8, lam=LAM):
    """
    Add the Saleh (2020) BrC classes (VW, W, M, S) as boxes to the current axes.
    If as_mac_aae, boxes are drawn in MAC [m2/g] at lam and AAE instead of k and w.
    """
    names = ['VW', 'W', 'M', 'S']
    if colors == "bright":
        colors = ['#F6B18B', '#E03143', '#6E1F57', '#03051A']
    else:  # Saleh colors
        colors = ['#FBF4B7', '#F5C174', '#EE9817', '#975D07']

    box_edges = np.array([[1e-4, 9], [1e-3, 6], [1e-2, 4], [1e-1, 1.5], [10**(-0.5), 0.5]])
    box_edges[:, 1] = box_edges[:, 1] + w_offset  # add offset, e.g., +2 for some plots

    if as_mac_aae:  # convert boxes to MAC and AAE
        box_edges[:, 1] = box_edges[:, 1] + 1  # w to AAE
        box_edges[:, 0] = k2mac(box_edges[:, 0], lam=550, h=1., n=1.6, rho=1200)  # rho=1200 ~ MAC in Saleh table
        box_edges[:, 0] = box_edges[:, 0] * (550/lam) ** box_edges[:, 1]  # switch wavelengths 550 -> lam

    for ii, edge in enumerate(box_edges):
        if ii == len(box_edges)-1: continue
        if ii == 1: edge[1] = edge[1] + 1
        square = patches.Rectangle(
            (edge[0], edge[1]),
            width=box_edges[ii+1][0]-edge[0],
            height=box_edges[ii+1][1]-edge[1],
            facecolor=colors[ii],
            alpha=alpha,
            zorder=0,  # place behind data
            label=f'{names[ii]}-BrC'
        )
        plt.gca().add_patch(square)
