import numpy as np
import matplotlib.pyplot as plt

from scipy.optimize import brentq, newton, minimize_scalar
from scipy.special import erf, erfc, owens_t, gammaincc, gamma
from scipy.stats import norm

try:
    import PyMieScatt as ps
except:
    print('PyMieScatt could not be loaded!')

h = 6.62607015e-34
c = 2.99792458e8
e = 1.602176634e-19
HBARC = h * c / (2*np.pi) / e * 1e2  # Planck's constant * speed of light in [eV cm]

RHOM = 1800
LAM = 550
N = 1.6
H = 1.1  # MAC/absorption RGD-FA correction
# NOTE: K0 is defined below after mac2k based on a MAC = 8. 


def lam2E(lam):
    """
    Convert wavelength in nm to energy in eV.
    """
    return h * c / e / (lam * 1e-9)

def E2lam(E):
    """
    Convert energy in eV to wavelength in nm.
    """
    return 1e9 * h * c / e / E


def k_w2mac_aae(k, w, lam=LAM, rho=RHOM, n=N, h=H):
    """
    Converts imaginary refractive index k and its power-law dependence w 
    to MAC and AAE based on Rayleigh Theory.
    """
    aae = w + 1
    mac = k2mac(k, lam, rho, n, h)
    return mac, aae

def mac_aae2k_w(mac, aae, lam=LAM, rho=RHOM, n=N, h=H):
    w = aae - 1
    k = mac2k(mac, lam, rho, n, h)
    return k, w


def qabs2mac(qabs, d=300, rho=RHOM):
    return (6/4 / rho / d) * 1e6 * qabs


def zeta(n, k):
    return 9 * n / ((n**2 - k**2 + 2)**2 + 4 * n**2 * k**2)

def Em(n, k):
    """Absorption function from refractive index."""
    Em = k * zeta(n, k) * (2/3)
    return Em
    
def aae2lamg(aae0=1, lam0=550):
    return lam0 * (aae0 + 1) / (aae0 - 1)

def zeta_prime(n, k):
    return -(4 * k**2 * (-2 + k**2 + n**2)) / (k**4 + 2 * k**2 * (-2 + n**2) + (2 + n**2)**2)

# def Em2k(Em_vec, n=N):
#     """
#     Computes the imaginary refractive index (k) given the 
#     real refractive index (n) and the absorption function E(m).
#     """
#     def objective(k, n, target_Em):
#         return Em(n, k) - target_Em

#     k_results = []
    
#     # Iterate through each pair of n and E(m)
#     for target_Em in Em_vec:
#         try:
#             # We search for k between 0 and 2 (typical range for soot)
#             # brentq requires a sign change between the bounds
#             k_sol = brentq(objective, 1e-9, 2.0, args=(n, target_Em))
#             k_results.append(k_sol)
#         except ValueError:
#             # Returns NaN if E(m) is physically impossible for that n
#             k_results.append(np.nan)
        
#         return np.array(k_results)


def B2k(B, rho=None):
    if rho is not None:
        return HBARC / 2 * B**2 * rho/1000  # input is [cm2 / g / eV]
    else:
        return HBARC / 2 * B**2  # input is [1 / cm / eV]

def k2B(k, rho=None):
    if rho is not None:
        return np.sqrt(k / HBARC * 2 / (rho/1000))  # density normalized [cm2 / g / eV]
    else:
        return np.sqrt(k / HBARC * 2)  # [1 / cm / eV]

def Em2k(Em_vec, n=N):
    """
    Vectorized computation of the imaginary refractive index (k)
    using scipy.optimize.newton.
    """
    # Ensure inputs are numpy arrays
    Em_vec = np.atleast_1d(Em_vec)
    
    # Define the objective function for arrays
    def objective(k, n, target_Em):
        return Em(n, k) - target_Em

    # Filter for values that are above/below peak Em, beyond which a second algorithm is needed. 
    kmax = minimize_scalar(lambda x: -Em(n, x))['x']
    Em_split = Em(n, kmax)
    filter = Em_vec < Em_split

    # Set an initial guess array of the same shape (e.g., 0.5 for soot)
    x0 = np.full_like(Em_vec[filter], Em_split / 3, dtype=float)

    # Newton's method natively vectorizes if x0 and args are arrays
    x1 = np.nan * np.ones_like(Em_vec)
    if np.any(filter):
        x1[filter] = newton(objective, x0, args=(n, Em_vec[filter]), tol=1e-6, maxiter=100)
        
    return x1
    
def k2Em(k, n=N):
    """Simple bridge function to complete "2" functions."""
    return Em(n, k)

def mac2Em(mac, lam=LAM, rho=RHOM, h=H):
    return rho * lam / (6 * np.pi * h) * mac * 1e-6

def mac2k(mac, lam=LAM, rho=RHOM, n=N, h=H):
    Em = mac2Em(mac, lam, rho, h)
    return Em2k(np.atleast_1d(Em), n)

def Em2mac(Em, lam=LAM, rho=RHOM, h=H):
    return 1e6 * 6*np.pi*h * Em / (rho * lam)

def k2mac(k, lam=LAM, rho=RHOM, n=N, h=H):
    Em = k2Em(k, n)
    return Em2mac(Em, lam, rho, h)

# If no k0, compute from mac0 either =8 or given.
K0 = mac2k(8.0, lam=550, rho=RHOM, n=N)[0]

def tauc(lam, k0=K0, lam_g=np.inf):
    lam = np.atleast_1d(lam)
    k = k0 * (1 - lam / lam_g) ** 2
    k[lam > lam_g] = 0
    return k

def urbach(lam, k0, lam_g, lam_u, lam_c):
    ku = tauc(lam_c, k0, lam_g)
    return ku * (lam / lam_c) * np.exp(lam_u * (1/lam - 1/lam_c))

def tauc_urbach(lam, k0, lam_g, lam_u, lam_c=None):
    # If lam_c is not provided:
    # compute it from lam_g and lam_u so the log-derivative is continuous.
    if lam_c is None:
        lam_c = lam_c_fun(lam_g, lam_u)

    lam_c = np.ones_like(lam) * lam_c  # to handle potential dimension mismatch with lam
    lam = np.ones_like(lam_c) * lam

    # Get Tauc and Urbach and combine.=
    k = tauc(lam, k0, lam_g)
    k[lam > lam_c] = urbach(lam, k0, lam_g, lam_u, lam_c)[lam > lam_c]
    return k, lam_c

def w_tauc(lam, lam_g):
    return 2 * lam / (lam_g - lam)

def tauc_k_w(w, k0=K0):
    return k0 * (2 / (w + 2)) ** 2

def w2k_tauc(w, k0=K0):
    """
    NOTE: Duplicate of above. Above will be deprecated. 
    """
    return k0 * (2 / (w + 2)) ** 2

def k2w_tauc(k, k0=K0):
    return 2 * (np.sqrt(k0 / k) - 1)

def lam_c_fun(lam_g, lam_u):
    """The Tauc/Urbach crossover wavelength such that the first log-derivative is continuous."""
    # return (np.sqrt(lam_u ** 2 + 8 * lam_u * lam_g) - lam_u) / 4
    return 1/2 * (np.sqrt(lam_g**2 + 6 * lam_g * lam_u + lam_u**2) - (lam_g + lam_u))

def kw_power(lam, k0, w, lam0=LAM):
    return k0 * (lam / lam0) ** (-w)


qabs_fun = np.vectorize(lambda m, lam, d: ps.MieQ(m, lam, d, asCrossSection=False)[2])

def mie_mac(lam, d, k, n=N, rho=RHOM):
    m = np.atleast_1d(n) + np.atleast_1d(k) * 1j
    qabs = qabs_fun(m, lam=lam, d=d)
    mac = qabs2mac(qabs, d=d, rho=rho)
    return mac

def mie_k(lam, d, k, n=N, rho=RHOM):
    return mac2k(mie_mac(lam, d, k, n=n, rho=rho), lam=lam, rho=rho, n=n)

def mie_mac_tauc(lam_g, lam, d, n=N, rho=RHOM, **kwargs):
    k = tauc(lam, lam_g=lam_g, **kwargs)
    return mie_mac(lam, d=d, k=k, n=n, rho=rho)


def Phi(z):
    """
    Complementary standard normal cdf, 1 - Φ(z).
    Uses erfc for superior numerical precision with extreme inputs.
    """
    return 0.5 * erfc(z / np.sqrt(2.0))

def phi(z):
    """Standard normal pdf."""
    return np.exp(-0.5 * z**2) / np.sqrt(2.0 * np.pi)

def logn_terms(lam_r_hat, sg):
    # Handle GSD.
    s = np.log(sg)
    s2 = s**2

    # Term related to negative moment.
    m1 = np.exp(0.5 * s2)

    # Get geometric mean.
    lam_r = lam_r_hat / m1
    
    # Form intermediate arguments (z-scores)
    with np.errstate(divide='ignore', invalid='ignore'):
        log_lam_r = np.log(lam_r)
    zeta0 = (log_lam_r) / s
    zeta1 = (log_lam_r + 1 * s2) / s
    zeta2 = (log_lam_r + 2 * s2) / s

    # Caclulate outputs.
    Phi0 = Phi(zeta0)
    R1 = Phi(zeta1) / Phi(zeta0)
    R2 = Phi(zeta2) / Phi(zeta0)

    return Phi0, R1, R2, m1, lam_r

def logn_tauc(*args, **kwargs):
    return k_logn(*args, **kwargs)

def k_logn(lam_g_hat, sg=None, lam=LAM, k0=K0):
    """
    Evaluated overdispersed lognormal Tauc model.
    """
    if sg is None:
        sg = 1.25 * (lam_g_hat / 550) ** (-1/4)

    lam_r_hat = lam / lam_g_hat
    Phi0, R1, R2, m1, lam_r = logn_terms(lam_r_hat, sg)

    # Total combined integral value
    k = k0 * Phi0 * (1.0 - 2.0 * R1 * lam_r_hat + m1**2 * R2 * (lam_r_hat ** 2))
    k[np.isnan(k)] = 0  # zero values that are sufficiently far in the tail to be effectively zero
    
    return k

def mie_mac_logn_tauc(lam_g_hat, sg, lam, d, n=N, rho=RHOM, k0=K0):
    k = k_logn(lam_g_hat, sg, lam, k0=k0)
    return mie_mac(lam, d=d, k=k, n=n, rho=rho)

def w_logn_tauc(*args, **kwargs):
    return w_logn(*args, **kwargs)

def w_logn(lam_g_hat, sg=None, lam=LAM):
    """
    Evaluates w = -d(ln k) / d(ln lam) for the logn_tauc system.
    """
    if sg is None:
        sg = 1.25 * (lam_g_hat / 550) ** (-1/4)
        
    lam_r_hat = lam / lam_g_hat
    Phi0, R1, R2, m1, lam_r = logn_terms(lam_r_hat, sg)

    # Numerator components
    numerator = R1 - m1**2 * R2 * lam_r_hat
    
    # Denominator components
    denominator = 1.0 - 2.0 * R1 * lam_r_hat + m1**2 * R2 * (lam_r_hat ** 2)
    
    # Return w = - d(ln k) / d(ln lam)
    with np.errstate(divide='ignore', invalid='ignore'):
        w = 2 * lam_r_hat * numerator / denominator
    w[denominator == 0] = 0
    
    return w

def solver_lam(target, model, max_iter=50, z_low=-10.0, z_high=10.0):
    """
    General solver for lam_r_hat using vectorized bisection method.
    """
    # Initialize search bounds in log-space: z = ln(lam_r_hat).
    z_low = np.full_like(target, z_low)
    z_high = np.full_like(target, z_high)

    # Helper to evaluate the model given z.
    def evaluate_model(z):
        return model(np.exp(z))

    # Compute initial residuals at the lower bound.
    f_low = evaluate_model(z_low) - target

    # Vectorized bisection loop.
    for _ in range(max_iter):
        z_mid = 0.5 * (z_low + z_high)
        f_mid = evaluate_model(z_mid) - target

        # Check signs to determine which half-interval to keep for each element.
        same_sign = np.sign(f_mid) == np.sign(f_low)
        z_low = np.where(same_sign, z_mid, z_low)
        f_low = np.where(same_sign, f_mid, f_low)
        z_high = np.where(same_sign, z_high, z_mid)

    # Final solution is the midpoint of the narrowed bounds.
    z_sol = 0.5 * (z_low + z_high)

    return np.exp(z_sol)  # w.g., lambda / hat_lambda_g

def k2lam_g_logn(k_target, sg, lam, k0=K0):
    """
    Vectorized solver for lam_g_hat from k.
    Accepts arrays of any shape; k_target, sg and lam are broadcast together.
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

def w2lam_g_logn(w_target, sg, lam):
    """
    Vectorized solver for lam_g_hat from w.
    """
    w = w_target.copy()
    model = lambda lam_r_hat: w_logn(1, sg, lam_r_hat)

    lam_r_hat = solver_lam(w, model)

    lam_hat = lam / lam_r_hat

    return lam_hat

def k2sg_logn(k_target, lam_r_hat, k0=K0):
    """
    Vectorized solver for lam_g_hat from k.
    """
    k = k_target.copy()
    sg = solver_lam(k, lambda sg: k_logn(1, sg, lam_r_hat, k0=k0), z_low=0)
    return sg


def k2w_logn(k, sg, lam, k0=K0):
    """
    Directly converts k values to w values by solving for the corresponding lam_g.
    """
    lam_g_hat = k2lam_g_logn(k, sg, lam, k0=k0)
    return w_logn(lam_g_hat, sg, lam)

def w2k_logn(w, sg, lam, k0=K0):
    """
    Directly converts w values to k values by solving for the corresponding lam_g.
    """
    lam_g_hat = w2lam_g_logn(w, sg, lam)
    return k_logn(lam_g_hat, sg, lam, k0=k0)

def taucplot_logn(E, Eg_bar, sg, k0=K0):
    """
    Calculates (k*E)^(1/2) for the modified logn Tauc model.
    
    Parameters:
    -----------
    E : float or np.ndarray
        Photon energy array (eV).
    Eg_bar : float
        Mean band gap energy (eV).
    k0 : float
        Absorption constant.
    sg : float
        Lognormal dispersion parameter (geometric standard deviation).
        
    Returns:
    --------
    np.ndarray
        The computed (k*E)^(1/2) values.
    """
    E = np.asarray(E, dtype=float)

    lam_g_hat = E2lam(Eg_bar)
    lam = E2lam(E)

    k = logn_tauc(lam_g_hat, sg, lam, k0=k0)
    alp = 4 * np.pi / (lam) * k
    
    return np.sqrt(alp * E)

def kw2lamg_sg_logn(k, w, lam, k0=K0, sg_low=1.0 + 1e-6, sg_high=20.0,
                     max_iter=60, tol=1e-10):
    """
    Solve k = k_logn(lam_g_hat, sg, lam) and w = w_logn(lam_g_hat, sg, lam)
    for (lam_g_hat, sg).

    k, w and lam may be scalars or arrays of any shape (e.g. 2-d meshgrids);
    they are broadcast together and the outputs have the broadcast shape.

    No closed form exists (Gaussian tail integrals), so use a nested solve:
      inner: for a trial sg, lam_g_hat(sg) is fixed by k (k2lam_g_logn)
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
        return w_logn(k2lam_g_logn(k_, sg_, lam_, k0=k0), sg_, lam_)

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
        lam_g[idx] = k2lam_g_logn(kv, sg_v, lv, k0=k0)

    return lam_g.reshape(shape), sg.reshape(shape)


# ==== PROBIT CUTOFF ===========================
def probit_sigmoid(lam_g, lam_tr=400, alpha=5):
    """Underlying probit weight S(lam_g) = Φ_cdf[alpha * ln(lam_g / lam_tr)]."""
    return Phi(-alpha * np.log(lam_g / lam_tr))

def Phi2(h, k, rho):
    """
    Upper-tail bivariate standard normal cdf, P(X >= h, Y >= k) for Corr(X, Y) = rho.
    Evaluated via Owen's T-function for full NumPy broadcasting and tail accuracy.
    Note: Phi2(h, k, rho) = Φ_2(-h, -k; rho) in standard lower-tail notation.
    """
    h, k, rho = np.broadcast_arrays(np.asarray(h, dtype=float),
                                    np.asarray(k, dtype=float),
                                    np.asarray(rho, dtype=float))

    # Handle degenerate limits cleanly
    with np.errstate(divide='ignore', invalid='ignore'):
        denom = np.sqrt(1.0 - rho**2)
        ah = (k - rho * h) / (h * denom)
        ak = (h - rho * k) / (k * denom)

    # Quadrant sign correction for Owen's T identity
    delta = np.where((h * k > 0) | ((h * k == 0) & ((h + k) >= 0)), 0.0, 0.5)

    # At h == 0 or k == 0, T(0, inf) = 1/4, so the T term vanishes cleanly
    Th = np.where(h == 0.0, 0.0, owens_t(h, ah))
    Tk = np.where(k == 0.0, 0.0, owens_t(k, ak))

    res = 0.5 * (Phi(h) + Phi(k)) - Th - Tk - delta

    # Enforce exact boundary limits for +/- inf inputs
    res = np.where(np.isposinf(h) | np.isposinf(k), 0.0, res)
    res = np.where(np.isneginf(h), Phi(k), res)
    res = np.where(np.isneginf(k), Phi(h), res)
    return np.clip(res, 0.0, 1.0)

def logn_probit_terms(lam_r_hat, lam_tr_r_hat, sg, alpha):
    """
    Compute bivariate normal terms and moment ratios for the probit-weighted
    overdispersed lognormal Tauc model.
    """
    # Handle GSD.
    s = np.log(sg)
    s2 = s**2

    # Term related to negative moment.
    m1 = np.exp(0.5 * s2)

    # Get geometric-mean-normalized wavelengths.
    lam_r = lam_r_hat / m1
    lam_tr_r = lam_tr_r_hat / m1

    # Probit slope in standardized z-space and bivariate correlation.
    m = alpha * s
    norm_factor = np.sqrt(1.0 + m**2)
    rho = m / norm_factor

    # Form intermediate arguments (z-scores for lower bound and probit threshold).
    with np.errstate(divide='ignore', invalid='ignore'):
        log_lam_r = np.log(lam_r)
        log_lam_tr_r = np.log(lam_tr_r)

    zeta0 = log_lam_r / s
    zeta1 = (log_lam_r + 1.0 * s2) / s
    zeta2 = (log_lam_r + 2.0 * s2) / s

    eta0 = (alpha * log_lam_tr_r) / norm_factor
    eta1 = (alpha * (log_lam_tr_r + 1.0 * s2)) / norm_factor
    eta2 = (alpha * (log_lam_tr_r + 2.0 * s2)) / norm_factor

    # Calculate bivariate outputs (upper-tail Phi2(zeta, eta, rho) == Φ_2(-zeta, -eta; rho)).
    Phi0 = Phi2(zeta0, eta0, rho)
    with np.errstate(divide='ignore', invalid='ignore'):
        R1 = Phi2(zeta1, eta1, rho) / Phi0
        R2 = Phi2(zeta2, eta2, rho) / Phi0

    return Phi0, R1, R2, m1, lam_r

def logn_probit_tauc(*args, **kwargs):
    return k_logn_probit(*args, **kwargs)

def k_logn_probit(lam_g_hat, sg, lam, lam_tr=400, alpha=5, k0=K0):
    """
    Evaluated overdispersed lognormal Tauc model with a probit sigmoid
    cutoff centered at lam_tr with steepness alpha in ln(lam_g).
    """
    lam_r_hat = lam / lam_g_hat
    lam_tr_r_hat = lam_tr / lam_g_hat
    Phi0, R1, R2, m1, lam_r = logn_probit_terms(lam_r_hat, lam_tr_r_hat, sg, alpha)

    # Total combined integral value (identical algebraic structure to k_logn)
    k = k0 * Phi0 * (1.0 - 2.0 * R1 * lam_r_hat + m1**2 * R2 * (lam_r_hat**2))
    k = np.where(np.isnan(k), 0.0, k)  # zero values sufficiently far in the tail

    return k

def _dPhi2_dlnlam(zeta, eta, s, rho):
    """Derivative of upper-tail Phi2(zeta, eta, rho) with respect to ln(lam)."""
    cond_scale = np.sqrt(1.0 - rho**2)
    return -(phi(zeta) / s) * Phi((eta - rho * zeta) / cond_scale)

def w_logn_probit(lam_g_hat, sg, lam, lam_tr=400, alpha=5):
    """Evaluate w = -d(ln k)/d(ln lam) for the probit-weighted lognormal Tauc model."""
    s = np.log(sg)
    s2 = s**2
    m1 = np.exp(0.5 * s2)
    m = alpha * s
    norm_factor = np.sqrt(1.0 + m**2)
    rho = m / norm_factor

    x = lam / lam_g_hat
    lam_r = x / m1
    lam_tr_r = (lam_tr / lam_g_hat) / m1

    with np.errstate(divide='ignore', invalid='ignore'):
        log_lam_r = np.log(lam_r)
        log_lam_tr_r = np.log(lam_tr_r)

    zeta0 = log_lam_r / s
    zeta1 = (log_lam_r + s2) / s
    zeta2 = (log_lam_r + 2.0 * s2) / s

    eta0 = (alpha * log_lam_tr_r) / norm_factor
    eta1 = (alpha * (log_lam_tr_r + s2)) / norm_factor
    eta2 = (alpha * (log_lam_tr_r + 2.0 * s2)) / norm_factor

    P0 = Phi2(zeta0, eta0, rho)
    P1 = Phi2(zeta1, eta1, rho)
    P2 = Phi2(zeta2, eta2, rho)

    dP0 = _dPhi2_dlnlam(zeta0, eta0, s, rho)
    dP1 = _dPhi2_dlnlam(zeta1, eta1, s, rho)
    dP2 = _dPhi2_dlnlam(zeta2, eta2, s, rho)

    F = P0 - 2.0 * x * P1 + (m1**2) * (x**2) * P2
    dF = dP0 - 2.0 * x * (P1 + dP1) + (m1**2) * (x**2) * (2.0 * P2 + dP2)

    with np.errstate(divide='ignore', invalid='ignore'):
        w = -dF / F
    return np.where(np.isnan(w), 0.0, w)


# ==== MIXTURES ===========================
def k_mix(lam_g, f_brC, lam, k0=K0):
    return k0 * (1 - f_brC + f_brC * (1 - lam / lam_g)**2)

def k2w_mix(k, f_brC, k0=K0):
    K = k / k0
    term = K - 1.0 + f_brC
    term = np.maximum(term, 0.0)  # Guard against negative values

    w = (2.0 / K) * (np.sqrt(f_brC * term) - term)
    return w

def w2k_mix(w, f_brC, k0=K0, branch="plus"):
    w_plus_2 = w + 2.0

    discriminant = f_brC * (f_brC - w * w_plus_2 * (1.0 - f_brC))
    discriminant = np.maximum(discriminant, 0.0)

    sqrt_disc = np.sqrt(discriminant) if branch == "plus" else -np.sqrt(discriminant)

    numerator = (w_plus_2 * (1.0 - f_brC)) + f_brC + sqrt_disc
    K = 2.0 * numerator / (w_plus_2**2)

    return k0 * K

def k2lam_g_mix(k, f_brC, lam, k0=K0):
    """Compute critical wavelength (lambda_g) from absorption coefficient (k_lambda)."""
    K = k / k0
    term = (K - 1.0 + f_brC) / f_brC
    term = np.maximum(term, 0.0)  # Guard against negative values

    # lambda_g = lambda / (1 - sqrt(...))
    denom = 1.0 - np.sqrt(term)
    return lam / denom

def w2lam_g_mix(w, f_brC, lam, branch="plus"):
    w_plus_2 = w + 2.0
    w_plus_1 = w + 1.0

    discriminant = (w_plus_1 ** 2) - (w * w_plus_2 / f_brC)
    discriminant = np.maximum(discriminant, 0.0)

    if branch == "plus":
        sqrt_disc = np.sqrt(discriminant)
    else:
        sqrt_disc = -np.sqrt(discriminant)

    denom = w_plus_1 + sqrt_disc
    return lam * w_plus_2 / denom



def weibull_params(median, gsd):
    """
    Computes exact Weibull shape (k) and scale (lambda) from median and GSD.
    
    Parameters
    ----------
    median : float
        Median of the distribution (m).
    gsd : float
        Geometric standard deviation (sigma_g > 1).
    """
    ln_gsd = np.log(gsd)
    
    # Exact analytical expression for shape parameter k
    # k = np.pi / (np.sqrt(6.0) * ln_gsd)  # precise lognormal comparison
    k = 0.89 / ln_gsd # best approx. for upper tail
    kinv = ln_gsd / 0.89
    
    # Scale parameter lambda
    lmbda = median / (np.log(2.0)**(kinv))
    
    return k, kinv, lmbda

def weibull_tauc(lam_g, sg, lam, k0=K0):
    """
    Evaluates I = integral_l^infty (1 - l/x)^2 * WeibullPDF(x) dx
    given the median and GSD of the Weibull distribution.
    """
    k, kinv, lmbda = weibull_params(lam_g, sg)
    
    z = lam / lmbda
    t0 = z**k

    s1 = 1.0 - 1.0 * kinv
    s2 = 1.0 - 2.0 * kinv

    gamma1 = gammaincc(s1, t0) * gamma(s1)
    gamma2 = gammaincc(s2, t0) * gamma(s2)

    return k0 * (np.exp(-t0) - 2.0 * z * gamma1 + (z**2) * gamma2)

def w_weibull_tauc(lam_g, sg, lam):
    """
    Evaluates S = d ln I / d ln l given the median and GSD
    of the Weibull distribution.
    """
    k, kinv, lmbda = weibull_params(lam_g, sg)

    z = lam / lmbda
    t0 = z**k

    s1 = 1.0 - 1.0 * kinv
    s2 = 1.0 - 2.0 * kinv

    gamma1 = gammaincc(s1, t0) * gamma(s1)
    gamma2 = gammaincc(s2, t0) * gamma(s2)

    numerator = 2.0 * z * gamma1 - 2.0 * (z**2) * gamma2
    denominator = np.exp(-t0) - 2.0 * z * gamma1 + (z**2) * gamma2

    return numerator / denominator


def gamma_params(mode, gsd):
    """
    Calculates Gamma parameters (alpha, theta) from Mode (x_m) and GSD (sigma_g).
    """
    ln_gsd = np.log(gsd)
    rel_var = np.exp(ln_gsd**2) - 1.0  # 1 / alpha
    
    alpha = 1.0 / rel_var
    
    if alpha <= 1.0:
        raise ValueError("GSD is too large (GSD >= 2.028); mode of Gamma distribution is at 0.")
        
    theta = mode / (alpha - 1.0)
    
    return alpha, theta

def gamma_tauc(lam_g, sg, lam, k0=K0):
    """
    Evaluates I = integral_l^infty (1 - g/x)^2 * GammaPDF(x; alpha, theta) dx
    """
    alpha, theta = gamma_params(lam_g, sg)
    z = lam / theta  # dimensionless variable
    
    # Q(s, z) = gammaincc(s, z)
    Q0 = gammaincc(alpha, z)
    
    # Upper incomplete gamma values: Gamma(s, z) = gammaincc(s, z) * gamma(s)
    Gamma1 = gammaincc(alpha - 1.0, z) * gamma(alpha - 1.0)
    Gamma2 = gammaincc(alpha - 2.0, z) * gamma(alpha - 2.0)
    
    term1 = Q0
    term2 = -2.0 * z * (Gamma1 / gamma(alpha))
    term3 = (z**2) * (Gamma2 / gamma(alpha))
    
    return k0 * (term1 + term2 + term3)


def get_nanochar_rho(T):
    """
    Calculates temperature-dependent density in kg/m3,
    based on the 2026 NRC nanochar manuscript.
    """
    a0 = 1356.0  # kg/m^3
    a1 = 1672.0  # kg/m^3
    b  = 0.007   # /°C
    c  = 3.25    # [-]

    rho_kg_m3 = a0 + (a1 - a0) * (0.5 + 0.5 * erf(b * T - c))

    return rho_kg_m3




def add_saleh_boxes(as_mac_aae=False, colors="bright", w_offset=0, alpha=0.8):
    """Add Saleh (2020) boxes to the current plot."""

    names = ['VW', 'W', 'M', 'S']
    if colors == "bright":
        colors = ['#F6B18B', '#E03143', '#6E1F57', '#03051A']
    else:  # Saleh colors
        colors = ['#FBF4B7', '#F5C174', '#EE9817', '#975D07']
    
    box_edges = np.array([[1e-4, 9], [1e-3, 6], [1e-2, 4], [1e-1, 1.5], [10**(-0.5), 0.5]])
    box_edges[:, 1] = box_edges[:, 1] + w_offset  # add offset, e.g., +2 for some plots

    if as_mac_aae:  # then convert boxes to MAC and AAE
        box_edges[:,1] = box_edges[:,1] + 1  # w to AAE
        box_edges[:,0] = tools.k2mac(box_edges[:,0], lam=550, h=1., n=1.6, rho=1200)  # k to MAC, rho=1200 ~ MAC in Saleh table
        box_edges[:,0] = box_edges[:,0] * (550/lam) ** box_edges[:,1]  # switch wavelengths 550 -> lam

    import matplotlib.patches as patches
    for ii, edge in enumerate(box_edges):
        if ii == len(box_edges)-1: continue
        if ii == 1: edge[1] = edge[1] + 1
        square = patches.Rectangle(
            (edge[0], edge[1]),
            width=box_edges[ii+1][0]-edge[0], # equal width and height make it a square
            height=box_edges[ii+1][1]-edge[1], 
            facecolor=colors[ii],
            alpha=alpha,
            zorder=0,  # place behind data
            label=f'{names[ii]}-BrC'
        )
        plt.gca().add_patch(square)


# --------------------- COLORMAP FUNCTIONS ----------------------
import matplotlib.cm as cm  # matplotlib
import seaborn as sns
def get_cmap(spec, n, usage=1):
    try:
        palette = sns.color_palette(spec, as_cmap=True)  # for seaborn
    except:
        try:
            import cmasher as cmr  # cmasher (only load if get this fas)
            palette = cm.get_cmap(spec)  # for cmasher
        except:
            try:
                palette = cm.get_cmap('cmr.' + spec)  # for standard matplotlib
            except:
                print('Colormap not found!')
                palette = None

    # Get colors for lines from colormap.
    c = np.linspace(0, 1, n)
    cmap = palette((c - np.min(c)) / (np.max(c) - np.min(c)) * usage)

    return palette, cmap

def plot_sweep(x, y, c=None, cmap='rocket', usage=0.9, **kwargs):
    """
    Sweep through a colormap when generating a line plot.
    usage : number between 0 and 1 that determines the amount of the colormap to use
    """

    # Get overlapping dimension (handles if data is transposed).
    dim = np.where(np.asarray(np.shape(y)) != len(x))[0][0]
    if dim == 0:
        y = y.T

    n = np.shape(y)[1]  # number of series
    cm = get_cmap(cmap)[0]  # get colormap

    # Get colors for lines from colormap.
    if c is None:
        c = np.linspace(0, 1, n)
    cm = cm((c - np.min(c)) / (np.max(c) - np.min(c)) * usage)

    # Finally, plot using loop.
    for ii in range(n):
        plt.plot(x, y[:,ii], color=cm[ii], label=str(c[ii]), **kwargs)