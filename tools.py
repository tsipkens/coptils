
import numpy as np
from scipy.optimize import brentq, newton, minimize_scalar
from scipy.special import erf, erfc
from scipy.special import gammaincc, gamma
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
    return -2 * lam / (lam_g - lam)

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

def k_logn(lam_g_hat, sg, lam, k0=K0):
    """
    Evaluated overdispersed lognormal Tauc model.
    """
    lam_r_hat = lam / lam_g_hat
    Phi0, R1, R2, m1, lam_r = logn_terms(lam_r_hat, sg)

    # Total combined integral value
    k = k0 * Phi0 * (1.0 - 2.0 * R1 * lam_r_hat + m1**2 * R2 * (lam_r_hat ** 2))
    k[np.isnan(k)] = 0  # zero values that are sufficiently far in the tail to be effectively zero
    
    return k

# def logn_tauc_with_a(lam_g, sg, lam, k0=K0, a=0):
#     """
#     Computes the analytical solution for the integral:
#         I = int_{l}^{infty} (1 - l/x)^2 * (1 - a/x) * NormalPDF(ln x, ln mu, ln sg) d(ln x)

#     a == -200*0.8 accounts for density drop where rho/1.8 = 1 - a / (1.8 * lam_g).
#     """
#     mu = lam_g
#     l = lam
#     ln_mu = np.log(mu)
#     ln_sg = np.log(sg)
#     ln_ratio = np.log(mu / l)

#     # Shifted log-normal moments: M_k = mu^k * exp(0.5 * k^2 * ln^2(sg))
#     M_neg1 = (1.0 / mu) * np.exp(0.5 * (ln_sg**2))
#     M_neg2 = (1.0 / (mu**2)) * np.exp(2.0 * (ln_sg**2))
#     M_neg3 = (1.0 / (mu**3)) * np.exp(4.5 * (ln_sg**2))

#     # Standard Normal CDF terms: Phi((ln(mu/l) + k*ln^2(sg)) / ln(sg))
#     phi_0    = norm.cdf(ln_ratio / ln_sg)
#     phi_neg1 = norm.cdf((ln_ratio - (ln_sg**2)) / ln_sg)
#     phi_neg2 = norm.cdf((ln_ratio - 2.0 * (ln_sg**2)) / ln_sg)
#     phi_neg3 = norm.cdf((ln_ratio - 3.0 * (ln_sg**2)) / ln_sg)

#     # Polynomial expansion components
#     term0    = 1.0 * phi_0
#     term_neg1 = -(a + 2.0 * l) * M_neg1 * phi_neg1
#     term_neg2 = l * (2.0 * a + l) * M_neg2 * phi_neg2
#     term_neg3 = -a * (l**2) * M_neg3 * phi_neg3

#     return k0 * (term0 + term_neg1 + term_neg2 + term_neg3)


def mie_mac_logn_tauc(lam_g_hat, sg, lam, d, n=N, rho=RHOM, k0=K0):
    k = k_logn(lam_g_hat, sg, lam, k0=k0)
    return mie_mac(lam, d=d, k=k, n=n, rho=rho)

# def w_logn_tauc(lam_g, sg, lam):
#     """
#     Evaluates d(ln k) / d(ln lam) for the logn_tauc system.
#     """
#     lam_r = lam / lam_g
#     zeta0, zeta1, zeta2, m1 = logn_terms(lam_r, sg)

#     # Numerator components
#     numerator = -m1 * lam_r * Phi(zeta1) + \
#         m1**4 * lam_r**2 * Phi(zeta2)
    
#     # Denominator components
#     denominator = Phi(zeta0) + \
#         -2 * m1 * lam_r * Phi(zeta1) + \
#         m1**4 * lam_r**2 * Phi(zeta2)
    
#     # Combine
#     w = -2.0 * (numerator / denominator)
    
#     return w

def w_logn_tauc(*args, **kwargs):
    return w_logn(*args, **kwargs)

def w_logn(lam_g_hat, sg, lam):
    """
    Evaluates w = -d(ln k) / d(ln lam) for the logn_tauc system.
    """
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


# import warnings  # used to suppress warnings when one of the solvers fails
# def w2lam_g_logn(w_target, sg, lam, tol=1e-8, maxiter=50):
#     """
#     Vectorized Newton solver using scipy.optimize.newton to find lam_g 
#     given target w values and known lam.
#     """
#     w_target = np.atleast_1d(np.asarray(w_target, dtype=float))
#     lam_g_init = np.array(lam * (2 + w_target) / w_target, dtype=float, copy=True)

#     # Objective function: f(lam_g) = w_logn_tauc - w_target = 0
#     def objective(lam_g_hat):
#         return w_logn_tauc(lam_g_hat, sg, lam) - w_target

#     with warnings.catch_warnings():
#         warnings.simplefilter("ignore", category=RuntimeWarning)
#         lam_g_sol = newton(
#             func=objective,
#             x0=lam_g_init,
#             tol=tol,
#             maxiter=maxiter
#         )
    
#     return np.maximum(lam_g_sol, 1e-12)


# def solver_lam(target, model, max_iter=50):

#     # Initialize search bounds in log-space: z = ln(lambda / hat_lambda_g)
#     z_low = np.full_like(target, -10.0)
#     z_high = np.full_like(target, 10.0)

#     # Helper to evaluate the model given z
#     def evaluate_model(z):
#         return model(np.exp(z))

#     print(evaluate_model(z_low) - target)

#     # Compute initial residuals at the lower bound
#     f_low = evaluate_model(z_low) - target

#     # Vectorized Bisection Loop
#     for _ in range(max_iter):
#         z_mid = 0.5 * (z_low + z_high)
#         f_mid = evaluate_model(z_mid) - target

#     # Check signs to determine which half-interval to keep for each element
#     same_sign = np.sign(f_mid) == np.sign(f_low)

#     z_low = np.where(same_sign, z_mid, z_low)
#     f_low = np.where(same_sign, f_mid, f_low)
#     z_high = np.where(same_sign, z_high, z_mid)

#     # Final solution is the midpoint of the narrowed bounds
#     z_sol = 0.5 * (z_low + z_high)
#     lam_r_hat = np.exp(z_sol)  # lambda / hat_lambda_g

#     return lam_r_hat

# def k2lam_g_logn(k_target, sg, lam, k0=K0):
#     # Ensure input is a numpy array
#     k = k_target[k_target < k0] 

#     # Apply solver.
#     lam_r_hat = solver_lam(k, lambda lam_r_hat: k_logn(1, sg, lam_r_hat))

#     lam_hat = lam / lam_r_hat

#     # nan values outside of range
#     tmp = lam_hat
#     lam_hat = np.nan * np.ones_like(k_target)
#     lam_hat[k_target < k0] = tmp

#     return lam_hat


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
    """
    mask = k_target < k0
    lam_hat = np.full_like(k_target, np.inf, dtype=float)

    if np.any(mask):
        lam_r_hat = solver_lam(k_target[mask], lambda lam_r_hat: k_logn(1, sg, lam_r_hat, k0=k0))
        lam_hat[mask] = lam / lam_r_hat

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


# def k2w_logn_tauc(k, sg, k0=K0):
#     """Inverts the w_logn_tauc function to solve for w given k."""

#     (lam_g, sg, lam, k0=K0)

#     def objective(w, lam_g, sg, lam, target_k):
#         return logn_tauc(lam_g, sg, lam, k0=K0) - target_k
    
#     # Initial guess.
#     w0 = 1.0

#     # Solve for w.
#     w = newton(objective, w0, args=(lam_g, sg, lam, k), tol=1e-6, maxiter=100)

#     return w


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
