"""
Minimal demonstration of coptils (tools.py).

Run with:  python demo.py
Requires only numpy, scipy, and matplotlib.
"""

import numpy as np
import matplotlib.pyplot as plt

from coptils import tools

# %% ---- 1. Conversions between MAC/AAE and k/w (Rayleigh) --------
mac = np.array([8.0, 4.0, 1.0, 0.1])  # m2/g at 550 nm
aae = np.array([1.0, 2.0, 4.0, 6.0])
k, w = tools.mac_aae2k_w(mac, aae, lam=550)
print('MAC [m2/g] =', mac)
print('AAE        =', aae)
print('k          =', np.round(k, 4))
print('w          =', w)

# Round trip back to MAC and AAE.
mac2, aae2 = tools.k_w2mac_aae(k, w, lam=550)
assert np.allclose(mac, mac2) and np.allclose(aae, aae2)

# %% ---- 2. Lognormal Tauc model: (k, w) -> (lamg, sg) ------------
lamg, sg = tools.kw2lamg_sg_logn(k, w, lam=550)
print('lamg [nm]  =', np.round(lamg, 1), '(NaN = outside model range)')
print('sg         =', np.round(sg, 3))

# %% ---- 3. Spectra from the Tauc models --------------------------
lam = np.linspace(300, 900, 300)  # nm
plt.figure(figsize=(5, 4))
for sg_ii in [1.0, 1.2, 1.5]:
    plt.plot(lam, tools.k_logn(700, sg_ii, lam), label=f'$\\sigma_g$={sg_ii}')
plt.xlabel('Wavelength [nm]')
plt.ylabel('k')
plt.legend()
plt.tight_layout()
plt.show()

# %% ---- 4. k-w space with Saleh (2020) BrC classes ---------------
w_vec = np.logspace(np.log10(0.005), np.log10(12), 250)
plt.figure(figsize=(5, 4))
tools.add_saleh_boxes(alpha=0.3)
for sg_ii in [1.0, 1.2, 1.5]:
    plt.plot(tools.w2k_logn(w_vec, sg_ii, 550), w_vec, label=f'$\\sigma_g$={sg_ii}')
plt.xscale('log')
plt.xlim(1e-5, 1)
plt.ylim(0, 12)
plt.xlabel('k')
plt.ylabel('w')
plt.legend(fontsize=8)
plt.tight_layout()
plt.show()
