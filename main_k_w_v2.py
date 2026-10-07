
import numpy as np
from scipy import stats
from scipy.special import erf
from scipy.interpolate import interp1d

import cmocean
import matplotlib.pyplot as plt

import pandas as pd

import tools
import importlib


def sigmoid(w, x):
    """
    Implements the algebraic sigmoid function from Corbin et al. 2022.
    w[0] (a0): y-minimum (initial density)
    w[1] (a1): y-maximum (final density)
    w[2] (b):  x-stretch/slope
    w[3] (c):  x-offset (inflection point)
    x:         Independent variable (e.g., Temperature in C)
    """
    a0, a1, b, c = w
    return a0 + (a1 - a0) * (0.5 + 0.5 * erf(b * x - c))


# %%
importlib.reload(tools)
MAC_CHAR = 4
MAC_SOOT = 8
LAM0 = 550
RHO_CHAR = 1.6e3
RHO0 = 1.e3
RHO_SOOT = 1.8e3  # 1.86e3
N = 1.6
ZETA0 = 0.7
H = 1.1

# K_SOOT = tools.mac2k(8.0, 550, 1860, 1.6)
K_SOOT = tools.mac2k(8.0, 550, RHO_SOOT, N, H)

opts = {'scale': 'log-log',
        'kmin': 5e-5,
        'factor': 2, 
        'kmax': 1.5, 
        'fsup': '_k_w2_v2', 
        'syms': True, 
        'colors': False}
# opts = {'scale': 'linear-linear',
#         'kmin': 5e-5,
#         'factor': 0, 
#         'kmax': 1.05, 
#         'fsup': '_k_w_v2', 
#         'syms': False, 
#         'colors': False}
# opts = {'scale': 'linear-log',
#         'kmin': 1e-5,
#         'factor': 0, 
#         'kmax': 1.0, 
#         'fsup': '_k_w_v2', 
#         'syms': False, 
#         'colors': False}

def check_mac_k(df, rho=RHO_CHAR):
    if np.isnan(df.iloc[0]['k']):
        mac = df['MAC']
        aae = df['AAE']
        k, w = tools.mac_aae2k_w(mac, aae, 550, rho, N, H)
    else:
        k = df['k']
        w = df['w']
        mac, aae = tools.k_w2mac_aae(k, w, 550, rho, N, H)
    return k, w, mac, aae

df = pd.read_excel('data_local\\data_mac_aae_k_w_v2.xlsx')


# ------- SCALE COLORS -------------------------------------- #
# Define colormaps for each category
cmap_config = {"Soot": "cmo.matter_r", "Char": "cmo.tempo_r"}
# cmap_config = {"Soot": "cmo.dense_r", "Char": "cmo.speed_r"}

# Initialize the column with an object dtype to cleanly hold tuples/lists
df["Color"] = None
df["Color"] = df["Color"].astype(object)

for cat, cmap_name in cmap_config.items():
    mask = df["Spectrum"] == cat
    vals = df.loc[mask, "Color_idx"]
    
    scaled = (vals - vals.min()) / (vals.max() - vals.min())
    truncated_scaled = 0.0 + (scaled * 0.85)
        
    # Map to colormap
    cmap = plt.get_cmap(cmap_name)
    # import seaborn as sns
    # cmap = sns.color_palette(cmap_name, as_cmap=True)
    colors_list = [cmap(v) for v in truncated_scaled]
    
    # FIX: Wrap the list in a Series paired with the matching index
    df.loc[mask, "Color"] = pd.Series(colors_list, index=df[mask].index)
# ------------------------------------------------------------ #


factor = opts['factor']

plt.figure(figsize=(6,6))

# ---------------------------------------------------------
# Theoretical curves
wmax = 12
k_vec = np.logspace(np.log10(opts['kmin']), np.log10(opts['kmax']), 350)
w_vec = np.logspace(np.log10(0.01), np.log10(wmax), 250)

plt.axvline(0, linestyle='--', color=[0.5,0.5,0.5], linewidth=1)
plt.axhline(0 + factor, linestyle='--', color=[0.5,0.5,0.5], linewidth=1)

# Standard Tauc. 
plt.plot(k_vec, tools.k2w_tauc(k_vec, K_SOOT) + factor, 'k', label='tauc-sipkens')

# Error for standard Tauc.
kerr = np.sqrt((0.7/2/8)**2 + 0.1**2 + 0.1**2)
plt.fill_between(k_vec, tools.k2w_tauc(k_vec, K_SOOT / (1 + 2*kerr)) + factor, \
                        tools.k2w_tauc(k_vec, K_SOOT * (1 + 2*kerr)) + factor, \
                        color='grey', alpha=0.1)

# Tauc with GSD.
mu_lamg = np.concatenate((np.logspace(np.log10(1), np.log10(15000), 400), np.logspace(np.log10(15000), np.log10(1e9), 100)))
for sg_lamg in [1.2, 1.5]:
    w = tools.k2w_logn(k_vec, sg_lamg, 550, k0=K_SOOT)

    c = 1 - np.array([1,0.4,1]) * (1 - sg_lamg / 6)
    plt.plot(k_vec, w + factor, '--', label=f'sg={sg_lamg:.2f}', color=c, linewidth=1)

# Interpolate to fill between GSD lines to create band.
wm = tools.k2w_logn(k_vec, 1.2, 550, k0=K_SOOT * (1 + 2*kerr))
wp = tools.k2w_logn(k_vec, 1.9, 550, k0=K_SOOT / (1 + 2*kerr))
plt.fill_between(k_vec, wm + factor, wp + factor, color='grey', alpha=0.1)

# Interpolate to fill between lines for single GSD band.
wm = tools.k2w_logn(k_vec, 1.2, 550, k0=K_SOOT * (1 + 2*kerr))
wp = tools.k2w_logn(k_vec, 1.2, 550, k0=K_SOOT / (1 + 2*kerr))
plt.fill_between(k_vec, wm + factor, wp + factor, color='red', alpha=0.1)

# McClure et al.
x_sweep = np.linspace(-1.0, 3.0, 1000)
c1, c2, c3, c4 = 1.072, -1.519, 0.053, 0.732
log10_mac405 = c1 + (c2 / (1.0 + np.exp((c3 - x_sweep) / c4)))
k405_mcclure = 0.03104 * (10**log10_mac405) - 0.00177

p1, p2, p3, p4 = 1.9179, 8.0262, 2.1207, 1.0452
aae_mcclure = p1 + (p2 / (1.0 + np.exp((p3 - x_sweep) / p4)))
w_mcclure = 0.938 * aae_mcclure - 0.976
plt.plot(k405_mcclure, w_mcclure + factor, label='McClure et al.')

# Lu et al.
plt.plot(0.0372 * np.exp(-0.468 * w_vec), w_vec + factor, label='Highly absorbing, (Lu et al., 2015)')
plt.plot(0.406 * np.exp(-0.737 * w_vec), w_vec + factor, label='OA, (Lu et al., 2015)')

# Saleh et al.
plt.plot(1.8 * k_vec, 7.6 * np.exp(-12.4 * k_vec) + factor, label='Saleh * 1.8')
plt.plot(k_vec, 7.6 * np.exp(-12.4 * k_vec) + factor, label='Saleh')
# --------------------------------------------------------

ids = np.unique(df['ID'])
for ii in ids:
    df_ii = df[df['ID'] == ii]

    if df_ii.iloc[0]['Spectrum'] == 'Soot':
        rho = RHO_SOOT
    else:
        rho = RHO_CHAR
        # continue

    # Study-sepecific modifications. 
    if df_ii.iloc[0]['Reference'] == 'Saleh et al., 2018':
        df_ii['k'] = df_ii['k'] * 1.8
    elif df_ii.iloc[0]['Reference'] == 'Cheng et al., 2019':
        df_ii['k'] = df_ii['k'] * 0.9

    k, w, mac, aae = check_mac_k(df_ii, rho)

    df_ii["Color"] = df_ii["Color"].replace({np.nan: None})

    if opts['syms']:
        if df_ii.iloc[0]['Filled'] == False:
            plt.scatter(k, w + factor, marker=df_ii.iloc[0]['Symbol'], facecolors='none', edgecolors=df_ii.iloc[0]['Color'], label=df_ii.iloc[0]['Label'], zorder=10)
        else:
            plt.scatter(k, w + factor, marker=df_ii.iloc[0]['Symbol'], color=df_ii.iloc[0]['Color'], label=df_ii.iloc[0]['Label'], zorder=10)
    else:
        if df_ii.iloc[0]['Spectrum'] == 'Soot':
            plt.scatter(k, w + factor, marker='o', color='#861C4C', label=df_ii.iloc[0]['Label'], zorder=10)
        else:
            plt.scatter(k, w + factor, marker='s', color='#73AD8C', label=df_ii.iloc[0]['Label'], zorder=10)


# plt.legend()
if opts['scale']=='log-log':
    plt.xscale('log')
    plt.yscale('log')
elif opts['scale']=='linear-log':
    plt.xscale('log')

plt.xlabel('k')
plt.ylabel(f'w + {factor}')

plt.ylim([factor * 0.9, wmax + factor])
plt.xlim([opts['kmin'], opts['kmax']])

# plt.xlim([1e-5, 1])
# plt.ylim([0, 12])

# plt.legend()

# --------------------------------------------------------
# Add a second top x-axis representing MAC
# --------------------------------------------------------
# @np.vectorize(otypes=[float])
# def forward(k_val):
#     return tools.k2mac(k_val, 550, RHO_SOOT, N, H)

# @np.vectorize(otypes=[float])
# def inverse(mac_val):
#     res = tools.mac2k(mac_val, 550, RHO_SOOT, N, H)
#     return res.item() if hasattr(res, 'item') else res[0]

# secax = plt.gca().secondary_xaxis('top', functions=(forward, inverse))
# --------------------------------------------------------

# --------------------------------------------------------
# Add a second top x-axis representing E(m)
# --------------------------------------------------------
# @np.vectorize(otypes=[float])
# def forward(k_val):
#     return tools.k2Em(k_val, N)

# @np.vectorize(otypes=[float])
# def inverse(Em_val):
#     res = tools.Em2k(Em_val, N)
#     return res.item() if hasattr(res, 'item') else res[0]

# secax = plt.gca().secondary_xaxis('top', functions=(forward, inverse))
# secax.set_xlabel('E(m) @ n=1.6 [-]')

@np.vectorize(otypes=[float])
def forward(k_val):
    return tools.k2mac(k_val, n=N, lam=550, rho=RHO_SOOT, h=H)

@np.vectorize(otypes=[float])
def inverse(Em_val):
    res = tools.mac2k(Em_val, n=N, lam=550, rho=RHO_SOOT, h=H)
    return res.item() if hasattr(res, 'item') else res[0]

secax = plt.gca().secondary_xaxis('top', functions=(forward, inverse))
secax.set_xlabel('MAC [m2/g]')
# --------------------------------------------------------

plt.savefig(f'out\\char\\corbin_k_w{factor}_v2.svg')

plt.show()



# %%

'''
mu_vec = np.array([500, 900, 1500, 3000, 1e4, 1e5])
cmap = plt.get_cmap('cmo.matter')
colors_list = [cmap(v) for v in np.arange(len(mu_vec))/len(mu_vec)*0.9+0.1]

lam_vec = np.linspace(300, 600, 100)

for ii, mu_lamg in enumerate(mu_vec):
    # k = tools.logn_tauc(mu_lamg, 1.4, lam_vec, k0=K_SOOT)
    # Em = tools.Em(1.6, k)
    # plt.plot(lam_vec, Em)
    
    k = tools.logn_tauc(mu_lamg, 1.2, lam_vec, k0=K_SOOT)
    Em = tools.Em(1.6, k)
    plt.plot(lam_vec, Em, color=colors_list[ii])

    k = tools.logn_tauc(mu_lamg, 1.00001, lam_vec, k0=K_SOOT)
    Em = tools.Em(1.6, k)
    plt.plot(lam_vec, Em, '--', color=colors_list[ii])

    k = tools.tauc_urbach(lam_vec, k0=K_SOOT, lam_g=mu_lamg, lam_u=1500, lam_c=mu_lamg*0.75)[0]
    Em = tools.Em(1.6, k)
    plt.plot(lam_vec, Em, '-.', color=colors_list[ii])

plt.xlim(min(lam_vec), max(lam_vec))
plt.gca().set_box_aspect(1)
plt.ylabel('E(m)')
plt.xlabel('Wavelength [nm]')

plt.ylim([-0.05, 0.1])

plt.savefig(f'out\\char\\Em_lambda_v2.svg')

plt.show()
'''

