
import numpy as np
from scipy import stats
from scipy.special import erf
import matplotlib.pyplot as plt

import pandas as pd

import tools



# %%
MAC_CHAR = 4
MAC_SOOT = 8
LAM0 = 550
RHO_CHAR = 1.6e3
RHO0 = 1.e3
RHO_SOOT = 1.8e3  # 1.86e3
N = 1.6
ZETA0 = 0.7
H = 1.15

# K_SOOT = tools.mac2k(8.0, 550, 1860, 1.6)
K_SOOT = tools.mac2k(8.0, 550, RHO_SOOT, N, H)

opts = {'log-log': True,
        'factor': 2}

def sigmoid(w, x):
    """
    Implements the algebraic sigmoid function from Corbin et al. 2022.
    
    Parameters:
    w[0] (a0): y-minimum (initial density)
    w[1] (a1): y-maximum (final density)
    w[2] (b):  x-stretch/slope
    w[3] (c):  x-offset (inflection point)
    x:         Independent variable (e.g., Temperature in C)
    """
    a0, a1, b, c = w
    return a0 + (a1 - a0) * (0.5 + 0.5 * erf(b * x - c))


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

df = pd.read_excel('data_local\\data_mac_aae_k_w.xlsx')

factor = opts['factor']

plt.figure(figsize=(10,10))

# ---------------------------------------------------------
# Theoretical curves
wmax, kmin = 12, 5e-5
k_vec = np.logspace(np.log10(0.01), np.log10(0.9), 300)
w_vec = np.logspace(np.log10(0.01), np.log10(wmax), 250)

plt.axvline(0, linestyle='--', color=[0.5,0.5,0.5], linewidth=1)
plt.axhline(0 + fact, linestyle='--', color=[0.5,0.5,0.5], linewidth=1)


# Standard Tauc. 
plt.plot(tools.tauc_k_w(w_vec, k0=K_SOOT), w_vec + factor, 'k', label='tauc-sipkens')

# Error for standard Tacu.
kerr = np.sqrt((0.7/2/8)**2 + 0.1**2 + 0.1**2)
plt.plot(tools.tauc_k_w(w_vec, K_SOOT * (1 + 2*kerr)), factor + w_vec, 'k--', label='tauc+')
plt.plot(tools.tauc_k_w(w_vec, K_SOOT / (1 + 2*kerr)), factor + w_vec, 'k--', label='tauc-')

# Tauc with GSD.
mu_lamg = np.logspace(np.log10(1), np.log10(15000), 400)
for sg_lamg in [1.18, 1.4, 1.85, 4]:
    k = tools.logn_tauc(mu_lamg[:,None], sg_lamg, 550, k0=K_SOOT)
    w = tools.w_logn_tauc(mu_lamg[:,None], sg_lamg, 550)

    is_in_range = np.logical_and(w<wmax, k>kmin)
    plt.plot(k[is_in_range], w[is_in_range]+2, '--', label=f'sg={sg_lamg:.2f}', color=np.array([1,1,1]) * 0.8 / 6 * sg_lamg, linewidth=1)
# --------------------------------------------------------

ids = np.unique(df['ID'])
for ii in ids:
    df_ii = df[df['ID'] == ii]

    if df_ii.iloc[0]['Spectrum'] == 'Soot':
        rho = RHO_SOOT
    else:
        rho = RHO_CHAR

    # Study-sepecific modifications. 
        if df_ii.iloc[0]['Reference'] == 'Saleh et al., 2018':
            df_ii['k'] = df_ii['k'] * 1.8
        elif df_ii.iloc[0]['Reference'] == 'Cheng et al., 2019':
            df_ii['k'] = df_ii['k'] * 0.9

    k, w, mac, aae = check_mac_k(df_ii, rho)

    df_ii["Color"] = df_ii["Color"].replace({np.nan: None})

    if df_ii.iloc[0]['Filled'] == False:
        plt.scatter(k, w + factor, marker=df_ii.iloc[0]['Symbol'], facecolors='none', edgecolors=df_ii.iloc[0]['Color'], label=df_ii.iloc[0]['Label'], zorder=10)
    else:
        plt.scatter(k, w + factor, marker=df_ii.iloc[0]['Symbol'], c=df_ii.iloc[0]['Color'], label=df_ii.iloc[0]['Label'], zorder=10)


plt.legend()
if opts['log-log']:
    plt.xscale('log')
    plt.yscale('log')
plt.show()


# %%




# ---------------------------------------#
fname = 'saleh_benzene_toluene'
df_saleh = pd.read_csv(f'data_local\\{fname}.csv', header=1)

k_saleh = df_saleh['k550'].values * 2
w_saleh = df_saleh['w'].values
mac_saleh, aae_saleh = tools.k_w2mac_aae(k_saleh, w_saleh, rho=RHO_CHAR)

lam_g = tools.lam_g(aae_saleh)
Eg = tools.lam2E(lam_g)


# ---------------------------------------#
fname_corbin = 'corbin_nanochar'
df_corbin = pd.read_csv(f'data_local\\{fname_corbin}.csv', header=0)

# From Mie fits with (k0 * lam ^ w) to central wavelengths. 
T_corbin = np.array([25, 50, 100, 150, 300, 250, 350, 400, 450, 500, 550])
w_corbin = np.array([2.92503321, 2.88799161, 2.98163706, 3.01594894, 2.26435997,
        2.12279826, 1.40395876, 1.626896  , 1.94818069, 1.43579594,
        1.17343678])
k_corbin = np.array([0.01831062, 0.01808961, 0.02137538, 0.02789138, 0.06082383,
        0.056237  , 0.17753489, 0.2765302 , 0.34422755, 0.34657249,
        0.39815876])

rho_corbin = sigmoid([1356, 1672, 0.007, 3.25], T_corbin)
mac_corbin, aae_corbin = tools.k_w2mac_aae(k_corbin, w_corbin, rho=rho_corbin)



# ---------------------------------------#
fname_humus = 'humus'
df_humus = pd.read_csv(f'data_local\\{fname_humus}.csv', header=1)

bool_fulvic = df_humus['Substance'].str.contains('Fulvic')
bool_humic = df_humus['Substance'].str.contains('Humic')

k_humus = df_humus['k'].values
w_humus = df_humus['w'].values
mac_humus, aae_humus = tools.k_w2mac_aae(k_humus, w_humus, rho=RHO_CHAR)


# ---------------------------------------#
fname_tar = 'tarballs'
df_tar = pd.read_csv(f'data_local\\{fname_tar}.csv', header=1)

k_tar = df_tar['k'].values
w_tar = df_tar['w'].values
zeta_tar = tools.zeta(N, k_tar)
mac_tar, aae_tar = tools.k_w2mac_aae(k_tar, w_tar, rho=RHO_CHAR)


# ---------------------------------------#
fname_soot = 'soot'  # two sources (Cheng + young/Schnaiter)
df_soot = pd.read_csv(f'data_local\\{fname_soot}.csv', header=1)

mac_soot = df_soot['MAC'].values
aae_soot = df_soot['AAE'].values
k_soot, w_soot = tools.mac_aae2k_w(mac_soot, aae_soot, rho=RHO_SOOT)


# ---------------------------------------#
fname_cheng_c = 'cheng_char'
df_cheng_c = pd.read_csv(f'data_local\\{fname_cheng_c}.csv', header=1)

mac_cheng_c = df_cheng_c['MAC'].values
aae_cheng_c = df_cheng_c['AAE'].values
k_cheng_c, w_cheng_c = tools.mac_aae2k_w(mac_cheng_c, aae_cheng_c, rho=RHO_CHAR)


# ---------------------------------------#
# Alexander et al. (2008).
# Reported as k and AAE.
fnamey = 'char_yellow_sea'
ky = 0.27
wy = 1.5 - 1
macy, aaey = tools.k_w2mac_aae(ky, wy, rho=RHO_CHAR)


# ---------------------------------------#
# Chakrbarty et al. (2023).
fname_chakr = 'tarball_chakrabarty'
mac_chakr = 1.209226791
mac_chakr_err = 0.559872915
aae_chakr = 1.980274427
k_chakr, w_chakr = tools.mac_aae2k_w(mac_chakr, aae_chakr, rho=RHO_CHAR)


# ---------------------------------------#
# Biomass smouldering from Saleh (2020).
fname_smoulder = 'biomass_smoulder'
df_smoulder = pd.read_csv(f'data_local\\{fname_smoulder}.csv', header=1)

k_smoulder = df_smoulder['k'].values
w_smoulder = df_smoulder['w'].values
mac_smoulder, aae_smoulder = tools.k_w2mac_aae(k_smoulder, w_smoulder, rho=RHO_CHAR)


# ---------------------------------------#
# SOA from Saleh (2020).
# Reported as k and AAE.
fname_soa = 'soa'
df_soa = pd.read_csv(f'data_local\\{fname_soa}.csv', header=1)
k_soa = df_soa['k550'].values
w_soa = df_soa['w'].values
mac_soa, aae_soa = tools.k_w2mac_aae(k_soa, w_soa, rho=RHO_CHAR)


# For evaluating lines. 
aae_vec = np.linspace(1, 12, 100)
w_vec = np.linspace(0, 11, 100)


#"""
# ---------------------
tauc_mac = lambda aae, lam: MAC_CHAR * LAM0 / lam * (2 / (aae + 1)) ** 2
tauc_mac_soot = lambda aae, lam: MAC_SOOT * LAM0 / lam * (2 / (aae + 1)) ** 2

# plt.plot(tauc_mac(aae_vec, 550), aae_vec, 'k', label='tauc_char')
plt.plot(tauc_mac_soot(aae_vec, 550), aae_vec, 'k', label='tauc_soot')

plt.scatter(mac_saleh, aae_saleh, 15, label=fname)  # 1.24 shifts to other line
plt.scatter(mac_humus, aae_humus, 15, marker='v', label=fname_humus)  # , df_humus['Substance code']
plt.scatter(mac_tar, aae_tar, 15, label=fname_tar)
plt.scatter(mac_corbin, aae_corbin, 15, label=fname_corbin)
plt.scatter(macy, aaey, 30, label=fnamey)
plt.scatter(mac_cheng_c, aae_cheng_c, 15, label=fname_cheng_c)
plt.scatter(mac_chakr, aae_chakr, 30, label=fname_chakr)
plt.errorbar(mac_chakr, aae_chakr, xerr=mac_chakr_err, color='k')
plt.scatter(mac_smoulder, aae_smoulder, 15, label=fname_smoulder)
plt.scatter(mac_soot, aae_soot, 15, df_soot['Type_ID'], marker='s', label=fname_soot, cmap='berlin')
plt.plot(MAC_SOOT, 1, 's', markerfacecolor='w', markeredgecolor='k')
plt.errorbar(MAC_SOOT, 1, xerr=0.7, color='k')

plt.axvline(0, linestyle='--', color=[0.5,0.5,0.5], linewidth=1)
plt.axhline(1, linestyle='--', color=[0.5,0.5,0.5], linewidth=1)

plt.ylim([0, 12])
plt.ylabel('AAE')
plt.xlabel('MAC [m$^2$/g]')
plt.legend()
plt.gca().set_box_aspect(1)
# plt.xscale('log')
# plt.xlim([1e-3, 10])

plt.savefig('out\\char\\corbin_mac_aae.svg')
plt.show()


# ---------------------
fun = lambda k: 7.6 * np.exp(-12.4 * k)

k0 = MAC_CHAR * RHO_CHAR * LAM0 / (4 * np.pi * ZETA0) * 1e-6  # 1e-6 == 1e-9 (lam) * 1e3 (mac)

k_vec = np.linspace(0, K_SOOT, 100)

tauc_ks = lambda w: K_SOOT * (2 / (2 + w)) ** 2

plt.plot(k_vec, fun(k_vec), color=[0.5,0.5,0.5], linewidth=0.5)  # Saleh curve
# plt.plot(tauc_k(w_vec), w_vec, 'k', label='tauc_char')
plt.plot(tauc_ks(w_vec), w_vec, 'k', label='tauc_soot')
plt.scatter(k_saleh, w_saleh, 15, label=fname)
plt.scatter(k_humus[bool_fulvic], w_humus[bool_fulvic], 15, marker='v', label='fuvlic')
plt.scatter(k_humus[bool_humic], w_humus[bool_humic], 15, marker='v', label='humic')
plt.scatter(k_tar, w_tar, 15, label=fname_tar)
plt.scatter(k_corbin, w_corbin, 15, label=fname_corbin)
plt.scatter(ky, wy, 30, label=fnamey)
plt.scatter(k_cheng_c, w_cheng_c, 15, label=fname_cheng_c)
plt.scatter(k_chakr, w_chakr, 30, label=fname_chakr)
plt.errorbar(k_chakr, w_chakr, xerr=mac_chakr_err/mac_chakr*k_chakr, color='k')
plt.scatter(k_smoulder, w_smoulder, 15, label=fname_smoulder)
plt.scatter(k_soa, w_soa, 15, label=fname_soa)
plt.scatter(k_soot, w_soot, 15, df_soot['Type_ID'], marker='s', label=fname_soot, cmap='berlin')
plt.plot(K_SOOT, 0, 's', markerfacecolor='w', markeredgecolor='k')
plt.errorbar(K_SOOT, 0, xerr=0.7/8*K_SOOT, color='k')

# plt.plot(3e-7 * np.exp(aae_vec), aae_vec, 'k', linewidth=0.5)  # estimate of Urbach tail

plt.axvline(0, linestyle='--', color=[0.5,0.5,0.5], linewidth=1)
plt.axhline(0, linestyle='--', color=[0.5,0.5,0.5], linewidth=1)

plt.ylim([-0.5, 11])
# plt.ylim([0.1, 11])
# plt.xlim([-0.05, 1.1])
plt.legend()
# plt.xscale('log')
# plt.yscale('log')
plt.xlabel('k')
plt.gca().set_box_aspect(1)
plt.ylabel('w')
plt.legend()
plt.savefig('out\\char\\corbin_k_w.svg')
plt.show()
#"""


# 
# ---------------------
fun_saleh = lambda k: 7.6 * np.exp(-12.4 * k)

k0 = MAC_CHAR * RHO_CHAR * LAM0 / (4 * np.pi * ZETA0) * 1e-6  # 1e-6 == 1e-9 (lam) * 1e3 (mac)
k0_soot = K_SOOT

k_vec = np.logspace(-4, np.log10(2), 100)

fact = 2

# tauc_k = lambda w: k0 * (2 / (w + 2)) ** 2
tauc_ks = lambda w, k0=K_SOOT: k0 * (2 / (w + 2)) ** 2
robertson_k = lambda w: k0_soot * (2 / w) ** 2
# drude_k = lambda w: w
# urbach_k = lambda w, lam_r, sc: sc * np.exp(-w-lam_r)

# urbach_k = lambda w, lam_r, sc: sc * np.exp(-w - lam_r + 2*lam_r/w)
# k_urbach = urbach_k(w_vec, 0.8, 3)

# urbach_k = lambda w, lam_r, sc: sc * np.exp(-w/2 + lam_r)
# k_urbach = urbach_k(w_vec, -1, 2)
# k_urbach_alt = urbach_k(w_vec, -1, 2/2)

urbach_k = lambda w, sc: sc * np.exp(-(w + 2) / 2)
k_urbach = urbach_k(w_vec, 2)
k_urbach_alt = urbach_k(w_vec, 2/2)
k_urbach[k_urbach > 2] = np.nan

plt.figure(figsize=(10,10))

mu_lamg = np.linspace(100, 12000, 400)
for sg_lamg in [1.18, 1.4, 1.85, 4]:
    k = tools.logn_tauc(mu_lamg[:,None], sg_lamg, 550, k0=K_SOOT)
    w = tools.w_logn_tauc(mu_lamg[:,None], sg_lamg, 550)
    plt.plot(k, w+2, label=f'sg={sg_lamg:.2f}', color=[0.5,0.5,0.5])

plt.plot(k_vec, fact + fun_saleh(k_vec), color=[0.5,0.5,0.5], linewidth=0.5, linestyle=':')  # Saleh curve
# plt.plot(tauc_k(w_vec), fact + w_vec, 'k', label='tauc_char')
plt.plot(tauc_ks(w_vec), fact + w_vec, 'k', label='tauc_soot')
plt.plot(k_vec, fact + 7.6 * np.ones_like(w_vec), 'k', label='const_lam_g')
# plt.plot(drude_k(w_vec), fact + w_vec, 'r', label='drude')

# NOT URBACH. DIFFERENT FUNCTION, CURRENTLY UNEXPLAINED.
# plt.plot(k_urbach, fact + w_vec, 'r--', label='urbach')
# plt.plot(k_urbach_alt, fact + w_vec, 'g--', label='urbach')

plt.scatter(k_saleh, fact + w_saleh, 15, label=fname)
plt.scatter(k_humus[bool_fulvic], fact + w_humus[bool_fulvic], 15, marker='v', label='fuvlic')
plt.scatter(k_humus[bool_humic], fact + w_humus[bool_humic], 15, marker='v', label='humic')
plt.scatter(k_tar, fact + w_tar, 15, label=fname_tar)
plt.scatter(k_corbin, fact + w_corbin, 15, label=fname_corbin)
plt.scatter(ky, fact + wy, 30, label=fnamey)
plt.scatter(k_cheng_c, fact + w_cheng_c, 15, label=fname_cheng_c)
plt.scatter(k_chakr, fact + w_chakr, 30, label=fname_chakr)
plt.errorbar(k_chakr, fact + w_chakr, xerr=mac_chakr_err/mac_chakr*k_chakr, color='k')
plt.scatter(k_smoulder, fact + w_smoulder, 15, label=fname_smoulder)
plt.scatter(k_soa, fact + w_soa, 15, label=fname_soa)
plt.scatter(k_soot, fact + w_soot, 15, df_soot['Type_ID'], marker='s', label=fname_soot, cmap='berlin')
plt.plot(1.86 * np.array([0.137, 0.487, 0.585]), fact + np.array([0.74, 0.46, 0.09]), 'rx', label='bauer2023')
plt.plot(K_SOOT, fact, 's', markerfacecolor='w', markeredgecolor='k')

# 0.7/2/8 error from range of MAC;  10 % error for h;  10 % error for density
kerr = np.sqrt((0.7/2/8)**2 + 0.1**2 + 0.1**2)
plt.plot(K_SOOT, fact, color='k')
plt.plot(tauc_ks(w_vec, K_SOOT * (1 + 2*kerr)), fact + w_vec, 'k--', label='tauc_soot+')
plt.plot(tauc_ks(w_vec, K_SOOT / (1 + 2*kerr)), fact + w_vec, 'k--', label='tauc_soot-')

# plt.plot(3e-7 * np.exp(aae_vec), aae_vec, 'k', linewidth=0.5)  # estimate of Urbach tail

plt.axvline(0, linestyle='--', color=[0.5,0.5,0.5], linewidth=1)
plt.axhline(0, linestyle='--', color=[0.5,0.5,0.5], linewidth=1)

# plt.legend()
plt.xscale('log')
plt.yscale('log')
plt.xlabel('k')
plt.gca().set_box_aspect(1)
plt.ylabel(f'w + {fact}')
plt.xlim([4.948e-5, 3.314])
plt.ylim([1.821, 14.275])
plt.savefig('out\\char\\corbin_k_w2.svg')

plt.legend()
plt.show()


# %%
# ---------------------
tauc_mac = lambda aae, lam: MAC_CHAR * LAM0 / lam * (2 / (aae + 1)) ** 2
tauc_mac_soot = lambda aae, lam: MAC_SOOT * LAM0 / lam * (2 / (aae + 1)) ** 2

modifier = lambda aae: (aae + 1) / 2

plt.plot(modifier(aae_vec), tauc_mac(aae_vec, 550), 'k', label='tauc_char')
plt.plot(modifier(aae_vec), tauc_mac_soot(aae_vec, 550), 'k', label='tauc_soot')

plt.scatter(modifier(aae_saleh), mac_saleh, 15, label=fname)
plt.scatter(modifier(aae_humus), mac_humus, 15, label=fname_humus)
plt.scatter(modifier(aae_tar), mac_tar, 15, label=fname_tar)
plt.scatter(modifier(aae_corbin), mac_corbin, 15, label=fname_corbin)
plt.scatter(modifier(aaey), macy, 20, label=fnamey)
plt.scatter(modifier(aae_cheng_c), mac_cheng_c, 20, label=fname_cheng_c)
plt.scatter(modifier(aae_chakr), mac_chakr, 30, label=fname_chakr)
plt.scatter(modifier(aae_smoulder), mac_smoulder, 20, label=fname_smoulder)
plt.scatter(modifier(aae_soot), mac_soot, 15, df_soot['Type_ID'], marker='s', label=fname_soot, cmap='berlin')
plt.plot(modifier(1), MAC_SOOT, 's', markerfacecolor='w', markeredgecolor='k')
# plt.plot(aae_vec + 1, 3e-7 * np.exp(aae_vec))

plt.axvline(1, linestyle='--', color=[0.5,0.5,0.5], linewidth=1)
plt.axhline(MAC_CHAR, linestyle='--', color=[0.5,0.5,0.5], linewidth=1)
plt.axhline(MAC_SOOT, linestyle='--', color=[0.5,0.5,0.5], linewidth=1)

plt.gca().set_box_aspect(1)
# plt.ylim([1e-4, 2e1])
# plt.xlim([0.8, 6])
plt.xscale('log')
plt.yscale('log')
plt.xlabel('(AAE + 1)/2')
plt.ylabel('MAC [m$^2$/g]')
plt.legend()
plt.show()


# %%

mac_vec = np.logspace(np.log10(5e-2), np.log10(MAC_CHAR), 100)
p_mac = stats.norm.pdf(np.log(mac_vec), np.log(0.05), np.log(1.8))
p_mac = p_mac / np.sum(p_mac)

lam_vec = np.logspace(np.log10(300), np.log10(1000), 80)

tauc_aae = lambda mac: 2 / np.sqrt(mac / MAC_CHAR) - 1
aae_calc = tauc_aae(mac_vec)

cond2 = lambda lam, aae_g: lam < 550 * (aae_g + 1) / (aae_g + 1e-10 - 1)
mac_fun2 = lambda lam, mac0, aae_g: cond2(lam, aae_g) * mac0 * (550 / lam) * ((2 + (1 - lam / 550) * (aae_g - 1)) / (aae_g + 1)) ** 2

mac_calc = mac_fun2(lam_vec[:, np.newaxis], MAC_CHAR, aae_calc[np.newaxis, :])

mac_calc2 = p_mac[np.newaxis, :] * mac_calc

fBC = 0.
plt.plot(lam_vec, (1 - fBC) * np.sum(mac_calc2, axis=1) + fBC * mac_calc[:, -1])
plt.plot(lam_vec, mac_calc[:, 50], '--')
plt.plot(lam_vec, (1 - fBC) * fBC * mac_calc[:, -1], '--')
plt.yscale('log')
plt.xscale('log')
