# coptils

(**C**arbon **opt**ical property u**til**itie**s**)

Tools to compute and convert the optical properties of carbonaceous aerosols (soot, brown carbon, char). Everything lives in a single, standalone module, `coptils/tools.py`.

## Features

- **Conversions** between the imaginary refractive index *k*, its spectral dependence *w* = −d ln *k* / d ln λ, the absorption function E(m), MAC, and AAE (Rayleigh/RDG-FA).
- **Tauc-type band-gap models**: standard Tauc, Tauc–Urbach, a lognormally dispersed Tauc model, and BrC/BC mixtures.
- **Inverse solvers**, such as (*k*, *w*) → (λ<sub>g</sub>, σ<sub>g</sub>) for the lognormal model.
- **Mie MAC** for spheres (optional, requires [PyMieScatt](https://github.com/bsumlin/PyMieScatt)).

Units: wavelength in nm, density in kg/m³, MAC in m²/g, energy in eV.

## Installation

Requires Python ≥ 3.9 with `numpy`, `scipy`, and `matplotlib`. `PyMieScatt` is optional and only needed for the `mie_*` functions.

Install from the repository folder (or place the `coptils/` folder alongside your scripts):

```bash
pip install .          # core
pip install .[mie]     # with PyMieScatt
```

## Example

```python
from coptils import tools

# MAC = 2 m2/g and AAE = 3 at 550 nm  ->  k and w
k, w = tools.mac_aae2k_w(mac=2.0, aae=3.0, lam=550)

# Fit the lognormal Tauc model: gap wavelength and its GSD
lamg, sg = tools.kw2lamg_sg_logn(k, w, lam=550)
```

For a longer example, run `python demo.py`.

## Relationship to main project

Archived releases of this repository (e.g., on Zenodo) are frozen snapshots of `tools.py` as used in the associated publication. For current development, see [github.com/tsipkens/coptils](https://github.com/tsipkens/coptils).

## License

GNU GPL v3. See [LICENSE](LICENSE).
