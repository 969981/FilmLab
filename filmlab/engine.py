"""FilmLab physical film simulation engine.

Pipeline (each stage is a physical process, not a "look" filter):

 1. Spectral exposure      scene RGB -> smooth spectra -> integrated against the spectral
                           sensitivity of each emulsion layer (+ lens filter, scene light).
 2. Optics in the emulsion light scattering (turbidity, per layer depth) and halation
                           (light reflected by the film base back into the red layer).
 3. Latent image           each layer is a population of silver-halide grain classes of
                           different sizes. A grain becomes developable when it absorbs at
                           least r photons: P = P(Poisson(E*s_c) >= r)  (quantum theory of
                           the characteristic curve). Big grains are more sensitive.
 4. Development chemistry  reaction–diffusion simulation: developer is consumed where density
                           forms and diffuses back from the bulk (agitation), DIR couplers
                           release inhibitors that diffuse laterally and between layers.
                           -> adjacency / edge effects, Mackie lines, inter-image colour
                           saturation, highlight compensation, push/pull behaviour.
 5. Grain                  developed grains are sampled as a Poisson process per grain class
                           (thinned Boolean model), dye clouds spread them spatially; the
                           noise is calibrated to datasheet RMS granularity (48 um aperture,
                           Selwyn's law), so it scales correctly with format and resolution.
 6. Dyes & masks           layer densities -> spectral transmittance, with colour masking
                           couplers (orange mask) and unwanted dye absorptions.
 7. Print / view           negative is printed with a tungsten enlarger onto a colour paper
                           (own spectral sensitivities and H&D curve, neutral grey balance),
                           slides are viewed on a D65 light box, B&W printed on silver paper.
"""
from __future__ import annotations

import math
import numpy as np
from scipy import ndimage
from scipy.special import gammainc
from scipy.optimize import least_squares

from . import spectral as sp
from .stocks import STOCKS, COLOR_PAPER, BW_PAPER, FORMATS, DEFAULTS

K_CLASSES = 8
A48 = math.pi * 24.0 ** 2          # um^2, area of the 48 um RMS-granularity aperture
LOG10 = math.log(10.0)
CHEM_STEPS = 14
CHEM_MIN_PX_UM = 35.0
MAX_CHEM_PIXELS = 0.9e6
DIR_GAIN_NEG = 5.0
DIR_GAIN_SLIDE = 0.1


# =============================================================================
# image helpers
# =============================================================================
def resize_linear(a, out_h, out_w):
    """Separable bilinear resize of a 2-D array (pixel-centre aligned)."""
    h, w = a.shape
    if (h, w) == (out_h, out_w):
        return a

    def axis_idx(n_in, n_out):
        x = (np.arange(n_out, dtype=np.float32) + 0.5) * (n_in / n_out) - 0.5
        x = np.clip(x, 0, n_in - 1)
        i0 = np.floor(x).astype(np.int64)
        i1 = np.minimum(i0 + 1, n_in - 1)
        return i0, i1, (x - i0).astype(np.float32)

    i0, i1, wy = axis_idx(h, out_h)
    tmp = a[i0] * (1 - wy)[:, None] + a[i1] * wy[:, None]
    j0, j1, wx = axis_idx(w, out_w)
    return (tmp[:, j0] * (1 - wx)[None, :] + tmp[:, j1] * wx[None, :]).astype(np.float32)


def downsample(a, out_h, out_w):
    h, w = a.shape
    f = max(h / out_h, w / out_w)
    if f > 1.3:
        a = ndimage.gaussian_filter(a, 0.45 * f, mode="reflect", truncate=2.5)
    return resize_linear(a, out_h, out_w)


def blur(a, sigma_px):
    """Gaussian blur that stays fast for very large radii (pyramid for sigma > 8 px)."""
    if sigma_px < 0.3:
        return a
    if sigma_px <= 8.0:
        return ndimage.gaussian_filter(a, sigma_px, mode="reflect", truncate=3.0)
    f = sigma_px / 4.0
    h, w = a.shape
    sh, sw = max(4, int(round(h / f))), max(4, int(round(w / f)))
    small = downsample(a, sh, sw)
    small = ndimage.gaussian_filter(small, sigma_px * sh / h, mode="reflect", truncate=3.0)
    return resize_linear(small, h, w)


class UniformLUT:
    """Fast linear interpolation on a uniform grid (indices computed once, reused for
    many tables)."""

    def __init__(self, x, lo, hi, n):
        pos = (np.asarray(x, np.float32) - np.float32(lo)) * np.float32((n - 1) / (hi - lo))
        np.clip(pos, 0, n - 1.001, out=pos)
        self.i = pos.astype(np.int32)
        self.f = (pos - self.i).astype(np.float32)

    def __call__(self, table):
        t = np.asarray(table, np.float32)
        a = np.take(t, self.i)
        b = np.take(t, self.i + 1)
        return a + (b - a) * self.f


def srgb_encode(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def srgb_decode(x):
    x = np.asarray(x, dtype=np.float32)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4)).astype(np.float32)


def meter(rgb_lin, mode="matrix", is_raw=False):
    """Exposure metering -> gain so that mid-grey lands at 0.18.
    matrix: centre-weighted log average; spot: centre ~15 % of the frame;
    file: keep the exposure the camera chose."""
    if mode == "file":
        return 2.0 if is_raw else 1.0
    h, w, _ = rgb_lin.shape
    step = max(1, int(max(h, w) / 600))
    s = rgb_lin[::step, ::step]
    Y = 0.2126 * s[..., 0] + 0.7152 * s[..., 1] + 0.0722 * s[..., 2]
    yy, xx = np.mgrid[0:Y.shape[0], 0:Y.shape[1]]
    cy, cx = (Y.shape[0] - 1) / 2, (Y.shape[1] - 1) / 2
    r2 = ((yy - cy) / Y.shape[0]) ** 2 + ((xx - cx) / Y.shape[1]) ** 2
    wgt = np.exp(-r2 / 0.08) + 0.35 if mode != "spot" else np.exp(-r2 / 0.006)
    L = np.log(np.maximum(Y, 1e-5))
    lo, hi = np.percentile(L, [1, 99.5])
    m = (L > lo) & (L < hi)
    la = np.sum(L[m] * wgt[m]) / np.sum(wgt[m])
    gain = 0.18 / math.exp(la)
    if mode == "matrix":
        # highlight protection: important bright areas (98th percentile) are kept
        # within ~2.7 stops above mid-grey, as camera matrix meters do
        p98 = math.exp(np.percentile(L, 98))
        gain = min(gain, 0.18 * 2 ** 2.7 / p98)
    return float(gain)


# =============================================================================
# spectra of a stock
# =============================================================================
def _dye_spectrum(d):
    main = sp.skew_gauss(*d["main"])
    unw = np.zeros_like(main)
    for amp, c, wdt in d.get("unw", []):
        unw += amp * sp.skew_gauss(c, wdt, wdt)
    return main, unw


def _sensitivity(spec):
    if spec == "pan":           # classic panchromatic emulsion
        s = sp.logistic_edge(395, 8) * sp.logistic_edge(655, 10, rising=False)
        s *= 0.85 + 0.15 * sp.skew_gauss(430, 40, 40) - 0.12 * sp.skew_gauss(505, 20, 20)
        return np.clip(s, 0, None)
    if spec == "pan_red":       # extended red sensitivity of very fast B&W films
        s = sp.logistic_edge(395, 8) * sp.logistic_edge(675, 12, rising=False)
        s *= 0.85 + 0.2 * sp.skew_gauss(640, 30, 25) - 0.1 * sp.skew_gauss(505, 20, 20)
        return np.clip(s, 0, None)
    return sp.skew_gauss(*spec)


def _lens_filter(name):
    w = sp.WL
    if name == "yellow":
        return 0.02 + 0.98 * sp.logistic_edge(485, 9)
    if name == "orange":
        return 0.01 + 0.99 * sp.logistic_edge(555, 8)
    if name == "red":
        return 0.005 + 0.995 * sp.logistic_edge(598, 7)
    if name == "green":
        return 0.06 + 0.9 * sp.skew_gauss(535, 45, 55)
    return np.ones_like(w)


# =============================================================================
# compiled film model
# =============================================================================
class FilmModel:
    """Everything that depends on parameters but not on the image."""

    def __init__(self, params: dict):
        p = dict(DEFAULTS)
        p.update(params or {})
        self.p = p
        st = STOCKS[p["stock"]]
        self.st = st
        self.kind = st["kind"]
        L = len(st["layers"])
        self.L = L
        age = float(p["aging"])

        # ---------------------------------------------------- 1. spectral exposure
        S = np.stack([_sensitivity(l["sens"]) for l in st["layers"]], axis=1)  # NW x L
        lens = _lens_filter(p["lens_filter"]) if self.kind == "bw" else np.ones(sp.NW)
        E_scene = sp.ILLUMINANTS[p["scene_light"]]
        E_bal = sp.ILLUMINANTS[st["balance"]]
        Ms = (S * (E_scene * lens)[:, None]).T @ sp.BASIS               # L x 3
        norm_bal = (S * (E_bal * lens)[:, None]).sum(axis=0)
        norm_scene = (S * (E_scene * lens)[:, None]).sum(axis=0)
        # Overall exposure follows a TTL meter (sees through the filter, under the scene
        # light), colour balance follows the film's design illuminant.
        lum_bal = norm_scene.mean() / norm_bal.mean()
        self.M_exp = (Ms / norm_scene[:, None]) * (norm_scene / norm_bal / lum_bal)[:, None]
        self.M_exp = self.M_exp.astype(np.float32)
        # aging: emulsions lose speed (blue layer first) and gain fog
        loss = np.array([0.18, 0.28, 0.5])[:L] if L == 3 else np.array([0.25])
        self.age_gain = (10 ** (-age * loss)).astype(np.float32)
        self.layer_trim = None   # per-layer (contrast, log-speed) trim, set by calibration
        self.slide_gamma = np.ones(3)
        self.slide_pivot = np.ones(3)

        # ------------------------------------------------ DIR couplers
        # X[i, j]: log-exposure inhibition of layer j per unit developed fraction of layer i
        ds = float(p["dir_strength"])
        gain = DIR_GAIN_SLIDE if self.kind == "slide" else DIR_GAIN_NEG
        # The neutral (equal-in-all-layers) part of the inhibition is already contained in
        # the published characteristic curves, so only deviations from neutral act here
        # (inter-image effect measured relative to grey, as in T.H. James' method).
        self.X_dir = np.array(st["dir_cross"], dtype=np.float64) * ds * gain
        np.fill_diagonal(self.X_dir, 0.0)
        # self-inhibition only shows at edges (inhibitor diffusing away / in): acutance
        self.X_self = float(st["dir_self"]) * (0.5 + 0.5 * ds) * gain
        self.gamma_raw = np.array([l["gamma"] for l in st["layers"]])
        self.dir_ready = False

        # ------------------------------------------------ 3. grain populations
        self.r = []
        self.Lc = []      # log10 exposure centre of each class
        self.s = []       # photon sensitivity per class
        self.w = []       # weight per class
        self.a = []       # relative grain (dye cloud) area per class
        for jl, l in enumerate(st["layers"]):
            dmax, gamma = l["dmax"], self.gamma_raw[jl]
            spread = max(0.6, dmax / gamma - (0.55 if self.kind == "slide" else 0.0)) * (1.0 + 0.15 * age)
            Lc = -l["toe"] + spread * np.linspace(0, 1, K_CLASSES)
            r = l["r"]
            s = (r - 1.0 / 3.0) / 10 ** Lc
            w = np.ones(K_CLASSES)
            w[0] = w[-1] = 0.7
            w /= w.sum()
            a = (s / np.exp(np.mean(np.log(s)))) ** 0.35
            self.r.append(r); self.Lc.append(Lc); self.s.append(s)
            self.w.append(w); self.a.append(a)

        # log-exposure lookup tables for p(E) and q(E) per class (fast evaluation)
        self.lut_u = np.linspace(-6.0, 4.5, 4096)
        Eg = 10 ** self.lut_u
        self.lut_p = np.zeros((L, K_CLASSES, self.lut_u.size), np.float32)
        self.lut_q = np.zeros_like(self.lut_p)
        for j in range(L):
            for c in range(K_CLASSES):
                lam = Eg * self.s[j][c]
                self.lut_p[j, c] = gammainc(self.r[j], lam)
                self.lut_q[j, c] = np.clip((lam / self.r[j]) ** 0.4, 0.25, 1.6)

        # ------------------------------------------------ 4. chemistry constants
        self.k_dev = 4.5 if self.kind == "slide" else 0.9
        self.t_rel = 1.4 ** float(p["push"])
        self.alpha = 0.10 * float(p["adjacency"])
        agit = float(p["agitation"])
        self.replenish = 0.6 + 14.0 * agit ** 1.3
        self.sigma_dev_um = 140.0 * (1.0 + 1.5 * (1.0 - agit))
        self.sigma_inh_um = 18.0
        self.fog = np.array(st["fog"], dtype=np.float64) * (1 + 2.5 * age)
        self.fog = self.fog * self.t_rel ** 1.3

        # density scale per layer: calibrate so that nominal Dmax matches the stock
        self.Dscale = np.array([l["dmax"] for l in st["layers"]], dtype=np.float64) * 1.6
        Ehigh = np.array([10 ** (Lc[-1] + 1.2) for Lc in self.Lc])[:, None]
        if self.kind == "slide":
            # reversal: unexposed film keeps all its grains -> maximum dye density
            self.Dscale = np.array([l["dmax"] for l in st["layers"]], dtype=np.float64)
        for _ in range(4 if self.kind != "slide" else 0):
            Dh = self.uniform_density(Ehigh, nominal=True)[:, 0]
            target = np.array([l["dmax"] for l in st["layers"]])
            self.Dscale *= target / np.maximum(Dh, 1e-3)

        # raw (un-inhibited) density LUT used to compute released DIR inhibitor
        self.raw_u = np.linspace(-6.0, 4.5, 512)
        mu = self._raw_class_means(np.tile(10 ** self.raw_u, (L, 1)))
        dev = mu.sum(axis=1)                                        # L x N
        if self.kind == "slide":
            dev = self.Dscale[:, None] - dev                        # developed silver
        self.raw_frac = (dev / self.Dscale[:, None]).astype(np.float32)
        self.I_ref = np.array([np.interp(0.0, self.raw_u, self.raw_frac[j]) for j in range(L)])
        self.dir_ready = True

        # ------------------------------------------------ 5. grain calibration
        gsize = float(p["grain_size"])
        gamt = float(p["grain_amount"]) * (1.0 + 0.35 * age)
        u = np.linspace(-3, 3.5, 300)
        Er = np.tile(10 ** u, (L, 1))
        mu = self.uniform_class_means(Er)          # L x K x N
        Dl = mu.sum(axis=1)
        self.kgrain = []
        for j, l in enumerate(st["layers"]):
            dref = 1.0 if self.kind != "slide" else 1.2
            i = int(np.argmin(np.abs(Dl[j] - dref)))
            var_target = (l["rms"] / 1000.0) ** 2 * A48 * gamt ** 2 * gsize ** 2
            ssum = np.sum(self.a[j] * mu[j, :, i])
            self.kgrain.append(self.a[j] * var_target / max(ssum, 1e-6))
        self.cloud_um = [l["cloud"] * gsize for l in st["layers"]]
        self.scatter_um = [l["scatter"] * float(p["diffusion"]) for l in st["layers"]]

        # ------------------------------------------------ 6. dyes
        if self.kind in ("neg", "slide"):
            mains, unws = zip(*[_dye_spectrum(d) for d in st["dyes"]])
            self.dye_main = np.stack(mains, 0)
            self.dye_unw = np.stack(unws, 0)
            self.mask = st.get("mask", 0.0)
            self.dref = np.array([l["dmax"] for l in st["layers"]])
            base = np.full(sp.NW, st["base"])
            # constant part of the masking: unwanted absorptions compensated by colour couplers
            self.base_spec = base + self.mask * (self.dref[:, None] * self.dye_unw).sum(0)
            self.dye_eff = self.dye_main + (1.0 - self.mask) * self.dye_unw
        if self.kind == "neg":
            pp = COLOR_PAPER
            self.paper_S = np.stack([sp.skew_gauss(*s) for s in pp["sens"]], 1)
            self.enlarger = sp.ILLUMINANTS["halogen"]
            self.paper_SE = self.paper_S * self.enlarger[:, None]
            self.paper_SE /= self.paper_SE.sum(0, keepdims=True)
            pm, pu = zip(*[_dye_spectrum(d) for d in pp["dyes"]])
            self.paper_dyes = np.stack(pm, 0) + np.stack(pu, 0)
            self.paper_dmin = pp["dmin"]
            self.paper_dmax = np.full(3, pp["dmax"] * float(p["paper_dmax"]))
            self.paper_gamma = np.full(3, 1.2 * st["paper_gamma"] * float(p["print_contrast"]))
            self.paper_white = (10 ** (-self.paper_dmin * self.paper_dyes.sum(0))) @ sp.SPEC2RGB
            self._calibrate_paper()
        elif self.kind == "bw":
            self.paper_dmin = BW_PAPER["dmin"]
            self.paper_dmax = BW_PAPER["dmax"] * float(p["paper_dmax"])
            self.paper_gamma = 1.2 * st["paper_gamma"] * float(p["print_contrast"])
        else:
            self._calibrate_slide()

        # ------------------------------------------------ 7. print balance
        self._balance()

    # ------------------------------------------------------------------ system calibration
    def _calibrate_paper(self):
        """Match the paper to the negative the way a lab line is set up: per-layer paper
        contrast and dye load are trimmed so a grey scale exposed under the film's design
        illuminant prints neutral from deep shadow to highlight, with a neutral black."""
        stops = np.array([-3.0, -1.5, 0.0, 1.5, 3.0])
        E = np.tile(2 ** stops, (self.L, 1))
        Dn = self.uniform_density(E).T
        g0, d0 = self.paper_gamma.copy(), self.paper_dmax.copy()
        target = 0.18
        x0 = np.log10(np.maximum(np.exp(-LOG10 * (self.base_spec[None] + Dn[2:3] @ self.dye_eff))
                                 @ self.paper_SE, 1e-9))[0]

        def unpack(x):
            g = g0 * np.exp(np.array([x[0], 0.0, x[1]]))
            d = d0 * np.exp(np.array([x[2], 0.0, x[3]]))
            return g, d, x[4:7]

        def resid(x):
            g, d, b = unpack(x)
            self.paper_gamma, self.paper_dmax = g, d
            rgb = np.maximum(self.densities_to_rgb(Dn, bal=b), 1e-7)
            r = [np.log(rgb[2] / target)]
            lr = np.log(rgb)
            r.append(2.0 * (lr[:, 0] - lr[:, 1]))
            r.append(2.0 * (lr[:, 2] - lr[:, 1]))
            # neutral paper black
            refl = np.exp(-LOG10 * (d @ self.paper_dyes)) @ sp.SPEC2RGB / self.paper_white
            lb = np.log(np.maximum(refl, 1e-7))
            r.append(np.array([lb[0] - lb[1], lb[2] - lb[1]]))
            r.append(0.3 * x[:4])           # stay close to the physical paper
            return np.concatenate([np.atleast_1d(v) for v in r])

        sol = least_squares(resid, np.concatenate([np.zeros(4), -x0]))
        g, d, b = unpack(sol.x)
        self.paper_gamma, self.paper_dmax = g, d
        self.b_cal = b

    def _calibrate_slide(self):
        """Neutral black (dye load per layer) and white point at the film's Dmin."""
        # The emulsion designer balances layer speed/contrast and dye load so that a
        # grey scale reproduces neutral on the light box. We emulate that design step.
        stops = np.array([-3.0, -1.5, 0.0, 1.0, 2.0, 3.0])
        E = np.concatenate([np.tile(2 ** stops, (self.L, 1)),
                            np.full((self.L, 1), 1e-4), np.full((self.L, 1), 1e3)], axis=1)
        base = self.dye_eff.copy()

        def apply(x):
            self.layer_trim = [(math.exp(x[0]), x[2]), (1.0, 0.0), (math.exp(x[1]), x[3])]
            s = np.exp(np.array([x[4], 0.0, x[5]]))
            self.dye_eff = base * s[:, None]

        def resid(x):
            apply(x)
            D = self.uniform_density(E).T
            T = np.exp(-LOG10 * (self.base_spec[None] + D @ self.dye_eff)) @ sp.SPEC2RGB
            lt = np.log(np.maximum(T, 1e-9))
            lt = lt - lt[-1:]                       # white point at Dmin
            n = len(stops)
            r = [lt[:n, 0] - lt[:n, 1], lt[:n, 2] - lt[:n, 1],
                 0.6 * np.array([lt[n, 0] - lt[n, 1], lt[n, 2] - lt[n, 1]]), 0.15 * x]
            return np.concatenate(r)

        sol = least_squares(resid, np.zeros(6), diff_step=1e-3)
        apply(sol.x)
        Dw = self.uniform_density(E[:, -1:])[:, 0]
        Dk = self.uniform_density(E[:, -2:-1])[:, 0]
        self.slide_white = np.exp(-LOG10 * (self.base_spec + Dw @ self.dye_eff)) @ sp.SPEC2RGB
        # scanner levels: per-channel black and white points (as any slide scanner sets)
        self.slide_black = np.exp(-LOG10 * (self.base_spec + Dk @ self.dye_eff)) @ sp.SPEC2RGB
        kn = self.slide_black / self.slide_white
        self.slide_black_lum = float(0.2126 * kn[0] + 0.7152 * kn[1] + 0.0722 * kn[2])
        # scanner per-channel midtone curves: neutral from mid-grey to the highlights
        self.slide_gamma = np.ones(3)
        Dt = self.uniform_density(np.tile(np.array([1.0, 4.0]), (self.L, 1))).T
        rgb = np.maximum(self.densities_to_rgb(Dt, bal=np.ones(3)), 1e-6)
        lr = np.log(rgb[1] / rgb[0])
        self.slide_gamma = np.clip(lr[1] / lr, 0.6, 1.6)
        self.slide_pivot = rgb[0]

    # ------------------------------------------------------------------ chemistry
    def class_tables(self, E, j):
        """p (developable fraction) and q (development rate factor) per class for layer j."""
        u = np.log10(np.maximum(E, 1e-6)).astype(np.float32)
        if self.layer_trim is not None:
            g, o = self.layer_trim[j]
            u = (u * g + o).astype(np.float32)
        lut = UniformLUT(u, self.lut_u[0], self.lut_u[-1], self.lut_u.size)
        P = np.empty((K_CLASSES,) + E.shape, np.float32)
        Q = np.empty_like(P)
        for c in range(K_CLASSES):
            P[c] = lut(self.lut_p[j, c])
            Q[c] = lut(self.lut_q[j, c])
        return P, Q

    def develop(self, E, spatial=False, px_um=10.0):
        """Reaction–diffusion development. E: (L, ...) exposures. Returns T (L, ...): the
        effective development time field (1.0 = nominal, uniform, unexhausted)."""
        L = self.L
        shp = E.shape[1:]
        Dpot, Q = [], []
        for j in range(L):
            P, Qj = self.class_tables(E[j], j)
            wj = (self.Dscale[j] * self.w[j]).astype(np.float32).reshape((-1,) + (1,) * len(shp))
            Dpot.append(P * wj)
            Q.append(Qj)
        Dpot = np.stack(Dpot)            # L x K x ...
        Q = np.stack(Q)
        D = np.zeros_like(Dpot)
        T = np.zeros((L,) + shp, np.float32)
        C = np.ones(shp, np.float32)
        n = CHEM_STEPS
        dt = self.t_rel / n
        if spatial:
            s_dev = self.sigma_dev_um / px_um / math.sqrt(n)
        for _ in range(n):
            T += C[None] * dt
            Dn = Dpot * (1.0 - np.exp(-self.k_dev * Q * T[:, None]))
            dD = (Dn - D).sum(axis=1)                         # L x ...
            D = Dn
            C = C - self.alpha * dD.sum(axis=0) + self.replenish * (1.0 - C) * dt
            C = np.clip(C, 0.03, 1.0)
            if spatial:
                C = blur(C, s_dev)
        return T

    def dir_exposure(self, E, spatial=False, px_um=10.0):
        """DIR couplers: inhibitor released in proportion to the density each layer forms,
        diffusing laterally (sigma ~ 18 um) and into neighbouring layers, where it lowers
        the effective exposure. Gives inter-image colour saturation and edge acutance."""
        if not self.dir_ready:
            return E
        L = self.L
        I0, I = [], []
        for i in range(L):
            u = np.log10(np.maximum(E[i], 1e-6)).astype(np.float32)
            Ii = UniformLUT(u, self.raw_u[0], self.raw_u[-1], self.raw_u.size)(self.raw_frac[i])
            I0.append(Ii)
            I.append(blur(Ii, self.sigma_inh_um / px_um) if spatial else Ii)
        out = np.empty_like(E)
        for j in range(L):
            acc = np.zeros_like(I[0])
            for i in range(L):
                if self.X_dir[i, j] != 0:
                    acc += np.float32(self.X_dir[i, j]) * (I[i] - I[j])
            if spatial and self.X_self > 0:
                acc += np.float32(self.X_self) * (I[j] - I0[j])
            out[j] = E[j] * np.power(np.float32(10.0), -acc)
        return out

    def uniform_class_means(self, E, nominal=False):
        """Mean density per class for uniform exposure fields. E: (L, N). -> (L, K, N)"""
        return self._raw_class_means(self.dir_exposure(E))

    def _raw_class_means(self, E):
        T = self.develop(E)
        out = np.zeros((self.L, K_CLASSES, E.shape[1]))
        for j in range(self.L):
            P, Q = self.class_tables(E[j], j)
            f = 1.0 - np.exp(-self.k_dev * Q * T[j][None])
            if self.kind == "slide":
                out[j] = self.Dscale[j] * self.w[j][:, None] * (1.0 - P * f)
            else:
                out[j] = self.Dscale[j] * self.w[j][:, None] * P * f
        return out

    def uniform_density(self, E, nominal=False):
        mu = self.uniform_class_means(E)
        D = mu.sum(axis=1)
        if self.kind == "slide":
            return D
        return D + self.fog[:, None]

    # ------------------------------------------------------------------ output
    def densities_to_rgb(self, D, bal=None):
        """D: (N, L) layer densities -> (N, 3) display-linear sRGB."""
        bal = self.bal if bal is None else bal
        dt = D.dtype
        f = lambda a: np.asarray(a).astype(dt, copy=False)   # noqa: E731  (float32 fast path)
        nl = dt.type(-LOG10)
        if self.kind == "neg":
            spec = f(self.base_spec)[None] + D @ f(self.dye_eff)
            T = np.exp(nl * spec)
            logH = np.log10(np.maximum(T @ f(self.paper_SE), dt.type(1e-9))) + f(bal)[None]
            Dp = self._paper_curve(logH).astype(dt, copy=False)
            refl = np.exp(nl * (Dp @ f(self.paper_dyes)))
            return (refl @ f(sp.SPEC2RGB)) / f(self.paper_white)[None]
        if self.kind == "slide":
            spec = f(self.base_spec)[None] + D @ f(self.dye_eff)
            T = np.exp(nl * spec)
            rgb = T @ f(sp.SPEC2RGB)
            k, w, kl = self.slide_black, self.slide_white, self.slide_black_lum
            rgb = kl + (rgb - k[None]) / (w - k)[None] * (1.0 - kl)
            pv = f(self.slide_pivot)[None]
            hi = pv * np.power(np.maximum(rgb, dt.type(1e-7)) / pv, f(self.slide_gamma)[None])
            rgb = np.where(rgb > pv, hi, rgb)
            return rgb * f(bal)[None]
        # B&W
        logH = -D[:, :1] + bal[None]
        Dp = self._paper_curve(logH)
        g = 10 ** (-(Dp - self.paper_dmin))
        t = float(self.p["bw_tone"])
        expo = 1.0 + t * np.array([-0.035, 0.0, 0.07])
        return np.power(np.clip(g, 1e-6, 1), expo[None])

    def _paper_curve(self, logH):
        rng = self.paper_dmax - self.paper_dmin
        k = 4.0 * self.paper_gamma / rng
        return self.paper_dmin + rng / (1.0 + np.exp(-k * logH))

    def _balance(self):
        p = self.p
        L = self.L
        E_ref = np.ones((L, 1))
        E_scene = (self.M_exp @ np.ones(3))[:, None] * self.age_gain[:, None]
        D_ref = self.uniform_density(E_ref)[:, 0]
        D_sc = self.uniform_density(E_scene)[:, 0]
        target = 0.18 * 2 ** float(p["print_exposure"])
        a = float(p["auto_neutral"])
        if self.kind == "slide":
            def gains(Dg):
                rgb = self.densities_to_rgb(Dg[None], bal=np.ones(3))[0]
                return rgb
            rgb_ref = gains(D_ref)
            rgb_sc = gains(D_sc)
            lum = lambda c: 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
            g_neutral = lum(rgb_sc) / np.maximum(rgb_sc, 1e-6)
            g = g_neutral ** a
            g *= 2 ** float(p["print_exposure"])
            w = float(p["print_warm"]); t = float(p["print_tint"]); cy = float(p["print_cyan"])
            g *= 10 ** (0.04 * np.array([w - cy, -t, -w]))
            self.bal = g
            return

        def solve(Dg):
            if self.kind == "bw":
                f = lambda b: np.log(self.densities_to_rgb(Dg[None], bal=b)[0, :1] / target)
                return least_squares(f, x0=np.array([Dg[0] - 0.6])).x
            f = lambda b: np.log(np.maximum(self.densities_to_rgb(Dg[None], bal=b)[0], 1e-6) / target)
            x0 = np.log10(np.maximum(np.exp(-LOG10 * (self.base_spec[None] + Dg[None] @ self.dye_eff)) @ self.paper_SE, 1e-9))[0]
            return least_squares(f, x0=-x0).x

        b_ref = solve(D_ref)
        b_sc = solve(D_sc) if a > 0 else b_ref
        b = b_ref + a * (b_sc - b_ref)
        if self.kind == "neg":
            w = float(p["print_warm"]); t = float(p["print_tint"]); cy = float(p["print_cyan"])
            b = b + 0.04 * np.array([cy, t, w])
        self.bal = b

    # ------------------------------------------------------------------ curves for UI
    def characteristic_curves(self):
        u = np.linspace(-3, 3.5, 140)
        E = np.tile(10 ** u, (self.L, 1))
        return u, self.uniform_density(E)


# =============================================================================
# image processing
# =============================================================================
class Engine:
    def __init__(self):
        self._cache_key = None
        self._model = None

    def model(self, params):
        key = tuple(sorted((k, v) for k, v in params.items() if k != "seed"))
        if key != self._cache_key:
            self._model = FilmModel(params)
            self._cache_key = key
        return self._model

    @staticmethod
    def px_um(params, shape, full_long_side=None):
        long_mm = FORMATS.get(params.get("format"), 36.0)
        n = full_long_side if full_long_side else max(shape[:2])
        return long_mm * 1000.0 / n

    @staticmethod
    def _process_digital(rgb, p, meter_gain, prog, white_level, source_raw, ev_mask, frame):
        """"None" stock: no film at all. Only exposure, the manual edits (light, colour, local
        tone, dodge & burn, lens) and the RAW base rendering, then straight to display."""
        prog(0.2, "Applying edits (no film simulation)")
        H, W, _ = rgb.shape
        gain = meter_gain * 2 ** float(p["exposure_ev"]) / 0.18
        flat = np.maximum(rgb.reshape(-1, 3), 0.0)
        from .edits import local_adjust, lens_optics
        img2 = lens_optics(flat.reshape(H, W, 3), p, frame)
        flat = local_adjust(img2, p, gain, ev_mask, frame).reshape(-1, 3)
        flat = scene_adjust(flat, p, gain, source_raw)
        out = np.clip(flat * (gain * 0.18), 0.0, 1.0).reshape(H, W, 3).astype(np.float32)
        prog(1.0, "Done")
        return out

    def process(self, rgb, params, meter_gain, px_um, progress=None, full_long_side=None,
                white_level=None, source_raw=False, ev_mask=None, frame=None):
        """rgb: (H, W, 3) linear sRGB float32 (scene referred). Returns display-linear sRGB."""
        def prog(x, msg):
            if progress:
                progress(x, msg)

        p = dict(DEFAULTS)
        p.update(params)
        if STOCKS.get(p["stock"], {}).get("kind") == "none":
            return self._process_digital(rgb, p, meter_gain, prog, white_level, source_raw, ev_mask, frame)
        prog(0.02, "Compiling film model")
        m = self.model(p)
        H, W, _ = rgb.shape
        L = m.L
        rng = np.random.default_rng(int(p["seed"]))
        A_pix = px_um * px_um

        # ---------------------------------------------- 1. exposure
        prog(0.06, "Spectral exposure")
        gain = meter_gain * 2 ** float(p["exposure_ev"]) / 0.18
        flat = np.maximum(rgb.reshape(-1, 3), 0.0)
        # Digital files clip light sources a few stops above grey; on film they sit 8-12
        # stops higher and drive halation/bloom. Re-expand the clipped highlights.
        hx = float(p["highlight_expand"])
        if hx > 0:
            wl = white_level if white_level is not None else white_level_of(rgb)
            if wl > 0:
                Mx = flat.max(axis=1)
                t = np.clip((Mx / wl - 0.9) / 0.1, 0.0, 1.0)
                wgt = (t * t * (3 - 2 * t)).reshape(H, W)          # smoothstep
                # smooth in space too: noise around the clip edge must not turn into speckles
                from scipy import ndimage as _nd
                wgt = _nd.gaussian_filter(wgt, max(1.0, max(H, W) / 700.0)).reshape(-1)
                flat = flat * (1.0 + wgt * np.float32(2.0 ** (3.5 * hx) - 1.0))[:, None]
        from .edits import local_adjust, lens_optics
        img2 = lens_optics(flat.reshape(H, W, 3), p, frame)
        flat = local_adjust(img2, p, gain, ev_mask, frame).reshape(-1, 3)
        flat = scene_adjust(flat, p, gain, source_raw)
        E = (flat @ (m.M_exp.T * gain)).astype(np.float32)
        E = E.reshape(H, W, L).transpose(2, 0, 1).copy()
        E *= m.age_gain[:, None, None]
        del flat

        # ---------------------------------------------- 2. halation + scatter
        prog(0.12, "Halation and emulsion scattering")
        hstr = m.st["halation"] * float(p["halation"])
        hrad = m.st["halation_um"] * float(p["halation_radius"]) / px_um
        src = E[0].copy()
        if hstr > 0:
            halo = (0.3 * blur(src, 0.35 * hrad) + 0.4 * blur(src, 0.7 * hrad)
                    + 0.3 * blur(src, 1.4 * hrad))
        bl = 0.012 * float(p["bloom"])
        for j in range(L):
            Ej = blur(E[j], m.scatter_um[j] / px_um / 2.0)
            if bl > 0:
                Ej = (1 - bl) * Ej + bl * blur(E[j], 350.0 / px_um)
            if hstr > 0:
                frac = 1.0 if j == 0 else (0.22 if j == 1 else 0.0)
                if L == 1:
                    frac = 0.6
                Ej = Ej + hstr * frac * halo
            E[j] = Ej
        del src

        # ---------------------------------------------- 3+4. development chemistry
        prog(0.18, "DIR couplers (inter-image effect)")
        E = m.dir_exposure(E, spatial=True, px_um=px_um)
        prog(0.22, "Development chemistry simulation")
        f = math.sqrt(H * W / MAX_CHEM_PIXELS)
        f = max(1.0, f, CHEM_MIN_PX_UM / px_um)
        ch, cw = max(8, int(round(H / f))), max(8, int(round(W / f)))
        E_low = np.stack([downsample(E[j], ch, cw) for j in range(L)])
        T_low = m.develop(E_low, spatial=True, px_um=px_um * (H / ch))
        del E_low

        # ---------------------------------------------- 5. grain + density
        dens = np.empty((L, H, W), np.float32)
        for j in range(L):
            prog(0.35 + 0.4 * j / L, f"Grain and density (layer {j + 1}/{L})")
            T = resize_linear(T_low[j], H, W)
            P, Q = m.class_tables(E[j], j)
            acc = np.zeros((H, W), np.float32)
            noise = np.zeros((H, W), np.float32)
            for c in range(K_CLASSES):
                fdev = 1.0 - np.exp(-m.k_dev * Q[c] * T)
                if m.kind == "slide":
                    mu = (m.Dscale[j] * m.w[j][c]) * (1.0 - P[c] * fdev)
                else:
                    mu = (m.Dscale[j] * m.w[j][c]) * P[c] * fdev
                if c == 0 and m.kind != "slide":
                    mu = mu + m.fog[j]
                mu = mu.astype(np.float32)
                k = float(m.kgrain[j][c])
                lam = mu * (A_pix / k)                       # expected grains in a pixel
                n = _sample_counts(rng, lam)
                dn = (n - lam) * (k / A_pix)                 # density fluctuation
                cloud_px = m.cloud_um[j] * math.sqrt(m.a[j][c]) / px_um / 2.0
                if cloud_px >= 0.3:
                    # spreading over the dye-cloud keeps total density (normalised kernel)
                    dn = ndimage.gaussian_filter(dn, cloud_px, mode="reflect", truncate=3.0)
                noise += dn
                acc += mu
            del P, Q, T
            dens[j] = acc + noise
        del E

        # ---------------------------------------------- 6+7. dyes, print, view
        prog(0.8, "Spectral printing / projection")
        out = np.empty((H * W, 3), np.float32)
        Dflat = dens.reshape(L, -1)
        chunk = 400_000
        for s in range(0, H * W, chunk):
            out[s:s + chunk] = m.densities_to_rgb(np.ascontiguousarray(Dflat[:, s:s + chunk].T))
        del dens
        out = out.reshape(H, W, 3)

        # scanner sharpening (unsharp on luminance)
        amt = float(p["scan_sharpen"])
        if amt > 0:
            Y = out @ np.array([0.2126, 0.7152, 0.0722], np.float32)
            detail = Y - ndimage.gaussian_filter(Y, 1.2, mode="reflect")
            out += amt * detail[..., None]
        # scanner black point: where the scan operator sets black (linear, 0 = off)
        bp = float(p.get("scan_black", 0.0))
        if bp > 0:
            out = (out - np.float32(bp)) / np.float32(1.0 - bp)
        out = gamut_map(out)
        prog(1.0, "Done")
        return np.clip(out, 0.0, 1.5)


RAW_CONTRAST = 1.22     # base rendering a camera applies to its JPEGs, missing from RAW
RAW_SATURATION = 1.15


def scene_adjust(flat, p, gain, source_raw=False):
    """Scene-side adjustments applied before the light reaches the film, the way a
    photographer would change the light or the camera white balance:
    temperature / tint (white balance), saturation and scene contrast. Working on the
    scene keeps the film's own toe, shoulder and colour behaviour intact."""
    lum = np.array([0.2126, 0.7152, 0.0722], np.float32)
    t, g = float(p.get("temperature", 0.0)), float(p.get("tint", 0.0))
    if t or g:
        wb = np.array([2.0 ** (0.12 * t), 2.0 ** (-0.10 * g), 2.0 ** (-0.12 * t)], np.float32)
        wb /= wb @ lum                      # keep luminance
        flat = flat * wb[None]
    sat = float(p.get("saturation", 1.0)) * (RAW_SATURATION if source_raw else 1.0)
    if sat != 1.0:
        Y = (flat @ lum)[:, None]
        flat = np.maximum(Y + sat * (flat - Y), 0.0)
    con = float(p.get("contrast", 1.0)) * (RAW_CONTRAST if source_raw else 1.0)
    if con != 1.0:
        Y = np.maximum(flat @ lum, 1e-7) * np.float32(gain)     # 1.0 == metered grey
        flat = flat * np.power(Y, np.float32(con - 1.0))[:, None]
    return flat


def white_level(rgb):
    return white_level_of(rgb)


def white_level_of(rgb):
    """Sensor clip level of the file, used for highlight re-expansion, or 0.0 when nothing
    is clipped. Clipping shows up as a plateau of pixels sitting at the file's maximum; a bright
    but unclipped area (an overcast sky) has no plateau and must not be expanded."""
    M = rgb[::2, ::2].max(axis=2)
    mx = float(M.max())
    if mx <= 0:
        return 0.0
    # A real clip is a SPIKE in the histogram: many pixels at (almost) exactly the maximum.
    # A smooth bright sky also has pixels near its maximum, but spread out evenly, so compare
    # the density of the top 0.3% band with the density of the band just below it.
    top = float((M >= 0.997 * mx).mean())
    below = float(((M >= 0.97 * mx) & (M < 0.997 * mx)).mean())
    d_top, d_below = top / 0.003, below / 0.027
    return mx if (top > 2e-4 and d_top > 5.0 * d_below) else 0.0


def gamut_map(rgb):
    """Bring out-of-gamut colours (negative channels) back towards their luminance,
    keeping hue and lightness instead of hard clipping."""
    Y = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    mn = rgb.min(axis=-1)
    bad = mn < 0
    if bad.any():
        Yb = np.maximum(Y[bad], 1e-6)[:, None]
        t = Yb / (Yb - mn[bad][:, None])
        rgb[bad] = Yb + t * (rgb[bad] - Yb)
    return rgb


def _sample_counts(rng, lam):
    """Poisson sampling of grain counts, Gaussian approximation for large means."""
    lam = np.maximum(lam, 0.0)
    big = lam > 40.0
    if big.all():
        return lam + np.sqrt(lam) * rng.standard_normal(lam.shape, dtype=np.float32)
    out = rng.poisson(np.where(big, 0.0, lam)).astype(np.float32)
    if big.any():
        z = rng.standard_normal(int(big.sum()), dtype=np.float32)
        out[big] = lam[big] + np.sqrt(lam[big]) * z
    return out
