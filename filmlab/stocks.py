"""Film stock, paper and preset definitions.

The numbers are modelled on the *kind* of data published in manufacturer datasheets
(spectral sensitivity peaks, characteristic-curve gamma / Dmax, diffuse RMS granularity
measured with a 48 um aperture, base+fog). Stock names are generic: they describe a
family of emulsions, they are not copies of any specific commercial product.

Layer order for colour stocks is always [red-sensitive -> cyan dye,
green-sensitive -> magenta dye, blue-sensitive -> yellow dye].
"""

# ----------------------------------------------------------------------------- stocks
STOCKS = {
    "none": dict(
        name="None — no film simulation: your photo with your edits only",
        kind="none", iso=0,
    ),
    "portrait400": dict(
        name="Portrait 400 — colour negative, wide latitude, warm skin tones",
        kind="neg", iso=400, balance="daylight",
        layers=[
            dict(sens=(648, 24, 20), dmax=2.15, gamma=0.60, toe=1.30, r=3, rms=11, cloud=7.0, scatter=6.0),
            dict(sens=(549, 30, 26), dmax=2.45, gamma=0.62, toe=1.30, r=3, rms=11, cloud=6.5, scatter=4.5),
            dict(sens=(452, 28, 22), dmax=2.60, gamma=0.64, toe=1.25, r=3, rms=12, cloud=6.0, scatter=3.2),
        ],
        dyes=[dict(main=(688, 60, 42), unw=[(0.10, 545, 40), (0.07, 440, 35)]),
              dict(main=(552, 34, 40), unw=[(0.22, 445, 30), (0.04, 650, 40)]),
              dict(main=(450, 28, 40), unw=[(0.05, 540, 35)])],
        mask=0.85, base=0.08, fog=[0.05, 0.06, 0.08],
        dir_self=0.22, dir_cross=[[0, 0.18, 0.10], [0.20, 0, 0.18], [0.10, 0.22, 0]],
        halation=0.025, halation_um=110, paper_gamma=2.55,
    ),
    "portrait160": dict(
        name="Portrait 160 — fine-grain colour negative, delicate colours",
        kind="neg", iso=160, balance="daylight",
        layers=[
            dict(sens=(646, 22, 20), dmax=2.10, gamma=0.58, toe=1.25, r=3, rms=8, cloud=5.0, scatter=4.5),
            dict(sens=(550, 29, 25), dmax=2.40, gamma=0.60, toe=1.25, r=3, rms=8, cloud=4.6, scatter=3.4),
            dict(sens=(452, 27, 22), dmax=2.55, gamma=0.62, toe=1.20, r=3, rms=9, cloud=4.2, scatter=2.5),
        ],
        dyes=[dict(main=(688, 60, 42), unw=[(0.10, 545, 40), (0.07, 440, 35)]),
              dict(main=(552, 34, 40), unw=[(0.22, 445, 30), (0.04, 650, 40)]),
              dict(main=(450, 28, 40), unw=[(0.05, 540, 35)])],
        mask=0.85, base=0.07, fog=[0.04, 0.05, 0.06],
        dir_self=0.25, dir_cross=[[0, 0.16, 0.08], [0.18, 0, 0.16], [0.08, 0.20, 0]],
        halation=0.02, halation_um=100, paper_gamma=2.5,
    ),
    "vivid100": dict(
        name="Vivid 100 — highly saturated colour negative, very fine grain",
        kind="neg", iso=100, balance="daylight",
        layers=[
            dict(sens=(642, 20, 17), dmax=2.35, gamma=0.72, toe=1.10, r=3, rms=7, cloud=4.0, scatter=4.0),
            dict(sens=(548, 25, 22), dmax=2.60, gamma=0.74, toe=1.10, r=3, rms=7, cloud=3.8, scatter=3.0),
            dict(sens=(448, 24, 20), dmax=2.75, gamma=0.76, toe=1.05, r=3, rms=8, cloud=3.5, scatter=2.2),
        ],
        dyes=[dict(main=(690, 55, 40), unw=[(0.08, 545, 40), (0.05, 440, 35)]),
              dict(main=(550, 30, 36), unw=[(0.18, 445, 30), (0.03, 650, 40)]),
              dict(main=(448, 26, 36), unw=[(0.04, 540, 35)])],
        mask=0.9, base=0.07, fog=[0.04, 0.04, 0.05],
        dir_self=0.12, dir_cross=[[0, 0.34, 0.20], [0.36, 0, 0.32], [0.20, 0.38, 0]],
        halation=0.02, halation_um=100, paper_gamma=2.7,
    ),
    "consumer200": dict(
        name="Consumer 200 — amateur colour negative, warm golden yellows, rich greens",
        kind="neg", iso=200, balance="daylight",
        layers=[
            dict(sens=(640, 26, 22), dmax=2.05, gamma=0.66, toe=1.20, r=3, rms=10, cloud=6.5, scatter=5.5),
            dict(sens=(544, 31, 28), dmax=2.35, gamma=0.68, toe=1.20, r=3, rms=10, cloud=6.0, scatter=4.2),
            dict(sens=(458, 30, 24), dmax=2.40, gamma=0.62, toe=1.10, r=3, rms=11, cloud=5.5, scatter=3.0),
        ],
        dyes=[dict(main=(680, 62, 45), unw=[(0.12, 545, 40), (0.08, 440, 35)]),
              dict(main=(548, 36, 42), unw=[(0.26, 445, 30), (0.05, 650, 40)]),
              dict(main=(452, 30, 42), unw=[(0.06, 540, 35)])],
        mask=0.75, base=0.09, fog=[0.06, 0.07, 0.10],
        dir_self=0.18, dir_cross=[[0, 0.22, 0.10], [0.24, 0, 0.12], [0.08, 0.16, 0]],
        halation=0.03, halation_um=120, paper_gamma=2.65,
    ),
    "cine500t": dict(
        name="Cine 500T no-remjet — tungsten motion-picture negative, strong red halation",
        kind="neg", iso=500, balance="tungsten",
        layers=[
            dict(sens=(645, 22, 20), dmax=2.00, gamma=0.56, toe=1.40, r=3, rms=13, cloud=7.5, scatter=6.5),
            dict(sens=(548, 28, 25), dmax=2.30, gamma=0.58, toe=1.40, r=3, rms=13, cloud=7.0, scatter=5.0),
            dict(sens=(450, 27, 22), dmax=2.45, gamma=0.60, toe=1.35, r=3, rms=14, cloud=6.5, scatter=3.5),
        ],
        dyes=[dict(main=(690, 58, 42), unw=[(0.10, 545, 40), (0.07, 440, 35)]),
              dict(main=(552, 34, 40), unw=[(0.22, 445, 30), (0.04, 650, 40)]),
              dict(main=(450, 28, 40), unw=[(0.05, 540, 35)])],
        mask=0.85, base=0.09, fog=[0.07, 0.08, 0.10],
        dir_self=0.20, dir_cross=[[0, 0.22, 0.12], [0.24, 0, 0.20], [0.12, 0.24, 0]],
        halation=0.22, halation_um=150, paper_gamma=2.5,
    ),
    "slide50": dict(
        name="Vivid Slide 50 — reversal film, high contrast and saturation",
        kind="slide", iso=50, balance="daylight",
        layers=[
            dict(sens=(640, 20, 16), dmax=3.40, gamma=1.65, toe=1.22, r=3, rms=9, cloud=4.0, scatter=3.8),
            dict(sens=(547, 24, 20), dmax=3.50, gamma=1.70, toe=1.22, r=3, rms=9, cloud=3.8, scatter=2.8),
            dict(sens=(448, 22, 18), dmax=3.50, gamma=1.65, toe=1.22, r=3, rms=9, cloud=3.5, scatter=2.0),
        ],
        dyes=[dict(main=(658, 50, 40), unw=[(0.10, 545, 40), (0.06, 440, 35)]),
              dict(main=(548, 32, 34), unw=[(0.14, 440, 30), (0.03, 650, 40)]),
              dict(main=(445, 26, 34), unw=[(0.05, 540, 35)])],
        base=0.12, fog=[0.02, 0.02, 0.02],
        dir_self=0.10, dir_cross=[[0, 0.42, 0.26], [0.44, 0, 0.40], [0.26, 0.46, 0]],
        halation=0.015, halation_um=90,
    ),
    "slide100": dict(
        name="Natural Slide 100 — reversal film, clean neutral colours",
        kind="slide", iso=100, balance="daylight",
        layers=[
            dict(sens=(645, 22, 18), dmax=3.30, gamma=1.45, toe=1.38, r=3, rms=8, cloud=4.0, scatter=3.8),
            dict(sens=(548, 26, 22), dmax=3.35, gamma=1.47, toe=1.38, r=3, rms=8, cloud=3.8, scatter=2.8),
            dict(sens=(450, 24, 20), dmax=3.35, gamma=1.45, toe=1.38, r=3, rms=8, cloud=3.5, scatter=2.0),
        ],
        dyes=[dict(main=(660, 52, 40), unw=[(0.10, 545, 40), (0.06, 440, 35)]),
              dict(main=(548, 32, 36), unw=[(0.16, 440, 30), (0.03, 650, 40)]),
              dict(main=(446, 26, 36), unw=[(0.05, 540, 35)])],
        base=0.12, fog=[0.02, 0.02, 0.02],
        dir_self=0.12, dir_cross=[[0, 0.24, 0.14], [0.26, 0, 0.22], [0.14, 0.26, 0]],
        halation=0.015, halation_um=90,
    ),
    "bw400": dict(
        name="Classic B&W 400 — cubic-grain black & white, rich tones",
        kind="bw", iso=400, balance="daylight",
        layers=[dict(sens="pan", dmax=2.30, gamma=0.68, toe=1.35, r=3, rms=17, cloud=3.0, scatter=5.0)],
        base=0.25, fog=[0.10],
        dir_self=0.28, dir_cross=[[0]],
        halation=0.02, halation_um=110, paper_gamma=2.4,
    ),
    "bw100": dict(
        name="Fine B&W 100 — tabular-grain black & white, very sharp",
        kind="bw", iso=100, balance="daylight",
        layers=[dict(sens="pan", dmax=2.40, gamma=0.70, toe=1.25, r=3, rms=9, cloud=2.0, scatter=3.5)],
        base=0.22, fog=[0.06],
        dir_self=0.30, dir_cross=[[0]],
        halation=0.015, halation_um=100, paper_gamma=2.4,
    ),
    "bw3200": dict(
        name="B&W 3200 — ultra-fast black & white, pronounced grain",
        kind="bw", iso=3200, balance="daylight",
        layers=[dict(sens="pan_red", dmax=2.10, gamma=0.62, toe=1.50, r=3, rms=26, cloud=4.5, scatter=6.5)],
        base=0.28, fog=[0.18],
        dir_self=0.25, dir_cross=[[0]],
        halation=0.03, halation_um=120, paper_gamma=2.5,
    ),
}

# -------------------------------------------------------------- photographic papers
COLOR_PAPER = dict(
    # spectral sensitivities of an RA-4 type paper (narrow, tuned to negative dyes)
    sens=[(694, 16, 14), (546, 18, 18), (452, 20, 18)],
    # dyes formed in the paper: cyan, magenta, yellow
    dyes=[dict(main=(668, 40, 52), unw=[(0.05, 545, 35), (0.03, 440, 30)]),
          dict(main=(547, 28, 30), unw=[(0.08, 445, 25), (0.02, 650, 35)]),
          dict(main=(440, 24, 30), unw=[(0.03, 540, 30)])],
    dmin=0.06, dmax=2.75,
)
BW_PAPER = dict(dmin=0.05, dmax=2.10)

FORMATS = {
    "35 mm (36×24)": 36.0,
    "Half-frame (24×18)": 24.0,
    "Pocket 110 (17×13)": 17.0,
    "Medium format 6×4.5": 56.0,
    "Medium format 6×6": 56.0,
    "Medium format 6×7": 70.0,
    "Large format 4×5 inch": 127.0,
}

# -------------------------------------------------------------- default parameters
DEFAULTS = dict(
    stock="portrait400",
    format="35 mm (36×24)",
    exposure_ev=0.0,
    contrast=1.0,
    saturation=1.0,
    temperature=0.0,
    tint=0.0,
    highlights=0.0,
    shadows=0.0,
    vignette=0.0,
    lens_distortion=0.0,
    lens_ca=0.0,
    lens_soft=0.0,
    lens_swirl=0.0,
    lens_glow=0.0,
    lens_veil=0.0,
    lens_flare=0.0,
    lens_fringe=0.0,
    meter_mode="matrix",
    scene_light="daylight",
    lens_filter="none",
    push=0.0,
    agitation=0.5,
    adjacency=1.0,
    dir_strength=1.0,
    grain_amount=1.0,
    grain_size=1.0,
    halation=1.0,
    halation_radius=1.0,
    highlight_expand=1.0,
    bloom=1.0,
    diffusion=1.0,
    aging=0.0,
    print_contrast=1.0,
    print_exposure=0.0,
    print_warm=0.0,
    print_tint=0.0,
    print_cyan=0.0,
    auto_neutral=0.85,
    paper_dmax=1.0,
    bw_tone=0.0,
    scan_sharpen=0.25,
    scan_black=0.0,
    seed=7,
)

# ---------------------------------------------------------------------- presets
PRESETS = {
    "None — no film simulation": dict(stock="none"),
    "Portrait 400 — daylight": dict(stock="portrait400"),
    "Portrait 400 — overexposed +1 (pastel)": dict(stock="portrait400", exposure_ev=1.0, print_exposure=-0.2),
    "Portrait 160 — fine studio": dict(stock="portrait160"),
    "Portrait 400 — medium format 6×7": dict(stock="portrait400", format="Medium format 6×7"),
    "Consumer 200 — nostalgic summer": dict(stock="consumer200", print_warm=0.8),
    "Vivid 100 — saturated landscape": dict(stock="vivid100"),
    "Cine 500T — night, neon": dict(stock="cine500t", scene_light="tungsten", halation=1.0),
    "Cine 500T — in daylight (cool)": dict(stock="cine500t", auto_neutral=0.4),
    "Vivid Slide 50 — punchy landscape": dict(stock="slide50", exposure_ev=-0.3),
    "Natural Slide 100": dict(stock="slide100"),
    "Portrait 400 — rich & punchy": dict(stock="portrait400", contrast=1.25, saturation=1.2, print_contrast=1.1),
    "Vivid 100 — overcast day boost": dict(stock="vivid100", contrast=1.35, saturation=1.25, temperature=0.8),
    "B&W 400 — classic street": dict(stock="bw400", print_contrast=1.1),
    "B&W 400 — red filter, dramatic sky": dict(stock="bw400", lens_filter="red", print_contrast=1.15),
    "B&W 100 — stand development (high acutance)": dict(stock="bw100", agitation=0.05, adjacency=2.2),
    "B&W 3200 — push +2, night": dict(stock="bw3200", push=2.0, print_contrast=1.1),
    "Expired film ~2003": dict(stock="consumer200", aging=0.7, auto_neutral=0.5, print_warm=0.4),
    "Pocket 110 — lo-fi nostalgia": dict(stock="consumer200", format="Pocket 110 (17×13)", aging=0.3, halation=1.6),
}

LENS_FILTERS = {
    "none": "No filter",
    "yellow": "Yellow (#8) — darker sky",
    "orange": "Orange (#21) — high contrast",
    "red": "Red (#25) — dramatic sky",
    "green": "Green (#11) — skin, foliage",
}

METER_MODES = {"matrix": "Matrix (centre-weighted)", "spot": "Centre spot (portraits)",
               "file": "As shot (camera exposure)"}

SCENE_LIGHTS = {"daylight": "Daylight (~6500 K)", "tungsten": "Tungsten / indoor (~3200 K)"}
