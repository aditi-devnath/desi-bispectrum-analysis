"""
Bispectrum Window Convolution Analysis

Applies survey window function to simulation bispectrum
to enable comparison with survey bispectrum.

Executed on HPC system. Input mock data not included in this repository.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import InterpolatedUnivariateSpline
from triumvirate.transforms import resample_lglin
from triumvirate._arrayops import reshape_threept_datatab
from triumvirate.winconv import BispecWinConv, ThreePointWindow, WinConvFormulae, Multipole
import warnings


# =====================================================================
# 1. Load and prepare window functions
# =====================================================================

alpha = 720984.115 / 56143196.780  # n_data / n_random of survey

windows = ThreePointWindow.load_from_textfiles(
    filepaths={
        Multipole("000"): "zetaw000_full.txt",
        Multipole("110"): "zetaw110_full.txt",
        Multipole("112"): "zetaw112_full.txt",
        Multipole("202"): "zetaw202_full.txt",
        Multipole("220"): "zetaw220_full.txt",
        Multipole("022"): "zetaw022_full.txt",
    },
    subtract_shotnoise=True,
    alpha_contrast=alpha,
    make_loglin=False
)


# =====================================================================
# 2. Load bispectrum measurements
# =====================================================================

sky = np.load("bispec_y3altmtl_ELG_avg.npz")
k_sky = sky['k1_eff']
b_sky = sky['bk_raw'] - sky['bk_shot']
b_sky = np.real(b_sky)

multipoles_to_load = ['000', '110', '112', '202', '220', '022']

box_data = {}
for mp in multipoles_to_load:
    filename = f"simtry{mp}_bispec_gppbox_ELG_averaged_all25.npz"
    box_data[mp] = np.load(filename)
    print(f"✓ Loaded {filename}")


k1_box = {}
k2_box = {}
bk_box_full = {}
bk_box_diag = {}
k_box_diag = {}

for mp in multipoles_to_load:

    k1_box[mp] = box_data[mp]['k1_eff']
    k2_box[mp] = box_data[mp]['k2_eff']
    bk_box_full[mp] = box_data[mp]['bk_raw'] - box_data[mp]['bk_shot']

    diag_mask = np.isclose(k1_box[mp], k2_box[mp], atol=0)

    k_box_diag[mp] = k1_box[mp][diag_mask][np.argsort(k1_box[mp][diag_mask])]
    bk_box_diag[mp] = bk_box_full[mp][diag_mask][np.argsort(k1_box[mp][diag_mask])]


# =====================================================================
# 3. Prepare bispectrum for convolution
# =====================================================================

k_grid = {}
bkk_full = {}
k_in = None
bkk_in = {}

for mp in multipoles_to_load:

    bk_data = bk_box_full[mp]

    if np.iscomplexobj(bk_data):
        bk_data = bk_data.real

    coords = np.column_stack([k1_box[mp], k2_box[mp]])

    k_grid[mp], bkk_full[mp] = reshape_threept_datatab(
        coords, bk_data, shape='triu'
    )

    nsamp = 2 ** int(np.round(np.log2(len(k_grid[mp]))))

    (k_in, _), bkk_in[mp] = resample_lglin(
        k_grid[mp], bkk_full[mp], nsamp, spline=1
    )

    print(f"  {mp} resampled to {nsamp} k-bins")

bkk_in_multipole = {Multipole(mp): bkk_in[mp] for mp in multipoles_to_load}


# =====================================================================
# 4. Perform window convolution
# =====================================================================

formula = WinConvFormulae({
    '000': [
        ('000', '000', 1.),
        ('110', '110', 1./3.),
        ('112', '112', 1./6.),
        ('202', '202', 1./5.),
        ('220', '220', 1./5.),
        ('022', '022', 1./5.),
        ('000', 'ic', -1.),   # Integral constraint
    ]
})

with warnings.catch_warnings():
    warnings.filterwarnings('ignore')
    winconv = BispecWinConv(
        formula,
        windows.r,
        windows.Q,
        k_in=k_in,
        transform_kwargs={'extrap': 0, 'extrap2d': False}
    )

    bkk_conv = winconv.convolve(bkk_in_multipole)

k_conv = winconv.k_out
b_conv = np.diag(bkk_conv[Multipole('000')]).real


# Save convolved result for reuse
np.savez(
    "bispectrum_convolved_000.npz",
    k_conv=k_conv,
    b_conv=b_conv
)


# =====================================================================
# 5. Visualization
# =====================================================================

LW = 1.33
COORD_POWIDX = 2

fig, ax = plt.subplots(2, 1, figsize=(10, 9), sharex=True)

ax[0].plot(
    k_box_diag['000'],
    k_box_diag['000']**COORD_POWIDX * bk_box_diag['000'],
    c='C0', ls='--', lw=LW,
    label='Box (unwindowed)'
)

ax[0].plot(
    k_sky,
    k_sky**COORD_POWIDX * b_sky,
    'o', ms=5, c='C7',
    label='Sky (windowed)'
)

ax[0].plot(
    k_conv,
    k_conv**COORD_POWIDX * b_conv,
    c='C3', ls='-', lw=LW,
    label='Convolved model'
)

ax[0].set_ylabel(fr'$k^{{{COORD_POWIDX}}} B_{{000}}(k, k)$', fontsize=11)
ax[0].legend(fontsize=9)
ax[0].grid(True, alpha=0.3, which='both', ls=':', lw=0.5)
ax[0].set_xlim(0.02, 0.2)


bk_box_interp = InterpolatedUnivariateSpline(
    k_box_diag['000'], bk_box_diag['000']
)(k_sky)

bk_conv_interp = InterpolatedUnivariateSpline(
    k_conv, b_conv
)(k_sky)

frac_diff_box = (bk_box_interp - b_sky) / b_sky * 100
frac_diff_conv = (bk_conv_interp - b_sky) / b_sky * 100

ax[1].plot(k_sky, frac_diff_box, c='C0', ls='--', lw=LW, label='Box - Sky')
ax[1].plot(k_sky, frac_diff_conv, c='C3', ls='-', lw=LW, label='Convolved - Sky')

ax[1].axhline(0, color='k', ls=':', lw=0.5)
ax[1].set_xlabel(r'$k$ [$h\,\mathrm{Mpc}^{-1}$]', fontsize=11)
ax[1].set_ylabel(r'$\Delta B_{000} / B_{000}^{\text{(sky)}}$ [%]', fontsize=11)
ax[1].legend(fontsize=9)
ax[1].grid(True, alpha=0.3, which='both', ls=':', lw=0.5)
ax[1].set_xlim(0.02, 0.2)
ax[1].set_ylim(-50, 50)

plt.suptitle("Bispectrum Window Convolution", fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig("bispec_window_convolution.png", dpi=150, bbox_inches='tight')
print("✓ Saved: bispec_window_convolution.png")
plt.show()