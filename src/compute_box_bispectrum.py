"""
compute_box_bispectrum.py

Computation of the box bispectrum for DESI AbacusSummit mocks
using the Triumvirate package.

Mock catalogues contain Cartesian coordinates (X, Y, Z_RSD).
Executed on HPC system (DiaL3). Mock data are not included in this repository.
"""

# import relevant packages
import numpy as np
from astropy.table import Table
from triumvirate.parameters import ParameterSet, fetch_paramset_template
from triumvirate.catalogue import ParticleCatalogue
from triumvirate.threept import compute_bispec_in_gpp_box
import os


# Base directory containing box mock catalogues
base_root = "/path/to/box/mocks"

bispecs = []

# Multipole configuration
# Modify these values to compute different window multipoles
ell1 = 0
ell2 = 0
ELL = 0

# a for loop to load box catalogues and compute the bispectrum
# for each of the 25 mocks (0–24)
for realisation in range(25):

    base_path = f"{base_root}/mock{realisation}"
    box_path = os.path.join(base_path, "box_file_name.fits")  # adjust filename

    print(f"Loading box catalogue for mock {realisation}...")

    tab = Table.read(box_path)

    # Cartesian coordinates already provided in box catalogues
    x = np.array(tab['X'], dtype=float)
    y = np.array(tab['Y'], dtype=float)
    z = np.array(tab['Z_RSD'], dtype=float) #line of sight in triumvirate is z by default

    catalogue = ParticleCatalogue(x, y, z)

    param_dict = fetch_paramset_template('dict')

    for ax in ['x', 'y', 'z']:
        param_dict['boxsize'][ax] = 2000
        param_dict['ngrid'][ax] = 512

    param_dict.update({
        'statistic_type': 'bispec',
        'catalogue_type': 'sim',
        'range': [0.01, 0.3],
        'num_bins': 59,
        'ell1': ell1,
        'ell2': ell2,
        'ELL': ELL,
    })

    parameter_set = ParameterSet(param_dict=param_dict)

    bispec_result = compute_bispec_in_gpp_box(catalogue, paramset=parameter_set, form="full")
    bispecs.append(bispec_result)

    outname = f"bispec_box_mock{realisation}.npz"
    np.savez(outname, **bispec_result)
    print(f"Saved result to {outname}")


# averaging all 25 calculated bispectra into one file
keys_to_average = ['bk_raw', 'bk_shot', 'nmodes_1', 'nmodes_2']

averaged_result = {
    key: np.nanmean([b[key] for b in bispecs], axis=0)
    for key in keys_to_average
}

for key in ['k1_bin', 'k2_bin', 'k1_eff', 'k2_eff']:
    averaged_result[key] = bispecs[0][key]

np.savez("bispectrum_box_averaged.npz", **averaged_result)
print("Saved averaged box bispectrum.")
