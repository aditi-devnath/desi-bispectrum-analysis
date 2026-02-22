"""
compute_window_function.py

Computation of the survey 3PCF window function multipoles
for DESI AbacusSummit Y3 altmtl mocks using the Triumvirate package.

Window is computed from random catalogues only.
Executed on HPC system (DiaL3). Mock data are not included in this repository.
"""

# import relevant packages
import numpy as np
from astropy.cosmology import Planck18 as cosmo
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table, vstack
from triumvirate.parameters import ParameterSet, fetch_paramset_template
from triumvirate.catalogue import ParticleCatalogue
from triumvirate.threept import compute_3pcf_window
import os
from glob import glob


# function to load catalogues, apply redshift cut, convert (Z, RA, DEC) -> (x,y,z)
def read_sky_catalogue(catalogue_filepath, zmin=0.8, zmax=1.1, nfile=None):
    tables = []
    for i, cfpath in enumerate(sorted(glob(catalogue_filepath))):
        tab = Table.read(cfpath)
        mask = (tab['Z'] >= zmin) & (tab['Z'] <= zmax)
        tab = tab[mask]
        tables.append(tab)
        if nfile is not None and i + 1 >= nfile:
            break

    combined = vstack(tables)

    ra = combined['RA'] * u.deg
    dec = combined['DEC'] * u.deg
    dc = cosmo.comoving_distance(combined['Z']) * cosmo.h  # Mpc/h
    coords = SkyCoord(ra=ra, dec=dec, frame='icrs', distance=dc)

    combined['x'] = np.array(coords.cartesian.x.value, dtype=float)
    combined['y'] = np.array(coords.cartesian.y.value, dtype=float)
    combined['z'] = np.array(coords.cartesian.z.value, dtype=float)

    return combined


# Mock configuration
region = 'NGC'
gal_type = 'ELG_LOPnotqso'

# Base directory on Perlmutter HPC system
base_root = "/scratch/dp322/shared/mirror/perlmutter/desi/survey/catalogs/DA2/mocks/SecondGenMocks/AbacusSummit_v4_1"


# Multipole configuration
# Modify these values to compute different window multipoles
ell1 = 0
ell2 = 0
ELL = 0
degrees = (ell1, ell2, ELL)
wa_orders = (ell1, ell2)


# Window computed using representative mock realisation
# (survey geometry identical across mocks)
for realisation in [0]:

    base_path = f"{base_root}/altmtl{realisation}/kibo-v1/mock{realisation}/LSScats"
    rand_pattern = os.path.join(base_path, f"{gal_type}_{region}_*_clustering.ran.fits")

    rand = read_sky_catalogue(rand_pattern, nfile=18)

    catalogue_rand = ParticleCatalogue(
        rand['x'], rand['y'], rand['z'],
        nz=rand['NX'],
        ws=rand['WEIGHT'],
        wc=rand['WEIGHT_FKP']
    )

    param_dict = fetch_paramset_template('dict')

    for ax in ['x', 'y', 'z']:
        param_dict['boxsize'][ax] = 6000.0
        param_dict['ngrid'][ax] = 512

    param_dict.update({
        'statistic_type': '3pcf-win',
        'catalogue_type': 'random',
        'range': [0, 100],      # separation range in Mpc/h
        'num_bins': 300,        # ~1.5 Mpc/h bins
        'ell1': ell1,
        'ell2': ell2,
        'ELL': ELL,
    })

    parameter_set = ParameterSet(param_dict=param_dict)

    # Output saved automatically by Triumvirate in text format
    win_result = compute_3pcf_window(
        catalogue_rand,
        degrees=degrees,
        wa_orders=wa_orders,
        form='full',
        paramset=parameter_set,
        save=".txt"
    )