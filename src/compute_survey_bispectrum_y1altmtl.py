"""
compute_survey_bispectrum_y1altmtl.py

Computation of the survey bispectrum for DESI AbacusSummit Y1 altmtl mocks
using the Triumvirate package.

This script was executed on HPC systems (DiaL3) where the
mock catalogues reside. Mock data are not included in this repository.
"""

import numpy as np
from astropy.io import fits
from astropy.cosmology import Planck18 as cosmo
import astropy.units as u
from astropy.cosmology import units as cu
from astropy.coordinates import SkyCoord
from astropy.table import Table, vstack
import triumvirate
from triumvirate.parameters import ParameterSet, fetch_paramset_template
from triumvirate.catalogue import ParticleCatalogue
from triumvirate.threept import compute_bispec
import os
from glob import glob

# define a function to laod catalogues, apply a mask to extract data in the desired redshift bin 
# and convert (Z, ra, dec) to (x, y, z) coordinates
def read_sky_catalogue(catalogue_filepath, zmin=0.8, zmax=1.1, nfile=None):
    tables = []
    for i, cfpath in enumerate(sorted(glob(catalogue_filepath))):
        tab = Table.read(cfpath)
        mask = ((tab['Z'] >= zmin) & (tab['Z'] <= zmax))
        tab = tab[mask]
        tables.append(tab)
        if nfile is not None and i + 1 >= nfile:
            break

    combined = vstack(tables)

    ra = combined['RA'] * u.deg
    dec = combined['DEC'] * u.deg
    dc = cosmo.comoving_distance(combined['Z'])*cosmo.h
    coords = SkyCoord(ra=ra, dec=dec, frame='icrs', distance=dc)
    combined['x'] = np.array(coords.cartesian.x.value, dtype=float)
    combined['y'] = np.array(coords.cartesian.y.value, dtype=float)
    combined['z'] = np.array(coords.cartesian.z.value, dtype=float)

    return combined


# Mock configuration
region = 'NGC'
gal_type = 'ELG_LOPnotqso'

# Base directory on HPC system
base_root = "/scratch/dp322/shared/mirror/perlmutter/desi/survey/catalogs/Y1/mocks/SecondGenMocks/AbacusSummit_v4_2"

bispecs = []

# a for loop to extract necesary data (positions and weights) from data files and random catalogues, 
# pass it to Triumviarate's ParticleCatalogue function, define a parameter set and compute the bispectrum
# for each of the 25 mocks
for realisation in range(25):
    base_path = f"{base_root}/altmtl{realisation}/mock{realisation}/LSScats"
    data_path = os.path.join(base_path, f"{gal_type}_{region}_clustering.dat.fits")
    rand_pattern = os.path.join(base_path, f"{gal_type}_{region}_*_clustering.ran.fits")

    data = read_sky_catalogue(data_path)
    rand = read_sky_catalogue(rand_pattern, nfile=18)

    catalogue = ParticleCatalogue(data['x'], data['y'], data['z'],
                                  nz=data['NX'], ws=data['WEIGHT'], wc=data['WEIGHT_FKP'])

    catalogue_rand = ParticleCatalogue(rand['x'], rand['y'], rand['z'],
                                       nz=rand['NX'], ws=rand['WEIGHT'], wc=rand['WEIGHT_FKP'])

    param_dict = fetch_paramset_template('dict')
    for ax in ['x', 'y', 'z']:
        param_dict['boxsize'][ax] = 6000.0
        param_dict['ngrid'][ax] = 1024
    param_dict.update({
        'statistic_type': 'bispec',
        'catalogue_type': 'survey',
        'range': [0.01, 0.3],
        'num_bins': 59,
        'ell1': 0,
        'ell2': 0,
        'ELL': 0,
    })
    parameter_set = ParameterSet(param_dict=param_dict)
    #print(parameter_set)

    bispec_result = compute_bispec(catalogue, catalogue_rand, paramset=parameter_set)
    bispecs.append(bispec_result)
    
    outname = f"bispec_y1altmtl_ELG_mock{realisation}.npz"
    np.savez(outname, **bispec_result)
    print(f"Saved result to {outname}")

# averaging all 25 calculated bispectra into one 1 file
keys_to_average = ['bk_raw', 'bk_shot', 'nmodes_1', 'nmodes_2']
averaged_result = {key: np.nanmean([b[key] for b in bispecs], axis=0) for key in keys_to_average}

for key in ['k1_bin', 'k2_bin', 'k1_eff', 'k2_eff']:
    averaged_result[key] = bispecs[0][key]

np.savez(f"bispec_y1altmtl_averaged.npz", **averaged_result)
print(f"Saved averaged bispectrum to bispectrum_ELG_{region}_averaged.npz")