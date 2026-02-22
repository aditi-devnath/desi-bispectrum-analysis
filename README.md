# DESI Bispectrum Analysis Pipeline

This repository documents the computational workflow developed during my MSc research project in Theoretical Physics, focused on large-scale structure statistics and survey window effects in galaxy bispectrum measurements.

The goal of this work was to:

- Compute the survey bispectrum from AbacusSummit DESI mock catalogues  
- Compute the periodic box bispectrum from simulation data  
- Estimate the three-point survey window function  
- Convolve the theoretical box bispectrum with the survey window  
- Compare the convolved model to survey measurements  

Large mock catalogues reside on HPC systems and are not included here. This repository provides the analysis pipeline and representative averaged outputs.

---

## Pipeline Overview

### 1. Survey Bispectrum

- Loads data and random files from the mocks.
- Converts (RA, DEC, Z) to Cartesian coordinates.  
- Constructs `ParticleCatalogue` objects including FKP weights.  
- Computes the bispectrum monopole using Triumvirate.  
- Averages over 25 mock realisations.  

Scripts:
- `compute_survey_bispectrum_y3altmtl.py`
- `compute_survey_bispectrum_y1altmtl.py`
- `compute_survey_bispectrum_y1complete.py`

---

### 2. Box Bispectrum

- Uses periodic simulation box mocks with Cartesian coordinates, taking z as the line of sight (X, Y, Z_RSD).  
- Uses the `compute_bispec_in_gpp_box` function in Triumvirate.
- Computed for the same multipoles as the survey window function:  
  **000, 110, 112, 202, 220, 022.**  
- Averages over 25 mock realisations.  

Script:
- `compute_box_bispectrum.py`

---

### 3. Window Function

- Computes 3PCF window multipoles from the random catalogues of one representative mock.  
- Multipoles computed: **000, 110, 112, 202, 220, 022.**  
- These multipoles match those used in the box bispectrum computation, enabling full multipole coupling in the convolution.  

Script:
- `compute_window_function.py`

---

### 4. Window Convolution

- Loads and normalizes all window function multipoles.
- Reshapes and resamples box bispectrum multipoles.  
- Applies the multipole coupling formula including the integral constraint.  
- Performs full window convolution.  
- Produces the convolved monopole for comparison with survey data.  

Script:
- `bispectrum_window_convolution.py`

---

## Example Result

Below is an example of survey window convolution for the bispectrum monopole.  
The convolved model (red) shows significantly improved agreement with the survey measurement compared to the unwindowed periodic box result (blue dashed).

![Window Convolution Result](figures/bispectrum_window_convolution.png)

---

## Possible Extensions

The convolution analysis could be further refined at the largest scales (low k). Increasing the configuration-space sampling range (the `boxsize` parameter) when computing the window function would improve the stability of large-scale modes, which are sparsely sampled in the current setup.

---

## Software

- Python  
- NumPy  
- SciPy  
- Matplotlib  
- Astropy  
- Triumvirate  

---

This work was completed as part of my MSc thesis in Theoretical Physics, focusing on large-scale structure statistics and survey window effects in bispectrum measurements.
