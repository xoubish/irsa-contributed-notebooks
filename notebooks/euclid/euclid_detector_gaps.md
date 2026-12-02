---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.19.4
kernelspec:
  display_name: python3
  language: python
  name: python3
authors:
  - name: Shoubaneh Hemmati
---

# Does Your Hα Line Fall in a NISP Detector Gap? Line Positions in Individual Euclid DR1 Exposures

## Overview

- Find the 1D spectrum of an object in each individual exposure in the Euclid DR1 combined-spectra files, read directly from IRSA's cloud copy.
- Tell, for each exposure, whether a line of a given wavelength falls on a detector, in the gap between two NISP detectors, or off the detector, and measure its distance to the nearest detector edge in pixels.
- Measure the gaps between the NISP detectors from the detector WCS, and apply all of this to Hα emitters from the SPE catalogue, or to your own object.

## Introduction

The NISP focal plane is a 4 × 4 array of detectors, numbered `DET_ID = 11 … 44` (row, column), separated by gaps.
In slitless spectroscopy each source is dispersed into a trace roughly 500 pixels long. Depending on where the source lands in a given exposure,
its trace may lie on a single detector, run off the edge of its detector, or cross the gap between two detectors.
A line at a given wavelength can therefore be observed in some exposures and fall in a gap in others.
The combined spectrum hides this, but it matters when you interpret a weak or missing line.

The SIR pipeline knows exactly where each trace lies on the detectors, through its location tables, but these tables are not part of DR1.
There is also no public transformation from sky position and wavelength to detector pixels.
This notebook therefore uses an empirical method that needs only public DR1 products.

**Method.** Each DR1 combined-spectra file (`SIR_COMBINED_SPECTRA`) stores, for every object, the combined 1D spectrum and **the 1D spectrum extracted from each individual exposure**
(HDUs `<n>_DITH1D_<PTGID>_SIGNAL`), all on one wavelength grid (11900–19002 Å, 13.4 Å per bin).
The red-grism dispersion is ≈13.4 Å per pixel, so one bin ≈ one pixel along the dispersion.
The header of each exposure's spectrum gives the detector (`DET_ID`) and, if the trace spans two detectors, the second one (`DET_ID_2`),
together with the grism (`GWA_POS`: RGS000 or RGS180) and its tilt (`GWA_TILT`: 0 or ±4°)
([DPDD: SIR combined spectra](http://st-dm.pages.euclid-sgs.uk/data-product-doc/dmdr1/sirdpd/dpcards/sir_combinedspectra.html)).

Wavelengths where no pixel of that exposure contributes have `VAR = 0` and the `NOT_USE` bit (1) set in `MASK`. Detector edges show up as long runs of such bins:
- **Gap between two detectors** (traces with `DET_ID_2`): a no-data run whose length is the gap between the two detectors.
  We measure the gaps in section 4 from the detector WCS: ≈305 pixels (≈4100 Å) between detector rows 2 and 3,
  and ≈350–357 pixels (≈4700–4800 Å) between rows 1 and 2 and between rows 3 and 4.
- **Off detector** (any trace): a no-data run at the blue or red end of the spectrum that reaches well past the grism's bandpass.
  The trace runs off its detector there, either into a gap whose far side lies outside the bandpass or off the edge of the focal plane.

Shorter no-data runs elsewhere are masked pixels (bad pixels, cosmic rays, ...), not detector edges.

**Data used.** The Euclid DR1 SIR combined spectra and science frames, read from IRSA's cloud copy on AWS (`s3://nasa-irsa-euclid-dr1`);
the DR1 MER catalogue and SPE line and redshift catalogues, queried with IRSA's TAP service. Nothing needs to be downloaded in advance.

**Workflow.** The notebook has these sections:
1. Inputs.
2. Find Hα emitters in part of one tile, and see how the NISP detectors cover the tile.
3. Read the per-exposure spectra of a random sample of emitters.
4. Measure the detector gaps and find the detector edges in a spectrum.
5. Classify the line position in each exposure.
6. Examples: five Hα emitters, with all of their exposures.
7. Results for the random sample, and a check against the SPE catalogue.
8. Check your own object.

**Runtime.** About four minutes. Most of the time is spent in the query of the SPE line catalogue in section 2.

## Imports

```{code-cell} ipython3
# Uncomment the next line to install dependencies if needed.
# %pip install numpy==2.4.6 pandas==3.0.3 matplotlib==3.10.9 s3fs==2026.4.0 astropy==7.2.0 astroquery==0.4.11
```

```{code-cell} ipython3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import s3fs
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from astroquery.ipac.irsa import Irsa
from concurrent.futures import ThreadPoolExecutor

fs = s3fs.S3FileSystem(anon=True)   # anonymous access to the public IRSA bucket on AWS
```

## 1. Inputs

```{code-cell} ipython3
TILE_ID = 102028159        # a DR1 wide-survey tile
SNR_MIN = 5                # minimum S/N of the SPE H-alpha line (Gaussian fit)
Z_PROB_MIN = 0.99          # minimum probability of the SPE redshift
N_SAMPLE = 40              # number of random H-alpha emitters for the statistics in section 7
SEED = 42
HALF_WINDOW = 27.0         # half-width of the interval around the line to check [A] (compare LSF_SIG in each exposure's header)
```

## 2. Find Hα emitters in part of the tile

First, the IRSA table `euclid.objectid_spectrafile_association_dr1` lists every object with a spectrum in the tile,
with the combined-spectra file (`path`) and HDU of its combined spectrum.
We get their coordinates from the MER catalogue. The MER and SPE catalogues are held in a different database from the association table,
so we cannot join to it directly. Instead we upload the list of object IDs and join on it (TAP upload).

To keep this tutorial fast, we look for Hα emitters only in the **south-east quarter** of the tile (`REGION`). The SPE query below is the slowest step,
and restricting it to a quarter of the objects also keeps the load on the IRSA servers low. Any other quarter, or the whole tile, works the same way, but the query takes longer.
The examples in section 6 come from this quarter.

```{code-cell} ipython3
objects = Irsa.query_tap(f'''
    SELECT objectid, path, hdu FROM euclid.objectid_spectrafile_association_dr1
    WHERE path LIKE '%/SIR_COMBINED_SPECTRA/{TILE_ID}/%' ''').to_table()
print(f'{len(objects)} objects with spectra in tile {TILE_ID}')

ids = Table({'object_id': np.unique(objects['objectid'])})
coords = Irsa.tap.run_sync('''
    SELECT m.object_id, m.ra, m.dec FROM euclid_dr1_mer_catalogue_wide_survey AS m
    JOIN TAP_UPLOAD.ids AS u ON m.object_id = u.object_id''', uploads={'ids': ids}).to_table().to_pandas()

ra_mid, dec_mid = coords['ra'].median(), coords['dec'].median()
REGION = dict(ra_min=ra_mid, ra_max=coords['ra'].max(), dec_min=coords['dec'].min(), dec_max=dec_mid)   # south-east quarter
in_region = coords['ra'].between(REGION['ra_min'], REGION['ra_max']) & coords['dec'].between(REGION['dec_min'], REGION['dec_max'])
print(f"{in_region.sum()} of them in the south-east quarter")
```

Now the SPE catalogues. We keep the best redshift solution (`spe_rank = 0`) and its Hα line, with:
- S/N > `SNR_MIN`;
- a reliable redshift, `spe_z_prob` > `Z_PROB_MIN` (from the SPE galaxy-candidates table);
- an emission line, `spe_line_ew_gf` < 0 (emission lines have negative equivalent widths in this catalogue).

S/N alone is not enough. The highest-S/N entries include bright-continuum sources where the fitted "line" is not a clear emission line.

In the output, `spe_line_central_wl_gf` is the observed (vacuum) wavelength of the line, and `spe_line_n_dith` is the number of exposures contributing to it.

We query the line table first and then look up the redshifts of the matches only, which is lighter than joining the two tables. The first query takes about two minutes.

```{code-cell} ipython3
region_ids = Table({'object_id': coords.loc[in_region, 'object_id'].values})

# step 1: H-alpha emission lines with S/N > SNR_MIN (best redshift solution)
lines = Irsa.tap.run_sync(f'''
    SELECT l.object_id, l.spe_line_central_wl_gf, l.spe_line_snr_gf, l.spe_line_ew_gf, l.spe_line_n_dith
    FROM euclid_dr1_spectro_line_features_spe_line_features_wide_survey AS l
    JOIN TAP_UPLOAD.ids AS u ON l.object_id = u.object_id
    WHERE l.spe_rank = 0 AND l.spe_line_name = 'Halpha' AND l.spe_line_snr_gf > {SNR_MIN} AND l.spe_line_ew_gf < 0''',
    uploads={'ids': region_ids}).to_table().to_pandas()

# step 2: keep those with a reliable redshift (a much smaller upload)
redshifts = Irsa.tap.run_sync(f'''
    SELECT g.object_id, g.spe_z, g.spe_z_prob
    FROM euclid_dr1_spectro_z_spe_galaxy_candidates_wide_survey AS g
    JOIN TAP_UPLOAD.ids AS u ON g.object_id = u.object_id
    WHERE g.spe_rank = 0 AND g.spe_z_prob > {Z_PROB_MIN}''',
    uploads={'ids': Table({'object_id': lines['object_id'].values})}).to_table().to_pandas()

halpha = lines.merge(redshifts, on='object_id')
halpha = halpha.merge(objects.to_pandas(), left_on='object_id', right_on='objectid').drop(columns='objectid')
print(f'{len(halpha)} H-alpha emitters (S/N > {SNR_MIN}, spe_z_prob > {Z_PROB_MIN}, emission) in the south-east quarter')

halpha = halpha.sort_values('object_id', ignore_index=True)    # TAP returns rows in no fixed order
sample = halpha.sample(N_SAMPLE, random_state=SEED).reset_index(drop=True)
emitters = halpha.merge(coords, on='object_id')
sample.head()
```

All objects with spectra in the tile are shown as small grey points, and the selected Hα emitters in the south-east quarter (outlined) are coloured by redshift.

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(7.5, 6.5))
ax.scatter(coords['ra'], coords['dec'], s=0.5, color='0.75', lw=0, label=f'all objects with spectra ({len(coords)})')
sc = ax.scatter(emitters['ra'], emitters['dec'], c=emitters['spe_z'], s=14, cmap='viridis', edgecolor='k', lw=0.3,
                label=f'H-alpha emitters ({len(emitters)})')
ax.plot([REGION['ra_min'], REGION['ra_max'], REGION['ra_max'], REGION['ra_min'], REGION['ra_min']],
        [REGION['dec_min'], REGION['dec_min'], REGION['dec_max'], REGION['dec_max'], REGION['dec_min']], color='k', lw=1, ls='--')
fig.colorbar(sc, ax=ax, label='SPE redshift')
ax.invert_xaxis()
ax.set_aspect(1 / np.cos(np.deg2rad(coords['dec'].mean())))
ax.set_xlabel('RA [deg]')
ax.set_ylabel('Dec [deg]')
ax.set_title(f'Tile {TILE_ID}', loc='left')
ax.legend(loc='upper right', fontsize=8, markerscale=2, framealpha=0.9)
fig.tight_layout()
```

The whole tile is covered with spectra. The Hα emitters span redshifts from about 0.8 to 1.9, the range in which Hα falls in the wavelength range of the red grism.
The small empty patches have no objects with spectra; they are probably masked areas around bright stars.

### NISP detector footprints on the tile

Which detectors cover which part of the tile? The 2D science frames (`SIR_SCIENCE_FRAME`) have one extension per detector (`DET11.SCI` … `DET44.SCI`),
each with a standard RA/Dec WCS. Reading only the headers, we can draw the outline of every detector.

The observations covering the tile are listed in the primary header of its combined-spectra files (`OBSIDS`).
Each observation has four exposures, one per grism orientation: RGS000 and RGS180, each at a tilt of 0 or ±4°.
Here we show one exposure: observation 2735, **RGS000 at tilt 0**. It covers most of the south-east quarter.
No single exposure covers the whole tile; the other observations and orientations fill in the rest, with their detector gaps in different places.

The WCS gives the position of a source's direct (undispersed) image. Its spectrum is a trace about 500 pixels (≈2.5′) long that starts there
and runs along the dispersion direction (opposite for RGS000 and RGS180). A source inside one detector's outline can therefore still have its trace run into a gap.

```{code-cell} ipython3
def primary_header(path):
    # Read only the primary header of a file on S3 (a few kB).
    # latin-1 accepts any byte: the blocks read may extend into binary data after the header, which we cut off at END
    raw = fs.cat_file('nasa-irsa-euclid-dr1/' + path.removeprefix('euclid/'), start=0, end=2880 * 4).decode('latin-1')
    return fits.Header.fromstring(raw[:raw.index('END' + ' ' * 77) + 80])


obsids = sorted({o for p in sorted(set(objects['path']))[:3] for o in primary_header(p)['OBSIDS'].split(',')})
print('observations covering the tile:', obsids)

OBSID_SHOW = '2735'   # the observation to show; it covers the south-east quarter well

footprints, frame_headers = [], {}
frame = [f for f in fs.ls(f'nasa-irsa-euclid-dr1/dr1/SIR_SCIENCE_FRAME/{OBSID_SHOW}/') if '_RGS000_0_' in f][0]
with fs.open(frame, 'rb', block_size=2**18) as f:
    for ext in fits.open(f, lazy_load_hdus=True)[1:]:
        if ext.name.endswith('.SCI'):
            n1, n2 = ext.header['NAXIS1'], ext.header['NAXIS2']
            corners = WCS(ext.header).all_pix2world([[0, 0], [n1, 0], [n1, n2], [0, n2], [0, 0]], 0)
            footprints.append(dict(det=ext.header['DET_ID'], ra=corners[:, 0], dec=corners[:, 1]))
            frame_headers[ext.header['DET_ID']] = ext.header.copy()   # kept for measuring the gaps in section 4

pad = 0.12
ra_lim = (coords['ra'].max() + pad, coords['ra'].min() - pad)
dec_lim = (coords['dec'].min() - pad, coords['dec'].max() + pad)
fig, ax = plt.subplots(figsize=(8, 7))
ax.scatter(coords['ra'], coords['dec'], s=0.5, color='0.75', lw=0, label='all objects with spectra')
sc = ax.scatter(emitters['ra'], emitters['dec'], c=emitters['spe_z'], s=12, cmap='viridis', edgecolor='k', lw=0.2,
                label='H-alpha emitters')
ax.plot([REGION['ra_min'], REGION['ra_max'], REGION['ra_max'], REGION['ra_min'], REGION['ra_min']],
        [REGION['dec_min'], REGION['dec_min'], REGION['dec_max'], REGION['dec_max'], REGION['dec_min']], color='k', lw=1, ls='--')
for fp in footprints:
    ax.plot(fp['ra'], fp['dec'], color='tab:red', lw=1.3)
    x, y = fp['ra'][:4].mean(), fp['dec'][:4].mean()
    if min(ra_lim) < x < max(ra_lim) and dec_lim[0] < y < dec_lim[1]:   # label only detectors centred in the view
        ax.text(x, y, fp['det'], color='tab:red', fontsize=12, weight='bold', ha='center', va='center',
                bbox=dict(fc='white', ec='none', alpha=0.7, pad=1))
ax.plot([], [], color='tab:red', label=f'detectors, observation {OBSID_SHOW}, RGS000 tilt 0')
ax.set_xlim(ra_lim)
ax.set_ylim(dec_lim)
ax.set_aspect(1 / np.cos(np.deg2rad(coords['dec'].mean())))
ax.set_xlabel('RA [deg]')
ax.set_ylabel('Dec [deg]')
ax.set_title(f'Tile {TILE_ID}: NISP detector footprints (labels: DET_ID)', loc='left')
fig.colorbar(sc, ax=ax, label='SPE redshift', shrink=0.8)
ax.legend(loc='upper right', fontsize=8, markerscale=2, framealpha=0.9)
fig.tight_layout()
```

The south-east quarter (dashed) falls mostly on detectors 34 and 44 in this exposure, with the gap between them running diagonally across it.
Sources near that gap are the ones whose traces may cross it. In other exposures the detectors are shifted, so the same sources can land elsewhere.

+++

## 3. Read the per-exposure spectra

The per-exposure spectra of an object are the HDUs that follow its combined spectrum and share its `<n>_` prefix.
We read them directly from the public S3 bucket, without downloading whole files.

```{code-cell} ipython3
def read_object(path, hdu):
    # Return the combined spectrum and {PTGID: (header, data)} of one object's per-exposure spectra.
    with fs.open('nasa-irsa-euclid-dr1/' + path.removeprefix('euclid/'), 'rb', block_size=2**20) as f:
        hdul = fits.open(f, lazy_load_hdus=True)
        prefix = hdul[hdu].name.split('_')[0] + '_'
        combined = np.array(hdul[hdu].data)
        exposures = {}
        k = hdu + 1
        while True:
            try:
                ext = hdul[k]
            except IndexError:
                break
            if not ext.name.startswith(prefix):
                break
            if ext.name.endswith('_SIGNAL'):
                exposures[ext.header['PTGID']] = (ext.header.copy(), np.array(ext.data))
            k += 1
    return combined, exposures


with ThreadPoolExecutor(8) as pool:
    spectra = list(pool.map(lambda r: read_object(r[0], int(r[1])), zip(sample['path'], sample['hdu'])))
print(f'{sum(len(ex) for _, ex in spectra)} exposure spectra for {len(spectra)} objects')
```

Each exposure's header records the detector(s) and grism:

```{code-cell} ipython3
header, spec = next(iter(spectra[0][1].values()))
{k: header.get(k) for k in ['EXTNAME', 'PTGID', 'DET_ID', 'DET_ID_2', 'GWA_POS', 'GWA_TILT', 'LSF_SIG', 'EXPTIME']}
```

## 4. Find the detector edges in a spectrum

A **no-data run** is a stretch of contiguous bins with no data from that exposure.

### 4.1 Gap between two detectors, measured from the detector WCS

How many pixels separate two neighbouring detectors? The science-frame headers read in section 2 hold a WCS for each detector,
so we can measure this directly: project the corners of one detector onto the pixel grid of its neighbour, and measure the distance between their edges.
The traces are dispersed along the detector x axis, and the detectors that a trace can cross (`DET_ID` / `DET_ID_2` pairs such as 34/44) are neighbours along x.
So the gap along x, in pixels, is the length of the no-data run we expect in a spectrum crossing it (one 13.4 Å bin ≈ one pixel).

```{code-cell} ipython3
def no_data_runs(spec):
    # Return the no-data mask and (start, stop) bin indices (inclusive) of contiguous no-data runs.
    nodata = ((np.asarray(spec['MASK']) & 1) > 0) | (np.asarray(spec['VAR']) <= 0)
    idx = np.flatnonzero(nodata)
    if idx.size == 0:
        return nodata, []
    groups = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    return nodata, [(int(g[0]), int(g[-1])) for g in groups]


def gap_px(header_a, header_b):
    # Gap along x between detectors a and b, in pixels of detector a.
    wa, wb = WCS(header_a), WCS(header_b)
    n = header_a['NAXIS1']
    edges_b = np.array([[-0.5, -0.5], [n - 0.5, -0.5], [n - 0.5, n - 0.5], [-0.5, n - 0.5]])   # pixel-edge corners
    x = wa.all_world2pix(wb.all_pix2world(edges_b, 0), 0)[:, 0]
    return x.min() - (n - 0.5) if x.min() > n - 0.5 else -0.5 - x.max()


GAP_BINS = {}
for row in (1, 2, 3):
    for col in (1, 2, 3, 4):
        pair = f'{row}{col}/{row + 1}{col}'
        GAP_BINS[pair] = int(round(gap_px(frame_headers[f'{row}{col}'], frame_headers[f'{row + 1}{col}'])))

print(f'gap between detectors along the dispersion, observation {OBSID_SHOW} [pixels ~ bins]:')
for pair, g in GAP_BINS.items():
    print(f'  {pair}: {g:4d} px  ({g * 13.4:5.0f} A)' + ('   <- crossed in examples 6.3 and 6.5' if pair == '34/44' else ''))
```

The gaps between detector rows 1 and 2 and between rows 3 and 4 are ≈350–357 pixels, while the gaps between rows 2 and 3 are ≈305–308 pixels.

**Check against the spectra.** In a spectrum whose trace crosses a gap and has data on both sides, the gap appears as a no-data run fully inside the spectrum.
We compare its length with the gap measured above, for all such spectra read in section 3.

```{code-cell} ipython3
check = []
for obj, (combined, exposures) in zip(sample.itertuples(), spectra):
    for ptgid, (header, spec) in exposures.items():
        if header.get('DET_ID_2', -1) is None or header.get('DET_ID_2', -1) < 0:
            continue
        nodata, runs = no_data_runs(spec)
        inner = [b - a + 1 for a, b in runs if a > 0 and b < len(spec) - 1 and b - a + 1 >= 250]
        if inner:
            pair = '/'.join(map(str, sorted([header['DET_ID'], header['DET_ID_2']])))
            check.append(dict(object_id=obj.object_id, PTGID=ptgid, pair=pair, no_data_run_bins=max(inner), gap_from_wcs_px=GAP_BINS[pair]))
check = pd.DataFrame(check, columns=['object_id', 'PTGID', 'pair', 'no_data_run_bins', 'gap_from_wcs_px'])
check['difference'] = check['no_data_run_bins'] - check['gap_from_wcs_px']
check
```

The no-data runs agree with the WCS gaps to within a few bins. The small differences come from the trace tilt, the resampling onto the wavelength grid,
and pixels masked at the detector edges. A run that is much longer than the gap contains masked or unextracted pixels next to the gap.
We allow for the small differences with a tolerance `GAP_TOL`.

### 4.2 Finding the edges

**Gap.** For a trace with `DET_ID_2`, the gap is the longest no-data run at least `G − GAP_TOL` long, where `G` is the gap measured above for that pair:
- **Fully inside the spectrum and up to `G + GAP_TOL` long:** both of its ends are gap edges.
- **Longer than that:** the gap plus masked pixels next to it. Only bins that are in the gap *wherever* a `G`-wide gap sits inside the run are called `in gap`.
  The rest is `indeterminate`.
- **Reaching the end of the spectrum:** only the edge facing the data is measured, and the gap is taken to be the `G` bins next to it.

**Off detector.** A no-data run at either end of the spectrum that extends more than `BAND_MARGIN` bins past the bandpass is where the trace runs off its detector.
The bandpass is where the object's combined spectrum has contributions (`NDITH > 0`).

```{code-cell} ipython3
GAP_TOL = 8        # tolerance between the WCS gap and the no-data run in a spectrum [bins]
BAND_MARGIN = 8    # the bandpass ends vary by up to ~7 bins between exposures (grism tilt)


def gap_length(header):
    # Gap length [bins] for a trace on two detectors, or None for a trace on one detector.
    det2 = header.get('DET_ID_2', -1)
    if det2 is None or det2 < 0:
        return None
    a, b = sorted([header['DET_ID'], det2])
    return GAP_BINS[f'{a}/{b}']


def find_edges(header, spec, band):
    # Return the no-data runs that are detector edges, as dicts with
    # kind ('gap' or 'off'), run (a, b) and certain (c0, c1): the bins certainly in the gap / off the detector.
    nodata, runs = no_data_runs(spec)
    n = len(nodata)
    edges = []
    G = gap_length(header)
    if G is not None:
        long = [r for r in runs if r[1] - r[0] + 1 >= G - GAP_TOL]
        if long:
            a, b = max(long, key=lambda r: r[1] - r[0])
            if not (a == 0 and b == n - 1):
                if a > 0 and b < n - 1:
                    certain = (a, b) if b - a + 1 <= G + GAP_TOL else (b - G + 1, a + G - 1)
                elif a == 0:
                    certain = (max(0, b - G + 1), b)
                else:
                    certain = (a, min(n - 1, a + G - 1))
                edges.append(dict(kind='gap', run=(a, b), certain=certain))
    gap_runs = [e['run'] for e in edges]
    for a, b in runs:
        if (a, b) in gap_runs:
            continue
        if (a == 0 and band[0] + BAND_MARGIN < b < n - 1) or (b == n - 1 and 0 < a < band[1] - BAND_MARGIN):
            edges.append(dict(kind='off', run=(a, b), certain=(a, b)))
    return edges
```

## 5. Classify the line position in each exposure

For a line at `wavelength`, `classify` returns:

| column | meaning |
|---|---|
| `line_status` | `on detector`; `on detector (masked bins)` (a few masked pixels at the line); `masked region` (a long masked stretch, not an edge); `in gap`; `off detector`; `indeterminate`; or `outside bandpass` |
| `dist_to_edge_px` | distance from the line centre to the nearest detector edge, in pixels (≈ 13.4 Å bins); NaN if the spectrum has no edge |
| `dist_blue_edge_px`, `dist_red_edge_px` | distance to the nearest detector edge on the blue and on the red side of the line (NaN if there is none on that side) |
| `window_vs_edge` | line ± `HALF_WINDOW` is `clear` of edges, `inside gap`, `off detector`, `crosses edge`, or `indeterminate` |
| `edge_blue_A`, `edge_red_A` | wavelength of the nearest detector edge on the blue and red side of the line (NaN if none) |
| `edges` | detector edges found in the spectrum: `gap`, `off`, both, or `none` |
| `n_masked_bins` | number of other no-data (masked) bins within the bandpass |
| `n_data_bins` | number of bins with data within the bandpass |

```{code-cell} ipython3
def classify(header, spec, band, wavelength, half_window=HALF_WINDOW):
    wl = np.asarray(spec['WAVELENGTH'], float)
    step, n = wl[1] - wl[0], len(wl)
    p = (wavelength - wl[0]) / step                         # line centre in bin coordinates
    i = int(np.clip(np.rint(p), 0, n - 1))
    lo, hi = p - half_window / step, p + half_window / step
    nodata, runs = no_data_runs(spec)
    out = dict(line_status='', dist_to_edge_px=np.nan, dist_blue_edge_px=np.nan, dist_red_edge_px=np.nan,
               window_vs_edge='', edge_blue_A=np.nan, edge_red_A=np.nan,
               edges='none', n_masked_bins=0, n_data_bins=0, note='')

    if not (wl[band[0]] - step / 2 <= wavelength <= wl[band[1]] + step / 2):
        return dict(out, line_status='outside bandpass', window_vs_edge='n/a')
    if nodata.all():
        return dict(out, line_status='indeterminate', window_vs_edge='indeterminate', note='no data in this exposure')

    edges = find_edges(header, spec, band)
    out['edges'] = '+'.join(sorted({e['kind'] for e in edges})) or 'none'
    in_edge = np.zeros(n, bool)
    for e in edges:
        in_edge[e['run'][0]:e['run'][1] + 1] = True
    out['n_masked_bins'] = int((nodata & ~in_edge)[band[0]:band[1] + 1].sum())
    out['n_data_bins'] = int((~nodata)[band[0]:band[1] + 1].sum())
    bounds = [x for e in edges for x in ([e['run'][0] - 0.5] if e['run'][0] > 0 else [])
                                        + ([e['run'][1] + 0.5] if e['run'][1] < n - 1 else [])]
    if bounds:
        out['dist_to_edge_px'] = round(min(abs(p - x) for x in bounds), 1)
        below, above = [x for x in bounds if x < p], [x for x in bounds if x > p]
        if below:
            out['edge_blue_A'] = round(wl[0] + max(below) * step, 1)
            out['dist_blue_edge_px'] = round(p - max(below), 1)
        if above:
            out['edge_red_A'] = round(wl[0] + min(above) * step, 1)
            out['dist_red_edge_px'] = round(min(above) - p, 1)

    status = None
    for e in edges:
        (a, b), (c0, c1) = e['run'], e['certain']
        if a <= i <= b:
            if c0 <= i <= c1:
                status = 'in gap' if e['kind'] == 'gap' else 'off detector'
            else:
                status = 'indeterminate'
                out['note'] = 'in a no-data run longer than the gap: gap, or masked pixels next to it'
    if status is None:
        run = next((r for r in runs if r[0] <= i <= r[1]), None)
        if run is None:
            status = 'on detector'
        elif run[1] - run[0] + 1 >= 10:
            status = 'masked region'
        else:
            status = 'on detector (masked bins)'

    window = 'clear'
    for e in edges:
        (a, b), (c0, c1) = e['run'], e['certain']
        if hi < a - 0.5 or lo > b + 0.5:
            continue
        if lo >= c0 - 0.5 and hi <= c1 + 0.5:
            window = 'inside gap' if e['kind'] == 'gap' else 'off detector'
        elif any(lo <= x <= hi for x in bounds):
            window = 'crosses edge'
        else:
            window = 'indeterminate'
    return dict(out, line_status=status, window_vs_edge=window)


rows = []
for obj, (combined, exposures) in zip(sample.itertuples(), spectra):
    band = np.flatnonzero(combined['NDITH'] > 0)[[0, -1]]
    for ptgid, (header, spec) in exposures.items():
        rows.append(dict(object_id=obj.object_id, PTGID=ptgid, grism=header['GWA_POS'], tilt=header['GWA_TILT'],
                         DET_ID=header['DET_ID'], DET_ID_2=header.get('DET_ID_2', -1),
                         halpha_A=round(obj.spe_line_central_wl_gf, 1),
                         spe_line_n_dith=obj.spe_line_n_dith,
                         **classify(header, spec, band, obj.spe_line_central_wl_gf)))
results = pd.DataFrame(rows)
pd.set_option('display.max_rows', 30, 'display.width', 250)
results
```

## 6. Examples

Five Hα emitters from the south-east quarter show the different cases. They were chosen by eye among the cleanest emitters, so the line is visible.
Each figure shows **all the exposures of one object**:

1. the line falls on a detector in every exposure;
2. the trace runs off its detector in some exposures, which can take the line off the detector;
3. the trace spans two detectors, with the line on a detector close to the gap;
4. the trace spans two detectors, with the line farther from the gap;
5. the line falls in the gap between two detectors in one exposure.

In each panel:
- **blue line:** the object's combined spectrum, where the line is clear;
- **black line:** the spectrum from that exposure;
- **grey shading:** dark for the gap, mid for off the detector, light for other masked bins;
- **red:** the Hα line and ± `HALF_WINDOW`;
- **arrows:** the distance from the line to the nearest detector edge on each side.

```{code-cell} ipython3
EXAMPLES = {  # object_id: description
    -432264858417519146: 'H-alpha on a detector in every exposure',
    -433245544416513843: 'trace runs off its detector in one exposure',
    -432639167415754523: 'two detectors: line close to the gap',
    -432363382416243092: 'two detectors: line farther from the gap',
    -432457512416645747: 'line in the gap in one exposure',
}

id_list = ','.join(map(str, EXAMPLES))
ex_files = Irsa.query_tap(f"SELECT objectid, path, hdu FROM euclid.objectid_spectrafile_association_dr1 WHERE objectid IN ({id_list})").to_table().to_pandas()
ex_lines = Irsa.query_tap(f"SELECT object_id, spe_line_central_wl_gf FROM euclid_dr1_spectro_line_features_spe_line_features_wide_survey "
                          f"WHERE spe_rank = 0 AND spe_line_name = 'Halpha' AND object_id IN ({id_list})").to_table()
ex_wl = dict(zip(ex_lines['object_id'], ex_lines['spe_line_central_wl_gf']))
ex_spectra = {r.objectid: read_object(r.path, int(r.hdu)) for r in ex_files.itertuples()}

ex_rows = []
for obj in EXAMPLES:
    combined, exposures = ex_spectra[obj]
    band = np.flatnonzero(combined['NDITH'] > 0)[[0, -1]]
    for ptgid, (header, spec) in sorted(exposures.items()):
        ex_rows.append(dict(object_id=obj, PTGID=ptgid, grism=header['GWA_POS'], tilt=header['GWA_TILT'],
                            DET_ID=header['DET_ID'], DET_ID_2=header.get('DET_ID_2', -1), halpha_A=round(ex_wl[obj], 1),
                            **classify(header, spec, band, ex_wl[obj])))
examples = pd.DataFrame(ex_rows)
examples[['object_id', 'PTGID', 'DET_ID', 'DET_ID_2', 'halpha_A', 'line_status', 'dist_blue_edge_px', 'dist_red_edge_px', 'window_vs_edge']]
```

+++

Two plotting functions: `plot_exposure` draws one exposure's spectrum with its detector edges, the line and the distances, and `plot_object` draws all the exposures of one object.

```{code-cell} ipython3
def plot_exposure(ax, res, header, spec, combined):
    band = np.flatnonzero(combined['NDITH'] > 0)[[0, -1]]
    wl = np.asarray(spec['WAVELENGTH'], float)
    step = wl[1] - wl[0]
    nodata, runs = no_data_runs(spec)
    edges = find_edges(header, spec, band)
    edge_runs = [e['run'] for e in edges]
    for a, b in runs:
        if (a, b) not in edge_runs:
            ax.axvspan(wl[a] - step / 2, wl[b] + step / 2, color='0.88', lw=0, zorder=0)
    for e in edges:
        (a, b), (c0, c1) = e['run'], e['certain']
        ax.axvspan(wl[a] - step / 2, wl[b] + step / 2, color='0.65', lw=0, zorder=0)
        if e['kind'] == 'gap':
            ax.axvspan(wl[c0] - step / 2, wl[c1] + step / 2, color='0.4', lw=0, zorder=0)
    comb_good = (np.asarray(combined['MASK']) & 1) == 0
    ax.plot(combined['WAVELENGTH'], np.where(comb_good, combined['SIGNAL'], np.nan), drawstyle='steps-mid', lw=0.8,
            color='tab:blue', alpha=0.8, label='combined')
    sig = np.asarray(spec['SIGNAL'], float)
    ax.plot(wl, np.where(nodata, np.nan, sig), drawstyle='steps-mid', lw=0.6, color='k', label='this exposure')
    ax.axvspan(res.halpha_A - HALF_WINDOW, res.halpha_A + HALF_WINDOW, color='tab:red', alpha=0.3, lw=0)
    ax.axvline(res.halpha_A, color='tab:red', lw=1)

    values = np.r_[sig[~nodata], np.asarray(combined['SIGNAL'])[comb_good]]
    lo, hi = np.percentile(values, [1, 99.8])
    ax.set_ylim(lo - 0.15 * (hi - lo), hi + 0.45 * (hi - lo))
    y = ax.get_ylim()[1] - 0.12 * np.ptp(ax.get_ylim())
    box = dict(fc='white', ec='none', alpha=0.85, pad=1)
    for edge, dist in [(res.edge_blue_A, res.dist_blue_edge_px), (res.edge_red_A, res.dist_red_edge_px)]:
        if np.isnan(dist):
            continue
        ax.annotate('', xy=(edge, y), xytext=(res.halpha_A, y), arrowprops=dict(arrowstyle='<->', color='tab:red', lw=1))
        label = f'{dist:.0f} px'
        if dist >= 40:
            ax.text((edge + res.halpha_A) / 2, y, label, color='tab:red', fontsize=8, ha='center', va='bottom', bbox=box)
        else:   # short arrow: put the label beside it
            right = edge > res.halpha_A
            ax.text(edge, y, ' ' + label if right else label + ' ', color='tab:red', fontsize=8,
                    ha='left' if right else 'right', va='center', bbox=box)
    dets = f'{res.DET_ID}' + (f' + {res.DET_ID_2}' if res.DET_ID_2 >= 0 else '')
    ax.set_title(f'PTGID {res.PTGID}, {res.grism} tilt {res.tilt}, DET {dets}: {res.line_status}, window {res.window_vs_edge}',
                 loc='left', fontsize=9)
    ax.set_yticks([])


def plot_object(obj, description=''):
    combined, exposures = ex_spectra[obj]
    rows = examples[examples['object_id'] == obj]
    fig, axes = plt.subplots(len(rows), 1, figsize=(11, 1.9 * len(rows) + 0.6), sharex=True)
    for ax, res in zip(np.atleast_1d(axes), rows.itertuples()):
        header, spec = exposures[res.PTGID]
        plot_exposure(ax, res, header, spec, combined)
    np.atleast_1d(axes)[0].legend(loc='upper right', fontsize=8)
    np.atleast_1d(axes)[-1].set_xlabel('Wavelength [Å]')
    fig.suptitle(f'Object {obj} (H-alpha at {ex_wl[obj]:.0f} Å): {description}', x=0.01, ha='left', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
```

### 6.1 Hα on a detector in every exposure

```{code-cell} ipython3
plot_object(-432264858417519146, EXAMPLES[-432264858417519146])
```

All four exposures have data at the line. In two of them the trace runs off its detector elsewhere in the spectrum, about 70 px from the line.

+++

### 6.2 The trace runs off its detector in one exposure

```{code-cell} ipython3
plot_object(-433245544416513843, EXAMPLES[-433245544416513843])
```

In PTGID 12134 the trace runs off its detector before it reaches the line, so the line is not observed in that exposure. In PTGID 12190 the line is on the detector but falls in a masked stretch (light grey), so it is not used there either. It is observed in the other six exposures.

+++

### 6.3 Two detectors: line close to the gap

```{code-cell} ipython3
plot_object(-432639167415754523, EXAMPLES[-432639167415754523])
```

In one exposure (PTGID 12133) the trace spans two detectors, and the line is on a detector only about 25 px from the gap. The other exposures of this object show more of the cases above.

+++

### 6.4 Two detectors: line farther from the gap

```{code-cell} ipython3
plot_object(-432363382416243092, EXAMPLES[-432363382416243092])
```

In one exposure (PTGID 12191) the trace spans two detectors, and the line is on a detector about 76 px from the gap.

+++

### 6.5 The line falls in the gap

```{code-cell} ipython3
plot_object(-432457512416645747, EXAMPLES[-432457512416645747])
```

In one exposure (PTGID 12135) the line falls in the gap between two detectors, and in another (12134) it is off the detector. In both it is not observed. The combined spectrum gets the line from the other exposures.

+++

The status describes **where the line wavelength falls on the detectors**, not whether the line is detected in that exposure.
SPE measures the line in the combined spectrum. A single exposure has about 1/√N of its S/N, so a fainter line can be lost in the noise of one exposure even when it is `on detector`.

+++

## 7. Results for the whole sample

For the random sample of `N_SAMPLE` emitters from section 2: how often does the Hα line fall on a detector, in a gap, or off the detector in individual exposures?
Traces that span two detectors are rare in the wide survey (a few per cent of exposures), so the sample contains only a few of them.

```{code-cell} ipython3
print(results['line_status'].value_counts().to_string(), '\n')
pd.crosstab(np.where(results['DET_ID_2'] >= 0, 'two detectors', 'one detector'), results['line_status'], margins=True)
```

**Check against SPE.** For each object, compare the number of exposures in which we find the line on a detector
with `spe_line_n_dith`, the number of exposures that SPE reports for the line.

```{code-cell} ipython3
per_object = results.groupby('object_id').agg(
    n_exposures=('PTGID', 'size'),
    n_on_detector=('line_status', lambda s: (s == 'on detector').sum()),
    n_masked=('line_status', lambda s: s.isin(['on detector (masked bins)', 'masked region']).sum()),
    n_gap_or_off=('line_status', lambda s: s.isin(['in gap', 'off detector']).sum()),
    spe_line_n_dith=('spe_line_n_dith', 'first'))
diff = per_object['spe_line_n_dith'] - per_object['n_on_detector']
print(f'n_on_detector = spe_line_n_dith for {(diff == 0).mean():.0%} of objects')
print(f'n_on_detector <= spe_line_n_dith <= n_on_detector + n_masked for '
      f'{((diff >= 0) & (diff <= per_object["n_masked"])).mean():.0%} of objects')
print(f'spe_line_n_dith > n_exposures - n_gap_or_off (SPE counts more exposures than have the line on a detector) for '
      f'{(per_object["spe_line_n_dith"] > per_object["n_exposures"] - per_object["n_gap_or_off"]).sum()} objects')
per_object[diff != 0].head(10)
```

The two counts agree exactly for most objects. Where they differ, there are two cases:
- **The line is on masked bins in some exposures.** SPE counts some of these exposures and not others.
- **SPE uses fewer exposures than we find on a detector.** These exposures were left out by the pipeline for reasons not visible in the masks used here.

The last line printed above checks the opposite case: objects where SPE counts more exposures than have the line on a detector.
That would point to a line we place in a gap or off the detector that SPE nevertheless measured.

+++

## 8. Check your own object

`line_position` runs all of the above for one object and one wavelength.
The wavelength can be a measured line or a prediction, e.g. `6564.6 * (1 + z)` for Hα (vacuum).
The object ID is the MER `object_id` used in the SPE catalogues and in `euclid.objectid_spectrafile_association_dr1`.

```{code-cell} ipython3
def line_position(object_id, wavelength, half_window=HALF_WINDOW):
    # Return one row per exposure: where `wavelength` falls in that exposure's spectrum of `object_id`.
    rows = Irsa.query_tap(f'''SELECT path, hdu FROM euclid.objectid_spectrafile_association_dr1
                               WHERE objectid = {object_id}''').to_table()
    out = []
    for path, hdu in zip(rows['path'], rows['hdu']):
        combined, exposures = read_object(path, int(hdu))
        band = np.flatnonzero(combined['NDITH'] > 0)[[0, -1]]
        for ptgid, (header, spec) in exposures.items():
            out.append(dict(object_id=object_id, PTGID=ptgid, grism=header['GWA_POS'], tilt=header['GWA_TILT'],
                            DET_ID=header['DET_ID'], DET_ID_2=header.get('DET_ID_2', -1), line_A=round(wavelength, 1),
                            **classify(header, spec, band, wavelength, half_window)))
    return pd.DataFrame(out)


# example: object 6.5, at its SPE H-alpha wavelength
obj = -432457512416645747
line_position(obj, ex_wl[obj])
```

## Caveats

- **Empirical edges.** The edges are where usable data stop in the extracted 1D spectrum, not physical detector coordinates.
  They include the detectors' reference pixels and any edge pixels masked by the pipeline, so the physical edge may be a few pixels further out.
- **Pixels.** Distances are in 13.4 Å bins (one bin ≈ one pixel along the dispersion). The trace tilt and the resampling onto the common grid are ignored,
  so distances are good to about ±1–2 px.
- **Gap lengths.** The gaps are measured from the WCS of one exposure (observation 2735, RGS000 tilt 0). They differ from the no-data runs in the spectra by a few bins (section 4.1), which `GAP_TOL` absorbs.
- **Long no-data runs.** Where the no-data run is longer than the gap, the extra bins are masked pixels next to the gap, and their side is not known.
  A line there is `indeterminate`.
- **Off detector.** A 1D spectrum cannot tell whether a trace runs into a gap whose far side lies outside the bandpass, or off the edge of the focal plane.
  Both are reported as `off detector`.
- **Visual check.** The 2D background-subtracted frames of each exposure are public in
  `s3://nasa-irsa-euclid-dr1/dr1/SIR_SCIENCE_FRAME/<observation_id>/` (SCI, VAR and DQ extensions for each of the 16 detectors).

+++

## About This Notebook

**Last updated:** 2 December 2026

This notebook was written and contributed by its authors.
When last checked, it ran without error in an environment set up with the install instructions above.
However, it is not regularly tested or maintained.

To submit a bug report or ask a question, please open an [issue](https://github.com/Caltech-IPAC/irsa-contributed-notebooks/issues).

### Acknowledgements

This notebook grew out of a question to the Euclid NASA Science Center at IPAC (ENSCI) helpdesk.

This tutorial uses Euclid DR1 data products distributed by the NASA/IPAC Infrared Science Archive (IRSA), which is operated by the California Institute of Technology under contract with the National Aeronautics and Space Administration.
Euclid is a European Space Agency mission with contributions from NASA.

This notebook uses the Python packages NumPy, pandas, Matplotlib, Astropy, astroquery and s3fs.

The AI assistant Claude (Anthropic) was used to help write the code and text, and the author reviewed all of it.
