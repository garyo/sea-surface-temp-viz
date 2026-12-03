# Anomaly baselines: sources and method

The site ([globe-viz.oberbrunner.com](https://globe-viz.oberbrunner.com)) shows
temperature anomalies, meaning differences from a long-term average, against three
reference periods:

| Baseline | What it is | How we get there |
|---|---|---|
| **1971–2000** | The period every anomaly here is first computed against | Each source's own climatology (§2) |
| **1991–2020** | The current WMO climate normal | Each source's own record (§3) |
| **Pre-industrial (1850–1900)** | The IPCC reference for warming targets such as 1.5 °C | 1991–2020, plus the 1850–1900 → 1991–2020 step from long-record reconstructions (§4) |

In short:

- **Against 1991–2020, the graphs are exact.** A region's curve is its daily average
  temperature minus its own 1991–2020 daily climatology, which we build the way
  Copernicus builds its ERA5 one. For the whole-globe ERA5 air temperature, our
  values match Copernicus's [Climate Pulse](https://pulse.climate.copernicus.eu/)
  to within 0.001 °C on a typical day, and 0.008 °C on the worst.
- **Against pre-industrial, the graphs add an estimate** of how much warmer
  1991–2020 was than 1850–1900. For the whole globe, that step is 0.885 °C on
  average over the year, between 0.76 and 0.99 °C depending on the season. It is
  the mean of Berkeley Earth, HadCRUT5 and NOAAGlobalTemp, the three datasets
  Copernicus uses, with each one held to the global average its own producers
  publish. The datasets disagree by 0.12–0.23 °C depending on the month, and that
  spread, not our processing, limits how precisely anyone can state a
  pre-industrial anomaly.
- **The globe uses a smoothed version of the same offsets**, one per map cell, so a
  region's average read off the globe can differ from its graph by a few
  hundredths of a degree, and by up to 0.9 °C for air temperature over the polar
  oceans (§5).

The code is [`baselines.py`](../baselines.py) and
[`scripts/build_baseline_deltas.py`](../scripts/build_baseline_deltas.py). Sections
3 to 7 cover how each step works, how it compares with what other groups publish,
and where it is uncertain.

## 1. Changing the baseline means adding an offset

Write $T(x, t)$ for the temperature at grid cell $x$ on day $t$, and $C_P(x, d)$ for
its climatology over period $P$ on calendar day $d$: the average over $P$'s years of
that day, smoothed through the year. The anomaly against 1971–2000, which every
source here starts from, is

$$A_{1971}(x,t) = T(x,t) - C_{1971\text{–}2000}(x, d)$$

The anomaly against any other period $B$ is the same thing plus an offset that
depends on place and day of the year but not on the year:

$$A_B(x,t) = T(x,t) - C_B(x,d) = A_{1971}(x,t) + \Delta_B(x,d), \qquad
\Delta_B = C_{1971\text{–}2000} - C_B$$

A region's average is a linear operation, so the same identity holds for regional
means, provided $T$, $A$ and $\Delta$ are all averaged over the same cells:

$$\overline{A_B}^{\,R}(t) = \overline{A_{1971}}^{\,R}(t) + \overline{\Delta_B}^{\,R}(d)$$

So no data needs reprocessing to change baseline. Each region needs only its
offset for each day of the year, which the pipeline publishes alongside each time
series. Changing baseline moves a curve up or down by an amount that varies through
the year; it never changes trends, year-to-year differences, or which day was
warmest.

Days of the year are counted on a leap-year calendar: day 0 is 1 January, day 59 is
29 February, and 1 March is always day 60, so every year lines up.

## 2. The 1971–2000 reference

Each source's published anomaly is measured against its own 1971–2000 climatology:

- **OISST** uses NOAA's daily OISST climatology for 1971–2000. OISST itself begins
  in late 1981, so NOAA built that climatology from weekly OISST v2 data for
  1982–2000 blended with an in-situ climatology for 1971–2000.
- **ERA5** uses a daily climatology we build from ERA5 daily means for 1971–2000
  (`scripts/build_era5_climatology.py`), averaging each calendar day over the 30
  years at every 0.25° cell and smoothing with a 7-day running mean. The 7 days
  approximate OISST's weekly averaging, so ERA5 and OISST anomalies look alike.
- **GFS** anomalies use the same ERA5 climatologies (daily mean, maximum and
  minimum). GFS has no long, consistent record of its own, and sharing ERA5's makes
  the two directly comparable.

1971–2000 is the starting point because it is what OISST, our longest-running
source, publishes. It is kept as the stored reference so that the published data
never changes when a baseline method improves; only the offsets do.

## 3. 1991–2020

Every source covers 1991–2020 completely, so each one's offset comes from its own
data.

### 3.1 The graphs: an exact daily offset for each region

For each region and source, the offset on day $d$ is

$$\overline{\Delta_{1991}}^{\,R}(d) = \overline{C_{1971}}^{\,R}(d) - \overline{C_{1991}}^{\,R}(d)$$

with both climatologies taken of the region's own daily average:

- $\overline{C_{1971}}^{\,R}$ is read back from the published data: on every day,
  the region's average temperature minus its average 1971–2000 anomaly. That
  difference is the regional mean of the fixed 1971–2000 climatology, so it is the
  same on a given day every year. The build checks that it is, to 0.001 °C.
- $\overline{C_{1991}}^{\,R}$ is built from the region's daily averages over
  1991–2020 by Copernicus's method (below).

Adding this offset to the 1971–2000 anomaly gives exactly
$\overline{T}^{\,R}(t) - \overline{C_{1991}}^{\,R}(d)$: the region's temperature
minus its own 1991–2020 daily climatology. The 1971–2000 climatology cancels, so
none of its smoothing or day-to-day noise reaches the 1991–2020 curve.

**The daily climatology.** Each calendar day's mean over the 30 years is noisy,
because 30 samples of weather don't average away. Copernicus smooths that annual
cycle by keeping its first eight Fourier harmonics (wavenumber-eight truncation)
over the 365 days, leaving out 29 February, and sets 29 February to the mean of 28
February and 1 March ([C3S methods](https://climate.copernicus.eu/climate-bulletin-about-data-and-analysis)).
We do the same (`baselines.daily_climatology`). Applied to Copernicus's own daily
global series, it reproduces their published 1991–2020 climatology to 0.0003 °C,
the rounding of their file. The eighth harmonic has a period of about 46 days:
short enough to keep real seasonal features, such as the flat floor of polar
winter, while dropping most of the weather left in 30 samples.

**By source:**

- **ERA5** (air temperature and SST): from the region's daily averages in our own
  record, which covers 1991–2020 for every region except the whole globe.
- **Whole globe, ERA5 air temperature**: our record for this region starts in 2014,
  so the days before that come from Copernicus's Climate Pulse series of daily
  whole-globe ERA5 2 m temperature. It is the same quantity from the same data:
  over the 4,549 days both have, it matches ours to −0.0002 °C on average with a
  day-to-day scatter of 0.0005 °C. The build checks that agreement every time it
  runs.
- **GFS**: GFS anomalies are measured against ERA5's climatologies, so GFS uses
  ERA5's tables. The build checks that GFS's daily-mean anomalies do use the same
  1971–2000 climatology as ERA5's, to 0.001 °C. GFS daily-maximum and
  daily-minimum anomalies use the daily-mean offset too, which assumes the
  day–night range changed little between 1971–2000 and 1991–2020.
- **OISST**: NOAA publishes daily OISST climatologies for both periods
  ([1971–2000](https://downloads.psl.noaa.gov/Datasets/noaa.oisst.v2.highres/sst.day.mean.ltm.1971-2000.nc),
  [1991–2020](https://downloads.psl.noaa.gov/Datasets/noaa.oisst.v2.highres/sst.day.mean.ltm.1991-2020.nc)),
  and the offset is the regional mean of their difference on each day. This keeps
  OISST against 1991–2020 consistent with other sites that show it, such as
  [Climate Reanalyzer](https://climatereanalyzer.org/clim/sst_daily/).

### 3.2 Agreement with Copernicus

For the whole globe, our ERA5 air temperature against 1991–2020 differs from Climate
Pulse's by −0.0002 °C on average with a scatter of 0.0005 °C (4,714 days from 2014
to November 2026; at most 0.008 °C on any day), and our absolute temperatures differ
by the same amounts. That is the same ERA5 data
averaged the same way, so any difference larger than that would point to a
processing error.

Other sources and regions have no published counterpart to check against, but they
use the same arithmetic.

### 3.3 What this replaced

Until December 2026 the graphs' 1991–2020 offset was the regional mean of ERA5
*monthly* climatologies, reduced to a smooth curve with two annual harmonics, the
same curve the globe uses (§5). Two harmonics can't follow the real seasonal shape
of the offset, and the 7-day smoothing of the 1971–2000 climatology left noise that
did not cancel. Against Copernicus's daily values the whole-globe curve was off by
0.02 °C typically and by up to 0.05 °C in October–December. Other regions were off
by more: up to 0.11 °C in the Northern Hemisphere, 0.15 °C in Niño 3.4 (OISST) and
0.88 °C over the Arctic Ocean (§5 has every region).

## 4. Pre-industrial (1850–1900)

No satellite record or reanalysis reaches back to 1850. The pre-industrial offset is
therefore the 1991–2020 offset (§3) plus the step from 1850–1900 to 1991–2020,
estimated from the long-record gridded reconstructions that the IPCC and Copernicus
use:

$$A_{\text{PI}} = A_{1991} + S, \qquad S = C^{\text{recon}}_{1991\text{–}2020} - C^{\text{recon}}_{1850\text{–}1900}$$

### 4.1 Why we go through 1991–2020

Copernicus relates ERA5 to 1850–1900 the same way, through 1991–2020
([C3S methods](https://climate.copernicus.eu/climate-bulletin-about-data-and-analysis)).
It matters most for OISST: its 1971–2000 climatology predates OISST (§2). Measured
against it, OISST's mean anomaly over 1991–2020 is only +0.09 °C, against +0.24 °C
for ERA5 SST over the same years. Going through 1971–2000 would carry that
difference into the pre-industrial numbers. Going through 1991–2020, a period every
dataset covers well, avoids it.

### 4.2 Reconstructions used

| Field | Dataset | Version | Grid read | Gaps filled by producer | Published global series used | Licence |
|---|---|---|---|---|---|---|
| 2 m air temp | [Berkeley Earth Land/Ocean](https://berkeleyearth.org/data/), air temperature over sea ice | January 2025 release (data through Dec 2024) | Native equal-area, 15,984 cells | Where data constrain the field | `Land_and_Ocean_complete.txt`, first table | CC BY-NC 4.0 |
| 2 m air temp | [HadCRUT5](https://www.metoffice.gov.uk/hadobs/hadcrut5/) analysis, ensemble mean | 5.2.0.0 | 5° | Statistically, with masking | `analysis.summary_series.global.monthly.csv` | Open Government Licence v3 |
| 2 m air temp | [NOAAGlobalTemp](https://www.ncei.noaa.gov/products/land-based-station/noaa-global-temp) | 6.1.0 (data through October 2026) | 5° | Yes (neural network over land, ERSSTv6 over ocean) | `aravg.mon.land_ocean.90S.90N` | US Government |
| SST | [ERSSTv6](https://www.ncei.noaa.gov/products/extended-reconstructed-sst), via [NOAA PSL](https://downloads.psl.noaa.gov/Datasets/noaa.ersst.v6/sst.mnmean.nc) | v6 | 2° | Yes | none (complete grid) | No restrictions |
| SST | [COBE-SST2](https://psl.noaa.gov/data/gridded/data.cobe2.html), via NOAA PSL | as distributed by PSL | 1° | Yes (EOF reconstruction) | none (complete grid) | Acknowledge NOAA PSL and JMA |
| SST (check only) | [HadSST4](https://www.metoffice.gov.uk/hadobs/hadsst4/) median | 4.2.0.0 | 5° | No | n/a | Open Government Licence v3 |

The air-temperature trio is the one Copernicus averages for its pre-industrial
offset. GISTEMP is not used, by Copernicus or here, because it begins in 1880 and
so cannot describe 1850–1900. All three are *blended* records: over open ocean they
use sea-surface temperature, not air temperature. IPCC AR6 (WGI Cross-Chapter Box
2.3) assesses that long-term changes in blended surface temperature and in true
near-surface air temperature differ by at most 10%, which makes the blended step a
reasonable estimate for ERA5's 2 m air temperature over the ocean. Copernicus makes
the same assumption.

HadSST4 has no infilling, and too few cells have data through 1850–1900 to average
it in. It is computed and printed as a cross-check only.

Each reconstruction and its published global series are read from the same release,
so the two describe the same data.

### 4.3 Processing

For each reconstruction $k$ separately:

1. **Period means with a coverage rule.** $C^k_P(x,m)$ is the mean over period $P$'s
   years for calendar month $m$ at cell $x$. It is defined only where at least 70%
   of those years have data at that cell. A cell observed in only some years would
   otherwise take a mean biased by which years happened to be observed.
2. **Difference.** $S_k(x,m) = C^k_{1991\text{–}2020}(x,m) - C^k_{1850\text{–}1900}(x,m)$.
   The inputs are anomalies or absolute temperatures; either way, each dataset's
   own reference period cancels in this difference.
3. **Move to a common 1° grid.** Each 1° cell takes the value of the dataset's cell
   it lies in (the one whose centre is nearest). Every reconstruction is coarser
   than 1°, so this keeps each dataset's coverage and area means exactly, where
   interpolating would let a missing neighbour erase real data; step 7 does the
   smoothing. Berkeley Earth is read on its native equal-area grid of 15,984 cells.
   Its 1° file is a resampling that understates polar change: over 1991–2020 its
   Arctic (north of 60°N) mean anomaly is +1.36 °C against +1.48 °C on the native
   grid, enough to lower the global step by about 0.02 °C.
4. **Give each dataset a step where it has no early data.** Where a dataset has
   1991–2020 data at a cell but too little for 1850–1900, the cell is taken to have
   been at that dataset's global-mean anomaly in 1850–1900. That is how the
   producers' own global series treat areas nobody observed (§4.4). The step is
   then the cell's own 1991–2020 anomaly $a_k(x,m)$ minus the dataset's 1991–2020
   global mean $\bar a_k(m)$, plus the dataset's global step $G_k(m)$ from its
   published series:

   $$S_k(x,m) = a_k(x,m) - \bar a_k(m) + G_k(m) + s_k(m) \quad \text{on the empty cells,}$$

   Here $s_k(m)$ is one constant per calendar month, spread evenly over the empty
   cells. It makes the dataset's area-weighted global step (weights
   $w_x = \cos\varphi_x$) equal $G_k(m)$ exactly. It is −0.01 °C on average for
   HadCRUT5, whose series the rule already reproduces, and +0.27 °C for Berkeley
   Earth (§4.4). NOAAGlobalTemp has no empty cells. The anomalies are each
   producer's own: Berkeley Earth's from 1951–1980 and HadCRUT5's from 1961–1990.
   No dataset's values are ever copied into another's.

   The SST reconstructions store absolute temperatures, so their anomalies are
   taken from 1961–1990. With no published SST series used here, $G_k$ is the mean
   over the cells each one observes. In practice neither has a cell with 1961–1990
   data but not 1850–1900 data, so nothing is filled.
5. **Average.** $S$ is the mean of the datasets that have a value at the cell, with
   equal weights. A cell a dataset lacks even in 1991–2020 (0.5% of the globe for
   HadCRUT5; parts of the sea-ice edge for COBE-SST2) is averaged over the others.
6. **Fill remaining holes from the latitude band.** Any cell still missing takes its
   5° latitude band's mean for that month. A band mean keeps polar amplification,
   which a single global constant would not.
7. **Smooth spatially.** A Gaussian with σ ≈ 500 km is applied: σ = 4.5° in latitude
   and 4.5°/cos φ in longitude, wrapping. It is normalized over valid cells (ocean
   only, for SST), so coastal values aren't pulled toward zero. Before 1900,
   structure finer than this comes from the reconstructions' statistical models,
   not from observations.
8. **Reduce to a seasonal curve.** The 12 monthly values at each cell are reduced
   to a mean plus two annual harmonics (§4.5), interpolated to the site's 0.25°
   grid, and added to that source's 1991–2020 field to give its pre-industrial
   field.

For the graphs, each region's pre-industrial offset is its exact daily 1991–2020
offset (§3.1) plus the regional mean of $S$, evaluated on each day of the year.

### 4.4 Why each dataset is held to its own published global series

In 1850–1900 large areas had no observations, mostly in the Arctic, the Southern
Ocean and Antarctica. Those are the regions that have warmed most since. How a
dataset treats them largely sets its global step, and each producer has made its
own considered choice, which is built into the global series it publishes. Read
directly, the grids lose those choices:

| Dataset | Step from its published global series | From its grid, cells with data only | From its grid, after the 70% rule | Area left empty by the 70% rule |
|---|---|---|---|---|
| HadCRUT5 | 0.908 °C | 0.909 | 0.897 | 46% |
| NOAAGlobalTemp | 0.779 | 0.779 | 0.779 | 0% |
| Berkeley Earth | 0.965 | 0.903 (1° file), 0.924 (native grid) | 0.874 (1° file), 0.889 (native grid) | 15% |
| **Mean** | **0.884** | | | |

Annual means of the monthly steps in °C, with HadCRUT5 5.2.0.0, NOAAGlobalTemp
6.1.0 and Berkeley Earth's January 2025 release. Empty area is the average over the
12 months, as a share of the globe's area.

Holding each dataset to its own global step keeps each producer's judgement about
the regions it couldn't observe, and reproduces the datasets' own global numbers.
The IPCC's assessment of this step also works from each dataset's global series.

For NOAAGlobalTemp, whose grid has no gaps, the grid and the published series
already agree, which confirms the comparison is like for like. For Berkeley Earth,
the native grid's step over the cells it covers (0.924) is still 0.041 °C below its
published series (0.965), all of it from the 15% of the globe without early data.

**How the total is spread.** A dataset's published step fixes the *total* over the
cells it didn't observe, but not how that total is shared among them. That needs an
assumption, and we use the one the producers' own series imply: an unobserved
cell's anomaly then equalled the global mean of its time.

- **HadCRUT5's** global series is the average of the cells it observes, which is
  exactly that assumption. Applied to its grid, the rule gives a step of 0.913 °C
  against 0.908 published.
- **Berkeley Earth's** statistical model relaxes to the global mean far from
  observations. The rule accounts for most of its published step (0.926 of 0.965)
  but not all. From 1951 on, its published series runs a constant 0.017 °C warmer
  than the mean of its grid. In 1850–1900 it runs 0.02–0.03 °C *colder*. So its
  published early global treats the unobserved areas as colder than the global mean
  in some way its grid file doesn't record. That remainder is spread evenly, adding
  0.27 °C to each of its empty cells.

The empty cells therefore take each dataset's *own* pattern of present-day warmth.
Two earlier rules borrowed NOAAGlobalTemp's values instead:

- **Until December 2026**, those values were shifted only by the average
  difference over the cells both datasets cover. That carried NOAA's polar
  estimate, the lowest of the three, into all three, and gave a whole-globe step of
  0.846 °C.
- **A first revision** kept NOAA's pattern and shifted it to each published total.
  Berkeley Earth's empty cells then needed +0.67 °C each, which put some
  mid-latitude cells near 2 °C, more than twice the step in the mid-latitude cells
  Berkeley does observe.

**What each dataset says where few observed.** Annual step, by region, in °C:

| Region | Berkeley Earth | HadCRUT5 | NOAAGlobalTemp | Share Berkeley / HadCRUT5 didn't observe |
|---|---|---|---|---|
| Whole globe | 0.96 | 0.91 | 0.78 | 21% / 55% |
| Global (60°S–60°N) | 0.88 | 0.86 | 0.74 | 15% / 51% |
| Arctic Ocean | 2.34 | 2.14 | 1.92 | 71% / 81% |
| Southern Ocean | 1.15 | 0.59 | 0.11 | 90% / 96% |

"Didn't observe" counts a cell lacking 1850–1900 data in any calendar month.
NOAAGlobalTemp has no empty cells only because its own statistical model fills them:
no more observations lie behind its Southern Ocean value than behind the others'.
There the three disagree by more than 1 °C. That region's pre-industrial offset is
therefore a convention, the average of three producers' assumptions, and not a
measurement.

The fill rule moves only the polar air-temperature steps by much. Annual step in
°C:

| Region | Before December 2026 | NOAA pattern, shifted | Each dataset's own pattern (current) |
|---|---|---|---|
| Whole globe | 0.85 | 0.88 | 0.88 |
| Global (60°S–60°N) | 0.82 | 0.84 | 0.83 |
| Arctic Ocean | 1.88 | 2.00 | 2.07 |
| Southern Ocean | 0.24 | 0.40 | 0.61 |

Every other air-temperature region changed by 0.03 °C or less between the last two
rules, and SST steps by 0.01 °C or less, because the SST reconstructions are complete.

### 4.5 Through the year

The reconstructions are monthly, and no daily record reaches 1850–1900 globally.
The step's 12 monthly values at each cell are reduced to a mean plus two annual
harmonics, the least-squares fit that keeps the first three Fourier terms. As a
function of the fraction of the year $\tau$:

$$S(x,\tau) = a_0(x) + \sum_{j=1}^{2}\Big[a_j(x)\cos 2\pi j\tau + b_j(x)\sin 2\pi j\tau\Big]$$

The fit places month $m$'s mean at $\tau = (m - \tfrac12)/12$ and is evaluated on
day $d$ at $\tau = (d + \tfrac12)/366$.

The step really does vary through the year. Warming since 1850–1900 has been
largest in northern winter, mostly because of Arctic amplification. The three
datasets' published series all show it:

| | Jan | Feb | Mar | Apr | May | Jun | Jul | Aug | Sep | Oct | Nov | Dec | Year |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HadCRUT5 | 0.98 | 1.01 | 1.03 | 0.97 | 0.89 | 0.83 | 0.79 | 0.81 | 0.81 | 0.88 | 0.97 | 0.94 | 0.908 |
| NOAAGlobalTemp | 0.83 | 0.86 | 0.85 | 0.85 | 0.78 | 0.69 | 0.68 | 0.70 | 0.76 | 0.80 | 0.80 | 0.76 | 0.779 |
| Berkeley Earth | 1.03 | 1.06 | 1.06 | 1.05 | 0.94 | 0.88 | 0.80 | 0.90 | 0.96 | 0.92 | 1.00 | 1.00 | 0.965 |
| Mean | 0.94 | 0.97 | 0.98 | 0.96 | 0.87 | 0.80 | 0.75 | 0.80 | 0.84 | 0.86 | 0.92 | 0.90 | 0.884 |
| **Our whole-globe step** | 0.94 | 0.97 | 0.98 | 0.95 | 0.87 | 0.80 | 0.77 | 0.79 | 0.84 | 0.88 | 0.90 | 0.92 | 0.885 |

Two harmonics fit the three-dataset monthly means to within 0.011 °C (standard
deviation); one harmonic, Copernicus's choice, leaves 0.027 °C. More terms would
start fitting the month-to-month noise of three datasets that disagree by
0.12–0.23 °C. The fit is why our monthly values differ from the mean row by up to
0.02 °C. Our annual value is 0.001 °C above it, from the few cells HadCRUT5 lacks
even in 1991–2020 (§4.3, step 5) and from the spatial smoothing.

## 5. The globe and the graphs

The globe re-baselines every map cell, so it can't use one table per region. Each
cell carries five seasonal coefficients (`maps/baselines/delta-*.webp`, §8) for
each field, and the shader evaluates the curve of §4.5 per pixel:

- **1991–2020**: from ERA5 monthly means
  ([`reanalysis-era5-single-levels-monthly-means`](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels-monthly-means))
  for 1971–2020, $\Delta_{1991}(x,m) = \frac{1}{30}\sum_{y=1971}^{2000} T(x,y,m) - \frac{1}{30}\sum_{y=1991}^{2020} T(x,y,m)$,
  interpolated bilinearly to the 0.25° grid. OISST's comes from NOAA's two daily
  climatologies, averaged within each month.
- **Pre-industrial**: that plus $S$ (§4).

A region's average of the globe's offsets is therefore a smooth seasonal curve,
while its graph uses the exact daily offset. The difference is what two harmonics
can't follow (largest around the sharp seasonal turns at high latitudes) plus the
noise in the 7-day-smoothed 1971–2000 climatology, which cancels in the graphs but
not on the globe. Graph minus globe-average, by region:

Standard deviation over the year, and the largest single day, in °C:

| Region | Air temp (ERA5, GFS) | ERA5 SST | OISST SST |
|---|---|---|---|
| Global | 0.02 (max 0.05) | 0.01 (max 0.02) | 0.01 (max 0.03) |
| Whole globe | 0.02 (max 0.05) | — | — |
| Tropics | 0.02 (max 0.04) | 0.01 (max 0.03) | 0.01 (max 0.03) |
| Northern Hemisphere | 0.03 (max 0.11) | 0.01 (max 0.02) | 0.02 (max 0.06) |
| Southern Hemisphere | 0.02 (max 0.05) | 0.01 (max 0.03) | 0.01 (max 0.04) |
| Niño 3.4 | 0.03 (max 0.07) | 0.04 (max 0.10) | 0.05 (max 0.15) |
| Pacific Ocean | 0.01 (max 0.04) | 0.01 (max 0.02) | 0.01 (max 0.04) |
| Atlantic Ocean | 0.03 (max 0.07) | 0.01 (max 0.04) | 0.01 (max 0.04) |
| Indian Ocean | 0.02 (max 0.06) | 0.01 (max 0.03) | 0.02 (max 0.05) |
| Arctic Ocean | 0.28 (max 0.88) | 0.04 (max 0.12) | 0.06 (max 0.17) |
| Southern Ocean | 0.13 (max 0.39) | 0.02 (max 0.08) | 0.04 (max 0.10) |

Air temperature over the Arctic and Southern Oceans has the sharpest seasonal cycle,
with a long, flat polar winter, and the largest year-to-year noise, so a smooth
curve fits it worst there.

Both are the same baseline; the graphs are the precise version. A daily table per
pixel would multiply the globe's download by 70, for differences that are hard to
see on a colour map.

## 6. Comparison with Copernicus

Copernicus's Climate Pulse publishes daily whole-globe ERA5 air temperature, and its
figures are the ones usually quoted when a daily record is broken. Same and
different:

| | Copernicus | This site |
|---|---|---|
| Data | ERA5 | ERA5 (and OISST, GFS) |
| 1991–2020 climatology | Daily, 8 harmonics | Same method; matches to 0.0005 °C (s.d.) |
| Pre-industrial datasets | Berkeley Earth, HadCRUT5, NOAAGlobalTemp | Same |
| Their versions | Frozen in December 2023 (NOAAGlobalTemp v5.1) | Current releases (§4.2) |
| Annual step | 0.88 °C | 0.885 °C |
| Through the year | One harmonic, 0.79–0.97 °C on daily values | Two harmonics, 0.76–0.99 °C |
| Regions | Whole globe, Europe | 11 regions, per-cell maps |

So our pre-industrial figures should sit within a few hundredths of a degree of
Copernicus's. The remaining differences come from dataset versions and from the
second harmonic, and both are deliberate: newer releases include corrections, and
the second harmonic fits the datasets' seasonal cycle better (§4.5). Copernicus
documents its offset as accurate enough for twelve-month averages and says shorter
periods need additional assumptions; the seasonal curve is that assumption, here and
there.

**Example: November 2026.** Copernicus reported that daily whole-globe temperature
exceeded 2 °C above pre-industrial on six consecutive days to 23 November, peaking
at 2.24 °C. In our data:

| Date | Copernicus, vs 1991–2020 | This site, vs 1991–2020 | This site, vs 1850–1900 |
|---|---|---|---|
| 16 Nov | +1.081 | +1.081 | 1.984 |
| 17 Nov | +1.070 | +1.070 | 1.974 |
| 18 Nov | +1.102 | +1.102 | **2.006** |
| 19 Nov | +1.160 | +1.160 | **2.064** |
| 20 Nov | +1.228 | +1.227 | **2.132** |
| 21 Nov | +1.270 | +1.269 | **2.175** |
| 22 Nov | +1.332 | +1.332 | **2.237** |
| 23 Nov | +1.342 | +1.342 | **2.248** |
| 24 Nov | +1.294 | +1.294 | **2.200** |
| 25 Nov | +1.263 | +1.263 | **2.169** |
| 26 Nov | +1.295 | +1.295 | **2.202** |
| 27 Nov | +1.376 | +1.376 | **2.283** |

(Copernicus values from its Climate Pulse file of 3 December 2026; ERA5 whole globe,
°C.) Against 1991–2020 the two agree to the thousandth. Against pre-industrial we find
the same six days and the same peak (2.248 °C, reported as 2.24). The run continued
past the report: every day to 27 November, the latest in our record at the time of
writing, stayed above 2 °C. Earlier days above 2.0 in our record are 17–18 November
2023 (2.06, 2.05), 8–11 February 2024 (2.00–2.03), and 2–5 and 12–14 November 2026
(2.00–2.05). 18 November's 2.006 is a good example of §7's first caveat: the threshold
is crossed by six thousandths of a degree, inside an uncertainty of about a tenth.

## 7. Uncertainty and caveats

- **The pre-industrial step is an estimate.** The three datasets' annual steps span
  0.78–0.97 °C, and their monthly steps differ by 0.12–0.23 °C. Copernicus gives a
  likely range of 0.72–0.99 °C for the annual value. A daily anomaly against
  1850–1900 is therefore uncertain by about ±0.1 °C, far more than any processing
  choice here, even though day-to-day *changes* are known to a few thousandths of a
  degree. A day that reads 2.01 °C is "about 2 °C", not "certainly above 2 °C".
- **A single warm day is not a Paris Agreement threshold.** The 1.5 °C and 2 °C
  limits refer to warming averaged over about 20 years. Daily values swing by
  several tenths of a degree with weather.
- **Recent days are provisional.** ERA5's most recent days (ERA5T) and OISST's last
  two weeks are revised when final data arrive, usually by a few hundredths of a
  degree. The graphs draw OISST's preliminary tail as a dotted line. Copernicus's
  press releases are often written from preliminary values too, so a figure in the
  news can differ slightly from the final one.
- **Regions differ.** "Global" on this site is 60°S–60°N, because sea-surface
  temperature under sea ice is fixed near freezing and says little. Air
  temperature also has a "Whole globe" region (from 2014 on), the one to compare
  with whole-planet figures such as Copernicus's.
- **Sources differ.** ERA5, OISST and GFS are different products with different
  1971–2000 climatologies, so their anomalies differ even on the same day. Their
  anomalies against 1991–2020 or pre-industrial are the comparable quantities.
- **Polar pre-industrial offsets are conventions.** Few observations exist for the
  Arctic in 1850–1900, and almost none for the Southern Ocean or Antarctica. The
  three reconstructions' air-temperature steps there range from 1.92 to 2.34 °C
  (Arctic Ocean) and from 0.11 to 1.15 °C (Southern Ocean), set by each producer's
  statistical model and by how we spread its published total (§4.4). Treat those
  regions' pre-industrial curves as indicative. Their 1991–2020 curves are exact.
- **Early SST is biased.** Ship-based measurements carry known biases. Sippel et
  al. (2024) find early-20th-century SST reconstructions too cold by roughly
  0.26 °C around 1900–1930, while concluding that long-term warming since the
  mid-19th century is unaffected.
- **Blended records over the ocean.** The air-temperature step over open ocean
  comes from SST-based records (§4.2, within 10% per AR6).
- **Daily maximum and minimum.** GFS daily-max and daily-min anomalies use the
  daily-mean offset. No reconstruction resolves the day–night range back to 1850.
- **Smooth in space.** The pre-industrial step varies on scales of about 500 km.
  All finer detail comes from the modern data.
- **ERA5 SST changes source in 2007.** ERA5's SST input switches from HadISST2 to
  OSTIA in September 2007, which adds a small step within 1991–2020 that its
  climatology inherits.
- **Regional means are exact only on matching cells.** Each source's regional
  offset is averaged over exactly the cells its daily data covers (OISST's fixed
  land mask, ERA5's SST land mask, or every cell for air temperature), so the
  identity in §1 holds for the graphs.
- **Reconstructions are updated.** New releases revise early data. Rebuilding with a
  newer release changes the pre-industrial step by typically a few hundredths of a
  degree; §8 says how.

Annual-mean offsets for each region, in °C, added to the 1971–2000 anomaly:

| Baseline / series | Global | Whole globe | Tropics | N. Hemi | S. Hemi | Niño 3.4 | Pacific | Atlantic | Indian | Arctic | Southern |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1991–2020 · OISST SST | −0.09 | — | −0.10 | −0.15 | −0.04 | −0.09 | −0.08 | −0.11 | −0.05 | −0.18 | +0.27 |
| 1991–2020 · ERA5 SST | −0.24 | — | −0.23 | −0.31 | −0.18 | −0.17 | −0.23 | −0.27 | −0.19 | −0.26 | +0.03 |
| 1991–2020 · ERA5/GFS air | −0.35 | −0.39 | −0.32 | −0.46 | −0.24 | −0.25 | −0.25 | −0.31 | −0.22 | −1.47 | −0.16 |
| Pre-industrial · OISST SST | +0.46 | — | +0.48 | +0.40 | +0.50 | +0.49 | +0.40 | +0.51 | +0.54 | +0.18 | +0.33 |
| Pre-industrial · ERA5 SST | +0.31 | — | +0.35 | +0.24 | +0.36 | +0.40 | +0.25 | +0.36 | +0.40 | +0.10 | +0.10 |
| Pre-industrial · ERA5/GFS air | +0.48 | +0.49 | +0.47 | +0.48 | +0.49 | +0.48 | +0.38 | +0.48 | +0.50 | +0.60 | +0.45 |

(Positive offsets raise the curve. A 1991–2020 offset is negative where 1991–2020
was warmer than 1971–2000. The OISST and ERA5 SST rows differ because their
1971–2000 climatologies differ (§2). Their anomalies *against pre-industrial* are
the comparable quantities.)

## 8. Files and reproduction

```
uv run scripts/build_baseline_deltas.py          # 1991-2020, then pre-industrial, then offsets + atlases
uv run scripts/build_baseline_deltas.py --baseline preindustrial   # after a reconstruction update
uv run scripts/build_baseline_deltas.py --offsets-only   # e.g. after adding a region
uv run upload-to-s3.py --maps-dir ./maps                 # publish the atlases
```

- `baselines/offsets.json` (committed): every series' daily offsets,
  `{baseline: {source: {dataset: {region: [366 values]}}}}`, indexed by leap-aligned
  day of year. `export_timeseries.py` copies each series' entry into its region JSON
  as `baseline_daily_offsets`, along with `baseline_offsets`, the same table's
  two-harmonic fit, for site versions deployed before the daily tables.
- `baselines/fields/delta-{sst,t2m,oisst}-{1991-2020,preindustrial}.nc`: Δ per
  calendar month on the 0.25° OISST grid, in °C, to be added to a 1971–2000
  anomaly. `sst` and `t2m` apply to ERA5 and GFS; `oisst` to OISST.
- `maps/baselines/delta-{field}-{baseline}.webp` and `manifest.json`, published to
  `sea-surface-temp/baselines/`: the per-cell coefficients for the globe. Each is a
  lossless 1440×3600 WebP of five north-up 0.25° tiles ($a_0$ on top). Each pixel
  holds a 16-bit count in R (high byte) and G (low byte):
  value = −32.768 + 0.002 × count °C. That keeps any day's $\Delta$ within 0.005 °C
  of the full field. The manifest gives the encoding, the tile layout, and which
  atlas applies to each (baseline, source, anomaly dataset).
- `baselines/raw/`: cached downloads (about 7 GB). Delete a file to fetch its newest
  release; delete a reconstruction's grid and published series together so they
  stay from the same release.

The daily tables need the cache to hold every day of 1991–2020 for each region
(`aggregate_archive.py` backfills it), so a new region needs that backfill before
`--offsets-only`; the build stops with an error otherwise. The build takes a few
minutes once downloads are cached. ERA5 monthly means need a CDS account
(`~/.cdsapirc`). Everything else is public.

## References

- Copernicus Climate Change Service: [Climate Bulletin: about the data and analysis](https://climate.copernicus.eu/climate-bulletin-about-data-and-analysis), [Climate Pulse](https://pulse.climate.copernicus.eu/) and [Temperature Q&As](https://climate.copernicus.eu/temperature-qas).
- Gulev, S. K., et al. (2021). Changing state of the climate system. In *Climate Change 2021: The Physical Science Basis* (IPCC AR6 WGI), Chapter 2 and Cross-Chapter Box 2.3.
- Hersbach, H., et al. (2020). The ERA5 global reanalysis. *Q. J. R. Meteorol. Soc.* 146, 1999–2049.
- Hirahara, S., Ishii, M., Fukuda, Y. (2014). Centennial-scale sea surface temperature analysis and its uncertainty. *J. Climate* 27, 57–75 (COBE-SST2).
- Huang, B., et al. (2021). Improvements of the Daily Optimum Interpolation Sea Surface Temperature (DOISST) Version 2.1. *J. Climate* 34, 2923–2939.
- Kennedy, J. J., et al. (2019). An ensemble data set of sea surface temperature change from 1850: the Met Office Hadley Centre HadSST.4.0.0.0 data set. *J. Geophys. Res. Atmos.* 124, 7719–7763.
- Morice, C. P., et al. (2021). An updated assessment of near-surface temperature change from 1850: the HadCRUT5 data set. *J. Geophys. Res. Atmos.* 126, e2019JD032361.
- NOAA NCEI: [ERSST v6](https://www.ncei.noaa.gov/products/extended-reconstructed-sst) and [NOAAGlobalTemp](https://www.ncei.noaa.gov/products/land-based-station/noaa-global-temp) product documentation.
- Rohde, R. A., Hausfather, Z. (2020). The Berkeley Earth Land/Ocean Temperature Record. *Earth Syst. Sci. Data* 12, 3469–3479.
- Sippel, S., et al. (2024). Early-twentieth-century cold bias in ocean surface temperature observations. *Nature* 635, 618–624. [doi:10.1038/s41586-024-08230-1](https://doi.org/10.1038/s41586-024-08230-1)
