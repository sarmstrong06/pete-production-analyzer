# PETE Production Analyzer

An upstream appraisal dashboard that takes an oil or gas well from rock to
dollars. Upload a LAS well log and it works out:

1. **Well log** → net pay, porosity, water saturation (via the
   [PETE Python Log Reader](../pete-python-log-reader))
2. **Volumetrics** → original oil in place (OOIP) or gas in place (OGIP)
3. **Production forecast** → EUR, in one of four modes:

   | Mode | Production data | How the forecast is built |
   |---|---|---|
   | **Prospect: typical assumptions** | None | EUR = volume in place × assumed recovery factor, with a typical decline shape for the well type |
   | **Prospect: decline from an analog** | A *similar* well | Same EUR, but the decline shape (b, first-year decline) and the other stream's ratio (gas-oil ratio or condensate yield) come from the analog's actual production. Your log sets the size; the analog sets the shape. |
   | **Prospect: field type curve** | *Many* wells in a field | Same EUR, shaped like the field's P50 type curve: the wells are lined up at their peak month and the median rate is taken each month, so one odd neighbor can't skew the shape. P10/P90 profiles show the spread. |
   | **Producing well** | The *same* well | Arps decline fitted to the well's own history. The recovery factor (EUR ÷ volume in place) becomes a cross-check between the log and the production. |

   Production is found from the log's **API number**: Texas wells (42-...) from
   the Railroad Commission, Kansas oil wells (15-...) from the Kansas Geological
   Survey. Texas wells can also be fetched by RRC lease number / gas well ID, or
   picked from the bundled examples (Spraberry oil leases, Barnett Shale gas wells).
4. **Economics** → DCF: NPV, IRR, payout, breakeven price (WTI for oil wells,
   Henry Hub for gas wells), and for producing wells, the remaining (PDP) value
   against an asking price. Forecast prices come from a flat, escalating, or
   custom yearly price deck.
5. **Uncertainty** → Monte Carlo: each uncertain input gets a low / most likely /
   high range and the appraisal runs thousands of times, giving P90 / P50 / P10
   EUR and NPV, the chance the NPV is positive, and a tornado chart of what
   matters most.
6. **PDF report** → one click on the Summary tab downloads the whole appraisal:
   key results, cross-check, log tracks, forecast, economics and uncertainty.

Four well types set the starting assumptions (drainage area, recovery factor
range, decline shape, costs): vertical conventional oil, horizontal tight oil,
vertical conventional gas, and horizontal shale gas. All are editable.

## Setup

The dashboard uses the [PETE Python Log Reader](https://github.com/sarmstrong06/pete-python-log-reader)
for petrophysics, installed from the folder next to this one. Clone both side by side:

```bash
git clone https://github.com/sarmstrong06/pete-python-log-reader.git
git clone https://github.com/sarmstrong06/pete-production-analyzer.git
cd pete-production-analyzer
python3 -m venv ~/.venvs/well-log
source ~/.venvs/well-log/bin/activate
pip install -r requirements.txt
python fetch_data.py   # optional: refreshes data/ and downloads the Kansas lease index
```

Python 3.10+ (developed on Ubuntu under WSL). `requirements.txt` installs the log
reader as an editable package, so `import welllog` works and picks up changes to
the log reader immediately. The Kansas API lookup needs the lease index that
`fetch_data.py` downloads; everything else works without it.

## Run

```bash
python dash_app.py
```

Then open http://localhost:8050. This is the dashboard built with Plotly Dash and
Dash Mantine Components (light and dark themes). The original Streamlit version
still works too: `streamlit run app.py`, then http://localhost:8501.

## Tests

```bash
python -m pytest
```

Unit tests check the decline math against known Arps curves, the cash flow
against hand calculations, the IRR and breakeven solvers, price decks, type
curves (recovering a known shared decline), the vectorized Monte Carlo cash flow
(against the regular one), the PDF builder, the recovery factor verdicts, and the
RRC page parsing (against saved copies of real RRC pages in `tests/fixtures/`).
`tests/test_app.py` runs the whole Streamlit dashboard headlessly for every well type and
mode, including the uncertainty tab and the PDF report; `tests/test_dash_app.py` does
the same for the Dash version's calculations and views. No test uses the network.

## Data

- `data/spraberry_leases.csv`: monthly oil and casinghead gas for 8 horizontal-well
  leases in the Spraberry (Trend Area) field, District 08 (Midland Basin).
- `data/barnett_gas_wells.csv`: monthly gas and condensate for 8 gas wells in the
  Newark, East (Barnett Shale) field, District 09, Tarrant County, with 20+ years
  of history each.
- `data/wti_monthly.csv`, `data/henry_hub_monthly.csv`: monthly WTI and Henry Hub
  spot prices from FRED (series MCOILWTICO, MHHNGSP).
- Refresh all of these with `python fetch_data.py`. Production comes from the RRC
  [Production Data Query](https://webapps.rrc.texas.gov/PDQ/); API lookups use the
  RRC [Wellbore Query](https://webapps2.rrc.texas.gov/EWA/wellboreQueryAction.do).
- `data/logs/nuss_1.las`: a real log, Nuss 1 (API 15-009-25378), Barton County,
  Kansas, courtesy of the Kansas Corporation Commission via the KGS. See the
  worked example below.
- The synthetic test well is the log reader's 12 ft sample, for testing only.

## Worked example: Nuss 1, Kansas

A real well, end to end. Pick **Real example: Nuss 1, Kansas** in the sidebar,
well type **Vertical oil**, mode **Producing well**.

Nuss 1 is the discovery well of the Galatia East field (drilled January 2010),
producing from the Lansing-Kansas City limestones. The zone (3,106-3,342 ft) and
lithology come from the KGS formation tops; the production is found from the
log's API number.

| Step | Result |
|---|---|
| Log, Lansing-Kansas City, limestone matrix | 23 ft net pay, 17.8% porosity, 22.9% water saturation |
| Volumetrics, 40 acres, Bo 1.3 | 754 Mbbl oil in place |
| Production (KGS, by API number) | 180 Mbbl produced 2010-2026; EUR 203 Mbbl |
| Cross-check | Recovery factor 27%, just above the typical 10-25% for a vertical conventional well |

The cross-check says "worth a second look": a 27% recovery factor suggests the well
drains more than the assumed 40 acres (or the pay is thicker than the cutoffs
count). Raising the drainage area to about 50 acres brings it into the typical
range. This is the kind of reconciliation between log and production the
dashboard is built for.

**As a prospect.** Appraised before drilling (mode **Prospect: typical
assumptions**), the same log gives P90 / P50 / P10 EUR of 90 / 131 / 181 Mbbl and
an 86% chance of a positive NPV, with recovery factor and drainage area the
biggest drivers. The well went on to make 203 Mbbl, above the P10: consistent
with the cross-check's hint that it drains more rock than a typical well.

### Screenshots

The Nuss 1 log appraised as a prospect:

![Summary: rock to dollars for the Nuss 1 log as a prospect](docs/screenshots/summary.png)

![Well log tracks over the Lansing-Kansas City, pay shaded](docs/screenshots/well_log.png)

![Economics: drilling decision, cash flow and price sensitivity](docs/screenshots/economics.png)

![Uncertainty: P90/P50/P10, NPV distribution and tornado](docs/screenshots/uncertainty.png)

Decline curves fitted to a Spraberry lease (Texas RRC data), and a horizontal
prospect shaped like the Spraberry P50 type curve:

![Decline curves fitted to a Spraberry lease](docs/screenshots/forecast.png)

![A horizontal prospect shaped like the field's P50 type curve](docs/screenshots/type_curve.png)

The screenshots show only public data. Kansas monthly production, which the KGS
licenses for research use rather than redistribution, is fetched live by the
dashboard but not reproduced here.

## Method

**Evaluating the log** (`app.py`, using the log reader)
- A zone window limits the evaluation to the producing formation. Whole-well logs
  contain salt, anhydrite and other zones that can falsely pass the pay cutoffs.
- Lithology sets the matrix density for density porosity: 2.65 g/cc sandstone,
  2.71 limestone, 2.87 dolomite.

**Matching a log to its production** (`production/rrc.py`)
- The LAS header's `API` (or `UWI`) number is normalized to the 8-digit Texas form
  (county + well) and looked up in the RRC Wellbore Query, which returns the well's
  district and lease number (5 digits, oil) or gas well ID (6 digits, gas).
- Oil is reported per lease. If the lease has several wellbores, the dashboard says
  so and divides lease volumes equally between them (editable).
- Kansas API numbers (state 15) go to the KGS instead (`production/kgs.py`): the
  KGS lease index (downloaded by `fetch_data.py`) links the well to its oil lease.
  Kansas reports oil **sales**
  (truckloads sold), not production, so monthly volumes are lumpy; each year's
  sales are spread evenly over that year's producing months before fitting.
  Kansas oil leases report no casinghead gas.

**Log-only type curve** (`production/decline.type_curve`)
- Target EUR = volume in place × recovery factor. The decline shape (b, first-year
  decline) comes from well-type defaults or a hyperbolic fit to an analog; the
  initial rate is solved so the forecast recovers exactly the target EUR before
  falling below the cutoff rate.
- An analog can't supply a recovery factor: that needs the analog's own volume in
  place, i.e. its log. The recovery factor stays a user input.
- Analog ratios are lifetime averages; an oil well's late-life gas-oil ratio rises
  as reservoir pressure falls and would overstate a new well's gas.

**Field type curves** (`production/typecurve.py`)
- Wells come from the bundled example fields or any Texas field: the RRC field
  lease list is sampled for recent wells still producing (skipping disposal,
  brine and injection wells), and each kept well needs 24+ months after its peak.
- Each well is aligned at its peak month. At each month, the 90th / 50th / 10th
  percentile rate across the wells gives the P10 / P50 / P90 profiles; the profile
  stops when fewer than 30% of the wells (and fewer than 3) still report.
- An Arps curve fitted to the P50 profile sets the new well's shape. Each well's
  own fit gives the spread of field well EURs.

**Decline curves** (`production/decline.py`)
- Fitted to the main product: oil rate (bbl/day) for oil wells, gas rate (Mcf/day)
  for gas wells. The other stream is forecast as a ratio to it.
- Fits start at peak rate by default; the fit window can be moved later to skip a
  workover or refrac.
- Zero and unreported months are excluded. Fits use log(rate) with a robust
  (soft L1) loss, so partial-downtime months don't drag the curve down.
- Hyperbolic forecasts switch to exponential at a terminal decline (default 8%/yr),
  so b > 1 can't forecast infinite reserves.
- The dashboard flags fits where b hits its 2.0 limit or the months scatter widely:
  long histories often contain refracs that one curve can't describe.

**Economics** (`production/economics.py`)
- Monthly cash flow: net revenue (after royalty) − severance and ad valorem taxes −
  fixed and variable LOE ($/bbl and $/Mcf) − capex, discounted mid-month.
- Production stops at the economic limit (last month with positive operating cash).
- Past months use historical WTI and Henry Hub; forecast months use the price deck.
  After the deck's last year, prices stay flat.
- Default assumptions (25% royalty, Texas severance 4.6% oil / 7.5% gas, LOE and
  capex by well type) are typical values, all editable in the dashboard.

**Uncertainty** (`production/uncertainty.py`)
- Triangular distributions (low, most likely, high) for each input, sampled
  independently, 1,000-5,000 runs with a fixed seed (the same inputs always give
  the same answer).
- Prospects vary drainage area, net pay, porosity, water saturation, Bo or Bg,
  recovery factor, first-year prices (scaling the whole deck), capex and fixed LOE.
  Producing wells vary remaining production (± % of the forecast), prices and
  LOE; their produced months keep actual volumes and prices. The volumetric inputs
  also vary, which turns the recovery factor cross-check into a range.
- All runs are computed at once as a matrix with the same cash flow rules as
  `economics.cash_flow` (a test checks they match). The decline shape is held
  fixed, so each run's EUR rescales the same type curve.
- P90 is the low case (90% of runs do at least this well), P10 the high case.
- The tornado moves each input to its low and high value with the others at most
  likely.

**PDF report** (`production/report.py`)
- The dashboard describes the report as data (sections of text, tables and chart
  specs); the module lays it out with fpdf2 and draws the charts with matplotlib,
  with no Streamlit dependency. The DejaVu font that ships with matplotlib handles
  symbols like φ and ≤.

**Cross-check** (`production/appraisal.py`)
- Each well type has a typical and a plausible recovery factor range, e.g. tight
  oil 3–15% (plausible 1–30%), conventional gas 50–85% (plausible 30–95%).
  Outside the plausible range, the log and the production almost certainly don't
  describe the same rock volume.

## Limitations

- RRC oil volumes are per lease; splitting them equally between wellbores is an
  approximation (wells on a lease rarely produce equally).
- The API lookup covers Texas (state code 42) and Kansas oil wells (15). Kansas
  data is fetched live, not stored: KGS licenses the monthly volumes for research
  use, not redistribution.
- Field type curves sample recent wells by lease number; RRC lease numbers rise
  over time but don't record completion design, so wells of different designs can
  mix. Oil type curves inherit the lease-level reporting of RRC oil volumes.
- The Monte Carlo samples inputs independently (no correlations, e.g. between
  porosity and water saturation) and holds the decline shape fixed.
- Spreading Kansas sales evenly within each year smooths out real month-to-month
  changes.
- The price deck is entered by hand (flat, escalating or custom); there is no
  live futures strip.
- Gas in place uses a single Bg; it doesn't model adsorbed gas, which matters in
  some shales.

## License

Code: MIT (see `LICENSE`). Data keeps its sources' terms: Texas RRC production
and FRED prices are public; the Nuss 1 log is courtesy of the Kansas Corporation
Commission via the KGS.
