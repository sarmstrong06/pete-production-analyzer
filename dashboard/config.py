"""Dashboard constants: well types, units, appraisal modes, log presets, colors."""

from pathlib import Path

import numpy as np
import welllog

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_LAS = Path(welllog.__file__).resolve().parent.parent / "data" / "sample.las"
REAL_LAS = ROOT / "data" / "logs" / "nuss_1.las"
KGS_INDEX = ROOT / "data" / "raw" / "all_kansas_leases.zip"

# Categorical chart colors in fixed order; grays for chrome
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
MUTED = "#898781"
MODEL_COLOR = {"hyperbolic": ORANGE, "exponential": AQUA, "harmonic": YELLOW}

# Common LAS mnemonics for each curve, first match wins
ALIASES = {
    "GR": ["GR", "GRC", "SGR", "CGR", "GR_EDTC"],
    "RHOB": ["RHOB", "RHOZ", "DEN", "ZDEN"],
    "RT": ["RT", "ILD", "RILD", "LLD", "AT90", "RDEP", "RD"],
}

# Starting assumptions by well type; every one is editable in the dashboard.
# ratio: gas-oil ratio (Mcf/bbl) for oil wells, condensate yield (bbl/Mcf) for gas wells.
# fvf: Bo (rb/stb) for oil, Bg (rcf/scf) for gas. q_limit: per day in the main product.
WELL_TYPES = {
    "Vertical oil (conventional)": dict(
        product="oil", area=40.0, rf=15.0, rf_typical=(0.10, 0.25), rf_plausible=(0.05, 0.40),
        label="a vertical conventional oil well", b=0.6, d_eff=35.0, q_limit=3.0, ratio=1.0,
        fvf=1.30, capex=2_500_000.0, loe_fixed=4000.0, loe_var=6.0, loe_var_gas=0.0,
        oil_diff=-1.50, gas_realized=70.0,
        note="A vertical well in a conventional sandstone or carbonate drains roughly 40 acres "
             "and recovers 10-25% of oil in place on primary production."),
    "Horizontal oil (tight)": dict(
        product="oil", area=200.0, rf=8.0, rf_typical=(0.03, 0.15), rf_plausible=(0.01, 0.30),
        label="a horizontal tight-oil well", b=1.1, d_eff=70.0, q_limit=5.0, ratio=2.0,
        fvf=1.30, capex=8_000_000.0, loe_fixed=8000.0, loe_var=4.0, loe_var_gas=0.0,
        oil_diff=-1.50, gas_realized=70.0,
        note="A fractured horizontal well with a ~10,000 ft lateral drains roughly "
             "200 acres and recovers 3-15% of oil in place."),
    "Vertical gas (conventional)": dict(
        product="gas", area=160.0, rf=70.0, rf_typical=(0.50, 0.85), rf_plausible=(0.30, 0.95),
        label="a conventional gas well", b=0.5, d_eff=25.0, q_limit=25.0, ratio=0.005,
        fvf=0.005, capex=2_000_000.0, loe_fixed=3000.0, loe_var=2.0, loe_var_gas=0.30,
        oil_diff=-5.00, gas_realized=90.0,
        note="A vertical well in a conventional gas sand drains roughly 160 acres. Gas "
             "expands as pressure drops, so 50-85% of gas in place is typically recovered."),
    "Horizontal gas (shale)": dict(
        product="gas", area=100.0, rf=25.0, rf_typical=(0.10, 0.35), rf_plausible=(0.05, 0.50),
        label="a horizontal shale gas well", b=1.2, d_eff=65.0, q_limit=50.0, ratio=0.002,
        fvf=0.0045, capex=5_500_000.0, loe_fixed=6000.0, loe_var=2.0, loe_var_gas=0.50,
        oil_diff=-5.00, gas_realized=90.0,
        note="A fractured horizontal shale gas well drains roughly 80-120 acres and "
             "recovers 10-35% of gas in place."),
}

# Units and wording for each main product
UNITS = {
    "oil": dict(rate="bbl/day", vol="bbl", in_place="Oil in place", abbr="OOIP", price="WTI",
                price_unit="$/bbl", other="Gas-oil ratio", other_unit="scf/bbl", other_scale=1000,
                other_step=100.0, fvf_label="Oil formation volume factor, Bo (rb/stb)", fvf_step=0.05,
                fvf_help="Reservoir barrels per stock tank barrel. Oil shrinks as gas leaves it at the surface.",
                formula="OOIP = 7758 × A × h × φ × (1 − Sw) / Bo", sens=np.arange(30, 125, 5.0)),
    "gas": dict(rate="Mcf/day", vol="Mcf", in_place="Gas in place", abbr="OGIP", price="Henry Hub",
                price_unit="$/MCF", other="Condensate yield", other_unit="bbl/MMcf", other_scale=1000,
                other_step=1.0, fvf_label="Gas formation volume factor, Bg (rcf/scf)", fvf_step=0.0005,
                fvf_help="Reservoir cubic feet per standard cubic foot. Gas expands roughly 100-250× "
                         "on its way to the surface, so Bg is small.",
                formula="OGIP = 43,560 × A × h × φ × (1 − Sw) / Bg", sens=np.arange(1.0, 8.5, 0.5)),
}

# Appraisal modes and where production comes from
TYPICAL = "Prospect: typical assumptions"
ANALOG = "Prospect: decline from an analog well"
FIELD = "Prospect: field type curve"
OWN = "Producing well: its own production"
MODE_SHORT = {TYPICAL: "Typical assumptions", ANALOG: "Analog well", FIELD: "Field type curve",
              OWN: "Producing well"}
MODE_HELP = {
    TYPICAL: "No production data. EUR = volume in place × recovery factor, with a typical "
             "decline shape for the well type.",
    ANALOG: "A similar nearby well's production sets the decline shape and the ratio of the "
            "other stream. Your log still sets the size: volume in place × recovery factor.",
    FIELD: "Many wells in the same field set a typical decline (the P50 type curve), so one odd "
           "neighbor can't skew it. Your log still sets the size.",
    OWN: "This well's own production history sets the forecast. The recovery factor "
         "(EUR ÷ volume in place) becomes a cross-check between the log and the production.",
}
TC_EXAMPLE, TC_RRC = "Example field (bundled)", "Any Texas field (RRC)"
EXAMPLE, BY_API, BY_LEASE = "Example well", "Find by API number", "Enter RRC lease / gas well ID"
PRICE_FLAT, PRICE_ESC, PRICE_CUSTOM = "Flat", "Escalating", "Custom deck"
MATRIX = {"Sandstone": 2.65, "Limestone": 2.71, "Dolomite": 2.87}  # grain density, g/cc

# Log sources. The real example's zone and lithology come from the KGS well page
# (formation tops from the geologist's report).
SRC_SAMPLE, SRC_REAL, SRC_UPLOAD = "Synthetic test well", "Real example: Nuss 1, Kansas", "Upload a LAS file"
LOG_PRESETS = {
    SRC_REAL: dict(top=3106.0, base=3342.0, lithology="Limestone", gr_clean=15.0, gr_shale=100.0,
                   note="Nuss 1 (API 15-009-25378), Barton County, Kansas: discovery well of the Galatia "
                        "East field, producing from the Lansing-Kansas City limestones (3,106-3,342 ft). "
                        "Log courtesy of the Kansas Corporation Commission via the Kansas Geological Survey."),
}
