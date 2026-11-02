"""Starting values for every dashboard input, so the layout and the tests agree."""

import pandas as pd

from .config import EXAMPLE, MATRIX, PRICE_FLAT, SRC_REAL, TC_EXAMPLE, TYPICAL, WELL_TYPES
from . import model

START = dict(las_source=SRC_REAL, well_type="Vertical oil (conventional)", mode=TYPICAL)


def well_type_inputs(well_type):
    """Inputs whose defaults come from the well type."""
    wt = WELL_TYPES[well_type]
    return dict(area=wt["area"], fvf=wt["fvf"], rf=wt["rf"], q_limit=wt["q_limit"], oil_diff=wt["oil_diff"],
                gas_realized=wt["gas_realized"], loe_fixed=wt["loe_fixed"], loe_var=wt["loe_var"],
                loe_var_gas=wt["loe_var_gas"], capex=wt["capex"])


def params(**overrides):
    """A complete input set (as the page starts), with any values overridden."""
    p = dict(START, **{k: v for k, v in overrides.items() if k in START})
    product = WELL_TYPES[p["well_type"]]["product"]
    ld = model.log_defaults(p["las_source"], overrides.get("upload_key"))
    examples = model.example_wells(product)
    p.update(
        upload_key=None, tc_source=TC_EXAMPLE, prod_source=EXAMPLE, example_lease=examples[0][0],
        api_query=None, lease_query=None, field_query=None, share=1,
        z_top=ld["top"], z_base=ld["base"], gr_col=ld["gr"], rhob_col=ld["rhob"], rt_col=ld["rt"],
        lithology=ld["lithology"], rho_matrix=MATRIX[ld["lithology"]], gr_clean=ld["gr_clean"],
        gr_shale=ld["gr_shale"], rho_fluid=1.0, rw=ld["rw"], vsh_max=0.40, phi_min=0.08, sw_max=0.50,
        fit_start=None, model="hyperbolic", d_term=8.0,
        first_prod=(pd.Timestamp.today() + pd.offsets.MonthBegin(1)).strftime("%Y-%m-01"),
        deck_kind=PRICE_FLAT, wti0=round(model.RECENT["oil"], 2), hh0=round(model.RECENT["gas"], 2), esc=2.5,
        deck=None, wi=100.0, royalty=25.0, sev_oil=4.6, sev_gas=7.5, ad_valorem=2.0, discount=10.0, asking=0.0,
        **well_type_inputs(p["well_type"]),
    )
    p.update(overrides)
    sd = model.shape_defaults(p)
    for k in ("b", "d_eff", "ratio"):
        if k not in overrides:
            p[k] = sd[k]
    if not p.get("fit_start") and sd["fit_dates"]:
        p["fit_start"] = sd["fit_dates"][0]
    if "share" not in overrides:
        p["share"] = sd["n_wells"]
    return p


def custom_deck(n_years=10):
    year = pd.Timestamp.today().year
    return [{"Year": year + i, "WTI ($/bbl)": round(model.RECENT["oil"], 2),
             "Henry Hub ($/MCF)": round(model.RECENT["gas"], 2)} for i in range(n_years)]
