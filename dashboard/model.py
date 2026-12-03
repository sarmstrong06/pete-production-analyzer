"""Appraisal calculations behind the Dash dashboard, with no UI code.

appraise(p) runs the whole chain for one set of inputs: log -> volume in place ->
production forecast -> economics. It returns every number, table and note the
tabs and the PDF report show. monte_carlo(r, table, n) runs the uncertainty tab,
report(r, mc) describes the PDF. Network lookups are cached for a day.
"""

import base64
import functools
import hashlib
import time
from types import SimpleNamespace

import lasio
import numpy as np
import pandas as pd

from welllog.petrophysics import archie_sw, density_porosity, pay_flag, shale_volume
from welllog.volumetrics import net_pay_summary, ogip, ooip

from production import kgs
from production.appraisal import (PRODUCTS, forecast_volumes, full_volumes, priced_history,
                                  recovery_factor_check, secondary_ratio)
from production.decline import MODELS, eur, fit_arps, forecast, prepare_history, type_curve
from production.economics import (BREAKEVEN_MAX, Assumptions, breakeven_price, cash_flow,
                                  escalated_deck, load_henry_hub, load_wti, price_deck, summarize)
from production.rrc import (clean_production, fetch_lease, lease_kind, lease_wells, load_production,
                            lookup_api, normalize_api)
from production.typecurve import build_type_curve, fetch_field_wells
from production.uncertainty import Range, npv_paths, percentiles, scaled_forecasts, tornado, unit_volumes

from .config import (ALIASES, ANALOG, BY_API, BY_LEASE, EXAMPLE, FIELD, KGS_INDEX, LOG_PRESETS, MATRIX,
                     ORANGE, OWN, PRICE_CUSTOM, PRICE_ESC, PRICE_FLAT, REAL_LAS, ROOT, SAMPLE_LAS, SRC_REAL,
                     SRC_SAMPLE, SRC_UPLOAD, TC_EXAMPLE, UNITS, WELL_TYPES)

DAY = 86400


class AppraisalError(Exception):
    """An input problem that stops the appraisal; shown on the named tab."""

    def __init__(self, message, tab="summary"):
        super().__init__(message)
        self.tab = tab


def _copy(v):
    if isinstance(v, (pd.DataFrame, pd.Series)):
        return v.copy()
    if isinstance(v, tuple):
        return tuple(_copy(x) for x in v)
    return v


def cached(ttl=None):
    """Remember results by argument (errors are not remembered). Tables come back as
    copies, so a caller can't change the cached one."""
    def wrap(fn):
        store = {}

        @functools.wraps(fn)
        def inner(*args):
            hit = store.get(args)
            if hit and (ttl is None or time.time() - hit[0] < ttl):
                return _copy(hit[1])
            value = fn(*args)
            store[args] = (time.time(), value)
            return _copy(value)
        inner.cache_clear = store.clear
        return inner
    return wrap


# ---------------------------------------------------------------- data
EXAMPLES = {"oil": load_production(ROOT / "data" / "spraberry_leases.csv"),
            "gas": load_production(ROOT / "data" / "barnett_gas_wells.csv")}
PRICES = {"oil": load_wti(ROOT / "data" / "wti_monthly.csv"),
          "gas": load_henry_hub(ROOT / "data" / "henry_hub_monthly.csv")}
RECENT = {"oil": float(PRICES["oil"]["wti"].tail(12).mean()), "gas": float(PRICES["gas"]["hh"].tail(12).mean())}
UPLOADS = {}  # md5 -> LAS text of files dropped on the page


def save_upload(contents):
    """dcc.Upload contents ('data:...;base64,...') -> key for read_las."""
    text = base64.b64decode(contents.split(",", 1)[1]).decode("utf-8", errors="ignore")
    key = hashlib.md5(text.encode()).hexdigest()
    UPLOADS[key] = text
    return key


@cached()
def read_las(source, upload_key=None):
    if source == SRC_UPLOAD:
        if upload_key not in UPLOADS:
            raise AppraisalError("Upload a LAS file, or pick one of the examples.")
        text = UPLOADS[upload_key]
    else:
        text = (REAL_LAS if source == SRC_REAL else SAMPLE_LAS).read_text()
    try:
        las = lasio.read(text)
    except Exception as e:
        raise AppraisalError(f"Couldn't read that LAS file: {e}") from e
    df = las.df().reset_index()
    df = df.rename(columns={df.columns[0]: "DEPT"})
    header = {item.mnemonic: str(item.value) for item in las.well}
    params = {item.mnemonic: item.value for item in las.params}
    return df, header, params


def default_curve(key, columns):
    return next((c for c in ALIASES[key] if c in columns), columns[0])


def log_defaults(source, upload_key=None):
    """Starting values of the interpretation inputs for a log."""
    log, header, params = read_las(source, upload_key)
    cols = [c for c in log.columns if c != "DEPT"]
    preset = LOG_PRESETS.get(source, {})
    d_min, d_max = float(log["DEPT"].min()), float(log["DEPT"].max())
    return dict(columns=cols, gr=default_curve("GR", cols), rhob=default_curve("RHOB", cols),
                rt=default_curve("RT", cols), d_min=d_min, d_max=d_max,
                top=preset.get("top", d_min), base=preset.get("base", d_max),
                lithology=preset.get("lithology", "Sandstone"), gr_clean=preset.get("gr_clean", 25.0),
                gr_shale=preset.get("gr_shale", 110.0), rw=float(params.get("RW", 0.05) or 0.05),
                api=log_api(header), well=header.get("WELL", "unnamed well"))


def log_api(header):
    return (header.get("API") or "").strip() or (header.get("UWI") or "").strip()


def api_target(text):
    """('TX', 8-digit API) or ('KS', full digits) for a Texas or Kansas API number, else None."""
    parts = kgs.split_api(text or "")
    if parts and parts[0] == "15":
        return "KS", "".join(parts)
    api8 = normalize_api(text or "")
    return ("TX", api8) if api8 else None


# ---------------------------------------------------------------- network lookups (cached a day)
@cached(DAY)
def fetch_rrc(lease_no, district, kind):
    return clean_production(fetch_lease(lease_no, district, kind=kind))


@cached(DAY)
def lookup_rrc(api8):
    return lookup_api(api8)


@cached(DAY)
def lookup_kgs(digits):
    return kgs.lookup_api(digits, index_path=KGS_INDEX)


@cached(DAY)
def fetch_kgs(lease_kid):
    sales = kgs.fetch_lease(lease_kid)
    return kgs.spread_sales(sales), kgs.wells_on_lease(sales)


@cached(DAY)
def field_wells(field_no, kind, n):
    return fetch_field_wells(field_no, kind, n=n)


@cached(DAY)
def well_count(lease_no, district, kind):
    try:
        return len(lease_wells(lease_no, district, kind)) or 1
    except Exception:  # count is a nicety; don't fail the appraisal over it
        return 1


@cached()
def type_curve_for(tc_source, field_query, product, q_limit):
    """Field type curve from the bundled example wells or an RRC field (already fetched)."""
    if tc_source == TC_EXAMPLE:
        wells = EXAMPLES[product]
        label = ("Spraberry (Trend Area), 8 leases" if product == "oil"
                 else "Newark, East (Barnett Shale), 8 wells")
    else:
        f_no, f_n = field_query
        wells, f_name = field_wells(f_no, "Oil" if product == "oil" else "Gas", f_n)
        label = f"{f_name.title()} (field {f_no}), {wells['lease_no'].nunique()} wells"
    return build_type_curve(wells, product, q_limit=q_limit), label


def lookup_by_api(target):
    """Production for an API number: (lease, n_wells, origin, caption lines). Raises on failure."""
    notes = []
    if target[0] == "KS":
        found = lookup_kgs(target[1])
        if not found:
            raise ValueError("The KGS has no oil lease for that API number (the well may be a dry hole or a "
                             "gas well). Run `python fetch_data.py` once to download the KGS lease index if "
                             "you haven't.")
        w = found[0]
        well_txt = f" #{w['well']}" if w["well"] else ""
        notes.append(f"API {w['api']} → {w['lease_name']}{well_txt}, KGS oil lease {w['lease_kid']}, "
                     f"{w['county']} County, Kansas")
        lease, n_wells = fetch_kgs(w["lease_kid"])
        notes.append("Kansas reports oil sales (truckloads), not production: each year's sales are spread "
                     "evenly over its producing months. No casinghead gas is reported.")
        return lease, n_wells, "KGS", notes
    found = lookup_rrc(target[1])
    if not found:
        raise ValueError("The RRC has no wellbore with that API number.")
    w = found[0]
    notes.append(f"API {w['api'][:3]}-{w['api'][3:]} → {w['lease_name']} #{w['well_no']}, "
                 f"{'oil lease' if w['kind'] == 'Oil' else 'gas well ID'} {w['lease_no']} "
                 f"(District {w['district']}), {w['county'].title()} County")
    lease = fetch_rrc(w["lease_no"], w["district"], w["kind"])
    n_wells = well_count(w["lease_no"], w["district"], "Oil") if w["kind"] == "Oil" else 1
    return lease, n_wells, "RRC", notes


def lookup_by_lease(lease_no, district):
    kind = lease_kind(lease_no)
    lease = fetch_rrc(lease_no, district, kind)
    return lease, (well_count(lease_no, district, "Oil") if kind == "Oil" else 1), "RRC", []


def lease_id(lease_no, kind):
    """RRC lease number as printed: gas well IDs are 6 digits with leading zeros."""
    return str(lease_no).zfill(6) if kind == "Gas" else str(lease_no)


def example_wells(product):
    """[(value, label)] for the bundled example leases / gas wells, sorted by name."""
    ex = EXAMPLES[product]
    kind = "Oil" if product == "oil" else "Gas"
    wells = ex.groupby(["lease_no", "lease_name"]).size().reset_index().sort_values("lease_name")
    return [(str(r.lease_no), f"{r.lease_name} ({lease_id(r.lease_no, kind)})") for r in wells.itertuples()]


def production_for(p, product):
    """The production the inputs point at, before any checks:
    (lease or None, n_wells, origin, notes). notes: [(kind, text)]."""
    mode, src = p["mode"], p["prod_source"]
    if mode not in (ANALOG, OWN):
        return None, 1, "RRC", []
    try:
        if src == EXAMPLE:
            ex = EXAMPLES[product]
            lease_no = p.get("example_lease")
            lease = ex[ex["lease_no"] == int(lease_no)] if lease_no else ex.iloc[0:0]
            return (lease if len(lease) else None), 1, "RRC", []
        if src == BY_API and p.get("api_query"):
            lease, n, origin, captions = lookup_by_api(tuple(p["api_query"]))
            return lease, n, origin, [("caption", c) for c in captions]
        if src == BY_LEASE and p.get("lease_query"):
            lease, n, origin, _ = lookup_by_lease(*p["lease_query"])
            return lease, n, origin, []
    except Exception as e:  # network trouble, site changes, no matches
        return None, 1, "RRC", [("error", str(e))]
    return None, 1, "RRC", []


def shape_defaults(p):
    """Decline shape and other-stream ratio the forecast inputs start from: the analog's
    fit, the field's P50 type curve, or the well type's typical values."""
    wt = WELL_TYPES[p["well_type"]]
    product = wt["product"]
    U = UNITS[product]
    b, d_eff, ratio = wt["b"], wt["d_eff"], wt["ratio"]
    lease, n_wells, *_ = production_for(p, product)
    kind_ok = lease is not None and lease["kind"].iloc[0] == ("Oil" if product == "oil" else "Gas")
    fit_dates = []
    if kind_ok and p["mode"] == ANALOG:
        hist = prepare_history(lease, rate=PRODUCTS[product]["rate"])
        if len(hist) >= 4:
            fit = fit_arps(hist, "hyperbolic")
            b, d_eff = float(np.clip(round(fit.b, 2), 0.0, 2.0)), float(np.clip(round(fit.di_annual_eff * 100), 1, 99))
            ratio = secondary_ratio(lease, product, months=None)
    elif p["mode"] == FIELD:
        try:
            tc, _ = type_curve_for(p["tc_source"], _field_key(p), product, wt["q_limit"])
            p50 = tc.fits["P50"]
            b, d_eff = float(np.clip(round(p50.b, 2), 0.0, 2.0)), float(np.clip(round(p50.di_annual_eff * 100), 1, 99))
            ratio = tc.ratio
        except Exception:
            pass
    elif kind_ok and p["mode"] == OWN:
        rate = PRODUCTS[product]["rate"]
        producing = lease[lease[rate] > 0]
        if len(producing):
            peak = producing.loc[producing[rate].idxmax(), "date"]
            fit_dates = [d.strftime("%Y-%m-%d") for d in producing.loc[producing["date"] >= peak, "date"]]
    return dict(b=b, d_eff=d_eff, ratio=float(round(ratio * U["other_scale"], 1)), fit_dates=fit_dates,
                n_wells=n_wells if kind_ok else 1)


def _field_key(p):
    q = p.get("field_query")
    return tuple(q) if q else None


def poor_fit(fit, whose):
    """Warning text when one Arps curve doesn't describe a decline well, else None."""
    problems = []
    if fit.b >= 1.99:
        problems.append("the b-factor hit its 2.0 limit")
    if fit.rmse_log > 0.35:
        problems.append("the months scatter widely around the curve")
    if problems:
        return (f"{whose} decline isn't well described by one curve: {' and '.join(problems)}. Long histories "
                "often include workovers or refracs. Check the chart, and try a later fit start or set the "
                "shape by hand.")
    return None


def money(x):
    if x is None or np.isnan(x):
        return "n/a"
    return f"-${abs(x)/1e6:,.2f}M" if x < 0 else f"${x/1e6:,.2f}M"


def volume(x, product):
    """Volume in the main product's units: bbl for oil, Mcf for gas."""
    if product == "gas":
        return f"{x/1e6:,.2f} Bcf" if x >= 1e6 else f"{x/1e3:,.0f} MMcf"
    return f"{x/1e6:,.2f} MMbbl" if x >= 1e6 else f"{x/1e3:,.0f} Mbbl"


def _num(p, name, label, scale=1.0):
    v = p.get(name)
    if v is None or v == "":
        raise AppraisalError(f"Enter a value for {label}.", "summary")
    return float(v) * scale


# ---------------------------------------------------------------- the appraisal
def appraise(p):
    """Run the appraisal for one set of inputs (dict of input name -> value).

    Returns a namespace of everything computed; names follow the Streamlit app
    (app.py), so the two stay easy to compare. notes[tab] holds (kind, text)
    messages, kind one of caption / info / warning / error / success.
    """
    notes = {k: [] for k in ("prod", "log", "vol", "fc", "econ", "summary")}

    def note(tab, kind, text):
        notes[tab].append((kind, text))

    # Defaults so every name exists whichever branch runs
    analog_hist = analog_fit = analog_fc = hist = fits = forecasts = None
    pdp = pdp_vol = future = rf = rf_assumed = b = d_eff = ratio = first_prod = asking = None
    tc, tc_label, lease_label, cross, verdict_asking = None, "", "", None, None

    # ------------------------------------------------ 1. log and well type
    source = p["las_source"]
    log, header, las_params = read_las(source, p.get("upload_key"))
    preset = LOG_PRESETS.get(source, {})
    api = log_api(header)
    well_name = header.get("WELL", "unnamed well")
    well_type = p["well_type"]
    wt = WELL_TYPES[well_type]
    product = wt["product"]
    P, U = PRODUCTS[product], UNITS[product]
    kind = "Oil" if product == "oil" else "Gas"
    mode = p["mode"]
    rate_unit = U["rate"]

    # ------------------------------------------------ production for the analog / producing modes
    lease, n_wells, prod_origin, prod_notes = production_for(p, product)
    notes["prod"] += prod_notes
    if mode == FIELD:
        try:
            tc, tc_label = type_curve_for(p["tc_source"], _field_key(p), product, wt["q_limit"])
            note("prod", "caption", f"{tc_label} · profile through month {int(tc.profile['t'].max())}")
        except TypeError:  # an RRC field not fetched yet
            note("prod", "info", "Enter an RRC field number and build the type curve, or use the example field.")
        except ValueError as e:
            note("prod", "error", str(e))
    if lease is not None:
        lease_kind_ = lease["kind"].iloc[0]
        lease_label = f"{lease['lease_name'].iloc[0]} ({lease_id(lease['lease_no'].iloc[0], lease_kind_)})"
        own_rate = PRODUCTS["oil" if lease_kind_ == "Oil" else "gas"]["rate"]
        producing_months = int((lease[own_rate] > 0).sum())
        op = lease["operator"].dropna()
        note("prod", "caption", f"{lease_label} · {lease['field'].iloc[0]} · "
                                f"{op.iloc[-1] if len(op) else 'operator n/a'} · {producing_months} producing months")
        if lease_kind_ != kind:
            note("prod", "error", f"This is {'an oil lease' if lease_kind_ == 'Oil' else 'a gas well'}, but the "
                                  f"well type is {product}. Pick a matching well type in step 2.")
            lease = None
        elif producing_months < 6:
            note("prod", "warning", "Fewer than 6 producing months: too little history to fit a decline. "
                                    "Using typical assumptions instead.")
            lease = None
        elif mode == OWN and p["prod_source"] != BY_API:
            note("prod", "caption", "Make sure this production is from the well the log was run in; otherwise "
                                    "the cross-check is meaningless. Looking it up by API number avoids mix-ups.")
    share = 1
    if lease is not None and mode == OWN and n_wells > 1:
        note("prod", "warning", f"This oil lease has {n_wells} wells. Oil is reported for the whole lease, so its "
                                "production may come from several wells.")
        share = max(1, int(p.get("share") or n_wells))
        if share > 1:
            lease = lease.copy()
            for c in ("oil_bbl", "gas_mcf", "bopd", "gas_mcfd"):
                lease[c] = lease[c] / share
            lease_label += f", 1/{share} share"

    has_prod = mode == OWN and lease is not None      # forecast from this well's own history
    use_analog = mode == ANALOG and lease is not None  # decline shape borrowed from another well
    use_tc = mode == FIELD and tc is not None          # decline shape from a field type curve

    # ------------------------------------------------ 2. log interpretation
    cols = [c for c in log.columns if c != "DEPT"]
    gr_col = p.get("gr_col") if p.get("gr_col") in cols else default_curve("GR", cols)
    rhob_col = p.get("rhob_col") if p.get("rhob_col") in cols else default_curve("RHOB", cols)
    rt_col = p.get("rt_col") if p.get("rt_col") in cols else default_curve("RT", cols)
    z_top, z_base = _num(p, "z_top", "the zone top"), _num(p, "z_base", "the zone base")
    lithology = p.get("lithology") or "Sandstone"
    rho_matrix = _num(p, "rho_matrix", "matrix density")
    gr_clean, gr_shale = _num(p, "gr_clean", "GR clean"), _num(p, "gr_shale", "GR shale")
    rho_fluid, rw = _num(p, "rho_fluid", "fluid density"), _num(p, "rw", "Rw")
    vsh_max, phi_min, sw_max = (_num(p, "vsh_max", "the shale cutoff"), _num(p, "phi_min", "the porosity cutoff"),
                                _num(p, "sw_max", "the saturation cutoff"))
    if z_base <= z_top:
        raise AppraisalError("The zone base must be deeper than its top.", "log")
    log = log[(log["DEPT"] >= z_top) & (log["DEPT"] <= z_base)].copy()
    if len(log) < 2:
        raise AppraisalError("The zone holds fewer than two log samples; widen it.", "log")
    if gr_shale <= gr_clean:
        raise AppraisalError("GR shale must be higher than GR clean.", "log")
    log["VSH"] = shale_volume(log[gr_col], gr_clean, gr_shale)
    log["PHI"] = density_porosity(log[rhob_col], rho_matrix, rho_fluid)
    log["SW"] = archie_sw(log[rt_col], log["PHI"], rw)
    log["PAY"] = pay_flag(log["VSH"], log["PHI"], log["SW"], vsh_max, phi_min, sw_max)
    pay = net_pay_summary(log["DEPT"], log["PAY"], log["PHI"], log["SW"])
    missing = log[log[["VSH", "PHI", "SW"]].isna().any(axis=1)]
    if not missing.empty:
        shown = ", ".join(f"{d:g} ft" for d in missing["DEPT"].head(20))
        more = f" and {len(missing) - 20} more" if len(missing) > 20 else ""
        note("log", "warning", f"Missing data at {len(missing)} depth(s), not counted as pay: {shown}{more}")

    # ------------------------------------------------ 3. volumetrics
    area = _num(p, "area", "drainage area")
    fvf = _num(p, "fvf", U["fvf_label"])
    if area <= 0 or fvf <= 0:
        raise AppraisalError("Drainage area and the formation volume factor must be above zero.", "vol")
    if not pay["net_pay_ft"]:
        in_place = 0.0
    elif product == "oil":
        in_place = ooip(area, pay["net_pay_ft"], pay["avg_phi"], pay["avg_sw"], fvf)        # STB
    else:
        in_place = ogip(area, pay["net_pay_ft"], pay["avg_phi"], pay["avg_sw"], fvf) / 1000  # Mcf

    # ------------------------------------------------ 4. production forecast
    d_term = _num(p, "d_term", "terminal decline", 0.01)
    q_limit = _num(p, "q_limit", "the forecast cutoff")
    if has_prod:
        producing = lease[lease[P["rate"]] > 0]
        peak_date = producing.loc[producing[P["rate"]].idxmax(), "date"]
        dates = list(producing.loc[producing["date"] >= peak_date, "date"])
        start = pd.Timestamp(p["fit_start"]) if p.get("fit_start") else dates[0]
        if start not in dates:
            start = dates[0]
        model = p.get("model") or "hyperbolic"
        hist = prepare_history(lease, start, rate=P["rate"])
        if len(hist) < 4:
            raise AppraisalError("Fewer than 4 producing months after the chosen start; pick an earlier month.", "fc")
        fits = {mdl: fit_arps(hist, mdl) for mdl in MODELS}
        forecasts = {mdl: forecast(f, hist, q_limit=q_limit, d_term_annual=d_term) for mdl, f in fits.items()}
        fit, fc = fits[model], forecasts[model]
        well_eur = eur(lease, fc, P["volume"])
        cum = float(lease[P["volume"]].sum())
        if w := poor_fit(fit, "This well's"):
            note("fc", "warning", w)
    else:
        model = "type curve"
        cum = 0.0
        if use_analog:
            analog_hist = prepare_history(lease, rate=P["rate"])
            analog_fit = fit_arps(analog_hist, "hyperbolic")
            analog_fc = forecast(analog_fit, analog_hist, q_limit=wt["q_limit"])
            if w := poor_fit(analog_fit, "The analog's"):
                note("fc", "warning", w)
        elif use_tc and (w := poor_fit(tc.fits["P50"], "The P50 type curve's")):
            note("fc", "warning", w)
        rf_assumed = _num(p, "rf", "the recovery factor", 0.01)
        first_prod = pd.Timestamp(p.get("first_prod") or pd.Timestamp.today() + pd.offsets.MonthBegin(1)).replace(day=1)
        b, d_eff = _num(p, "b", "the b-factor"), _num(p, "d_eff", "the first-year decline", 0.01)
        well_eur = in_place * rf_assumed
        try:
            fit, fc = type_curve(well_eur, first_prod, b, d_eff, d_term_annual=d_term, q_limit=q_limit)
        except ValueError as e:
            raise AppraisalError(str(e), "fc") from e
        if fc.empty:
            note("fc", "warning", f"{U['in_place']} × recovery factor is too small to produce above the forecast "
                                  "cutoff rate at all.")

    # ------------------------------------------------ 5. economics
    wti_hist, hh_hist = PRICES["oil"], PRICES["gas"]
    first_year = int(fc["date"].iloc[0].year) if len(fc) else pd.Timestamp.today().year
    deck_kind = p.get("deck_kind") or PRICE_FLAT
    if deck_kind == PRICE_CUSTOM:
        deck = pd.DataFrame(p.get("deck") or [])
        if not deck.empty:
            deck = deck.apply(pd.to_numeric, errors="coerce").dropna().sort_values("Year")
        if deck.empty:
            raise AppraisalError("The custom price deck needs at least one complete year.", "econ")
        years = deck["Year"].astype(int).to_numpy()
        oil_deck, gas_deck = deck["WTI ($/bbl)"].to_numpy(float), deck["Henry Hub ($/MCF)"].to_numpy(float)
    else:
        wti0, hh0 = _num(p, "wti0", "the WTI price"), _num(p, "hh0", "the Henry Hub price")
        esc = _num(p, "esc", "escalation", 0.01) if deck_kind == PRICE_ESC else 0.0
        n_years = 10 if deck_kind == PRICE_ESC else 1
        years, oil_deck = escalated_deck(first_year, n_years, wti0, esc)
        _, gas_deck = escalated_deck(first_year, n_years, hh0, esc)

    a = Assumptions(
        oil_price=float(oil_deck[0]), gas_price=float(gas_deck[0]),
        oil_diff=_num(p, "oil_diff", "the oil differential"),
        gas_diff_pct=_num(p, "gas_realized", "the gas realized price", 0.01),
        working_interest=_num(p, "wi", "working interest", 0.01), royalty=_num(p, "royalty", "royalty", 0.01),
        severance_oil=_num(p, "sev_oil", "oil severance tax", 0.01),
        severance_gas=_num(p, "sev_gas", "gas severance tax", 0.01),
        ad_valorem=_num(p, "ad_valorem", "ad valorem tax", 0.01),
        loe_fixed=_num(p, "loe_fixed", "fixed LOE"), loe_var=_num(p, "loe_var", "variable LOE"),
        loe_var_gas=_num(p, "loe_var_gas", "variable gas LOE"), capex=_num(p, "capex", "capex"),
        discount_rate=_num(p, "discount", "the discount rate", 0.01),
    )
    rate_pct = f"{a.discount_rate:.0%}"
    if has_prod:
        vol = full_volumes(lease, fc, product)
    else:
        ratio = _num(p, "ratio", U["other"]) / U["other_scale"]
        vol = forecast_volumes(fc, ratio, product)
        if vol.empty:  # nothing to produce: the well still costs its capex
            vol = pd.DataFrame({"date": [first_prod], "oil_bbl": [0.0], "gas_mcf": [0.0], "actual": [False]})
    oil_prices = priced_history(vol, wti_hist, price_deck(vol["date"], years, oil_deck))
    gas_prices = priced_history(vol, hh_hist, price_deck(vol["date"], years, gas_deck))
    other_kw = "gas_prices" if product == "oil" else "oil_prices"
    other_prices = gas_prices if product == "oil" else oil_prices
    main_hist = wti_hist if product == "oil" else hh_hist
    main_now = oil_deck[0] if product == "oil" else gas_deck[0]

    def priced_flat(price, mask=slice(None)):
        """Prices with the main product flat at price for forecast months (history kept)."""
        main = priced_history(vol, main_hist, price)
        kw = {"oil_prices": main, "gas_prices": gas_prices} if product == "oil" else \
             {"oil_prices": oil_prices, "gas_prices": main}
        return {k: v[mask] for k, v in kw.items()}

    full_cf = cash_flow(vol, a, oil_prices=oil_prices, gas_prices=gas_prices, include_capex=True)
    full = summarize(full_cf)
    breakeven = breakeven_price(vol, a, product, **{other_kw: other_prices})
    be_label = f"Breakeven {U['price']} ({U['price_unit']})"
    be_text = f"${breakeven:,.2f}" if not np.isnan(breakeven) else f"> ${BREAKEVEN_MAX[product]:,.0f}"
    annual = full_cf.assign(year=full_cf["date"].dt.year).groupby("year")["net_cf"].sum().reset_index()

    sens = U["sens"]
    sens_full = np.array([cash_flow(vol, a, include_capex=True, **priced_flat(x))["pv"].sum() for x in sens])
    sens_pdp = None
    remaining = None
    if has_prod:
        future = ~vol["actual"].to_numpy()
        pdp_vol = vol[future]
        pdp_cf = cash_flow(pdp_vol, a, oil_prices=oil_prices[future], gas_prices=gas_prices[future])
        pdp = summarize(pdp_cf)
        remaining = float(pdp_cf[P["volume"]].sum())
        sens_pdp = np.array([cash_flow(pdp_vol, a, **priced_flat(x, future))["pv"].sum() for x in sens])
        asking = float(p.get("asking") or 0)
        if asking > 0:
            gap = (pdp.npv - asking) / asking
            verdict_asking = (("success", f"Undervalued: PDP value is {gap:.0%} above the asking price.") if gap > 0.1
                              else ("error", f"Overvalued: PDP value is {-gap:.0%} below the asking price.")
                              if gap < -0.1 else ("info", "Fairly priced: PDP value is within 10% of the asking price."))

    # ------------------------------------------------ cross-check
    if has_prod:
        rf, rf_verdict = recovery_factor_check(well_eur, in_place, wt["rf_typical"], wt["rf_plausible"], wt["label"])
        (lo, hi), (tlo, thi) = wt["rf_plausible"], wt["rf_typical"]
        if np.isnan(rf) or rf > hi or rf < lo:
            cross = ("fail", f"Cross-check failed. {rf_verdict}")
        elif tlo <= rf <= thi:
            cross = ("pass", f"Cross-check passed. {rf_verdict}")
        else:
            cross = ("review", f"Cross-check: review. {rf_verdict}")
    else:
        shape = (f"the decline shape of analog {lease_label}" if use_analog
                 else f"the P50 type curve of {tc_label}" if use_tc else "a typical decline shape")
        cross = ("info", f"EUR is {U['in_place'].lower()} × an assumed {rf_assumed:.0%} recovery factor, "
                         f"produced with {shape}.")
    if source == SRC_SAMPLE:
        note("summary", "info", "The synthetic test well is 12 ft thick with 3.5 ft of pay, so it holds very "
                                "little. Pick the real Kansas example or upload a LAS file to appraise a real well.")

    del priced_flat  # a closure, not a result
    return SimpleNamespace(**{k: v for k, v in locals().items() if k not in ("note",)})


# ---------------------------------------------------------------- uncertainty
def mc_rows(r):
    """Uncertain inputs as (key, label, most likely, low, high), and the keys the tornado moves."""
    oil_w = r.product == "oil"
    h0, phi0, sw0 = r.pay["net_pay_ft"], r.pay["avg_phi"], r.pay["avg_sw"]
    vol_rows = [
        ("area", "Drainage area (acres)", r.area, r.area * 0.75, r.area * 1.5),
        ("h", "Net pay (ft)", h0, h0 * 0.8, h0 * 1.2),
        ("phi", "Porosity (%)", phi0 * 100, phi0 * 90, phi0 * 110),
        ("sw", "Water saturation (%)", sw0 * 100, sw0 * 85, min(sw0 * 115, 95.0)),
        ("fvf", "Bo (rb/stb)" if oil_w else "Bg (rcf/scf)", r.fvf, r.fvf * (0.92 if oil_w else 0.8),
         r.fvf * (1.08 if oil_w else 1.25)),
    ]
    a, od, gd = r.a, r.oil_deck, r.gas_deck
    price_rows = [
        ("wti", "WTI, first forecast year ($/bbl)", float(od[0]), od[0] * 0.7, od[0] * 1.3),
        ("hh", "Henry Hub, first forecast year ($/MCF)", float(gd[0]), gd[0] * 0.7, gd[0] * 1.4),
        ("loe", "Fixed LOE ($/month)", a.loe_fixed, a.loe_fixed * 0.8, a.loe_fixed * 1.3),
    ]
    if r.has_prod:
        rows = [("rem", "Remaining production (% of forecast)", 100.0, 70.0, 125.0)] + price_rows + vol_rows
        return rows, ["rem", "wti", "hh", "loe"]  # the volumetric rows only move the recovery factor
    rf_lo = min(r.wt["rf_typical"][0] * 100, r.rf_assumed * 60)
    rf_hi = max(r.wt["rf_typical"][1] * 100, r.rf_assumed * 140)
    rows = vol_rows + [("rf", "Recovery factor (%)", r.rf_assumed * 100, rf_lo, rf_hi)] + price_rows + \
        [("capex", "Capex ($)", a.capex, a.capex * 0.9, a.capex * 1.25)]
    return rows, [row[0] for row in rows]


def can_simulate(r):
    return bool(r.pay["net_pay_ft"]) and r.in_place > 0


def mc_signature(r):
    """Changes whenever the base case behind the default ranges changes."""
    rows, _ = mc_rows(r)
    return "_".join(f"{row[2]:.6g}" for row in rows) + r.mode + r.well_type


def mc_table(r):
    """Default range table: one row per uncertain input."""
    rows, _ = mc_rows(r)
    return [{"key": k, "Input": lbl, "Low": round(float(lo), 4), "Most likely": round(float(ml), 4),
             "High": round(float(hi), 4)} for k, lbl, ml, lo, hi in rows]


def monte_carlo(r, table, n_sims):
    """Run the simulations for the (possibly edited) range table."""
    rows, npv_keys = mc_rows(r)
    labels = {k: lbl for k, lbl, *_ in rows}
    ranges = {}
    for row in table:
        try:
            lo, ml, hi = (float(row[c]) for c in ("Low", "Most likely", "High"))
        except (TypeError, ValueError):
            raise AppraisalError(f"Fill in every cell for {row['Input']}.", "mc")
        if not lo <= ml <= hi:
            raise AppraisalError(f"{row['Input']}: low ≤ most likely ≤ high is required.", "mc")
        ranges[row["key"]] = Range(lo, ml, hi)
    oil_w = r.product == "oil"
    a, oil_deck, gas_deck = r.a, r.oil_deck, r.gas_deck
    if oil_deck[0] == 0 or gas_deck[0] == 0:  # sampled prices scale the deck by price / first year
        raise AppraisalError("The simulation needs non-zero first-year WTI and Henry Hub prices.", "mc")

    def in_place_of(v):
        if oil_w:
            return ooip(v["area"], v["h"], v["phi"] / 100, v["sw"] / 100, v["fvf"])
        return ogip(v["area"], v["h"], v["phi"] / 100, v["sw"] / 100, v["fvf"]) / 1000

    if r.has_prod:
        actual = r.vol["actual"].to_numpy()
        future = ~actual
        base_main = r.vol[r.P["volume"]].fillna(0).to_numpy(float)
        base_other = r.vol[r.P["other"]].fillna(0).to_numpy(float)
        cum_main = float(base_main[actual].sum())
    else:
        unit_rate, unit_vol = unit_volumes(r.first_prod, r.b, r.d_eff, r.d_term)
        mc_dates = [r.first_prod + pd.DateOffset(months=k) for k in range(len(unit_vol))]
        oil_deck_m, gas_deck_m = price_deck(mc_dates, r.years, oil_deck), price_deck(mc_dates, r.years, gas_deck)

    def simulate(v):
        """EUR, NPV (and for producing wells PDP value and recovery factor) for arrays of inputs."""
        ip = in_place_of(v)
        wti_x, hh_x = v["wti"] / oil_deck[0], v["hh"] / gas_deck[0]
        if r.has_prod:
            f = v["rem"][:, None] / 100
            main = np.where(actual, base_main, base_main * f)
            other = np.where(actual, base_other, base_other * f)
            ov, gv = (main, other) if oil_w else (other, main)
            op = np.where(actual, r.oil_prices, r.oil_prices * wti_x[:, None])
            gp = np.where(actual, r.gas_prices, r.gas_prices * hh_x[:, None])
            full_npv = npv_paths(ov, gv, op, gp, a, loe_fixed=v["loe"])["npv"]
            pdp_npv = npv_paths(ov[:, future], gv[:, future], op[:, future], gp[:, future], a,
                                loe_fixed=v["loe"], include_capex=False)["npv"]
            eur_s = cum_main + base_main[future].sum() * f[:, 0]
            return {"eur": eur_s, "npv": full_npv, "pdp": pdp_npv, "rf": eur_s / ip}
        eur_s = ip * v["rf"] / 100
        main = scaled_forecasts(eur_s, unit_rate, unit_vol, r.q_limit)
        used = np.flatnonzero(main.any(axis=0))
        n_m = int(used[-1]) + 1 if len(used) else 1
        main = main[:, :n_m]
        other = main * r.ratio
        ov, gv = (main, other) if oil_w else (other, main)
        res = npv_paths(ov, gv, oil_deck_m[None, :n_m] * wti_x[:, None], gas_deck_m[None, :n_m] * hh_x[:, None],
                        a, loe_fixed=v["loe"], capex=v["capex"])
        return {"eur": eur_s, "npv": res["npv"]}

    rng = np.random.default_rng(7)  # fixed seed: the same inputs give the same answer
    sims = simulate({k: rg.sample(rng, n_sims) for k, rg in ranges.items()})
    base_vals = {k: np.array([rg.mode]) for k, rg in ranges.items()}
    base_npv = float(simulate(base_vals)["npv"][0])

    def run_one(name, value):
        return float(simulate({**base_vals, name: np.array([value])})["npv"][0])

    tor = tornado(base_npv, run_one, {k: ranges[k] for k in npv_keys})
    tor["input"] = tor["input"].map(labels)
    mc = {"n": n_sims, "eur": percentiles(sims["eur"]), "npv": percentiles(sims["npv"]),
          "chance": float((sims["npv"] > 0).mean()), "npv_samples": sims["npv"], "base_npv": base_npv,
          "tornado": tor, "table": pd.DataFrame(table)}
    if r.has_prod:
        mc["pdp"], mc["rf"] = percentiles(sims["pdp"]), percentiles(sims["rf"])
    return mc


def uncertainty_line(r, mc):
    return (f"{mc['n']:,} simulations: EUR {volume(mc['eur']['P90'], r.product)} (P90) to "
            f"{volume(mc['eur']['P10'], r.product)} (P10); NPV {money(mc['npv']['P90'])} to "
            f"{money(mc['npv']['P10'])}; {mc['chance']:.0%} chance the NPV is positive. Biggest driver: "
            f"{mc['tornado']['input'].iloc[0].split(' (')[0].lower()}.")


# ---------------------------------------------------------------- PDF report
def description(r):
    """One line naming the mode and the production source."""
    return (f"Producing well: {r.lease_label}" if r.has_prod
            else f"Prospect, decline from analog {r.lease_label}" if r.use_analog
            else f"Prospect, field type curve: {r.tc_label}" if r.use_tc
            else "Prospect, typical assumptions")


def report(r, mc=None):
    """Everything on the tabs, as a report description for production.report.build_pdf."""
    from production.decline import nominal_from_effective_annual

    product, U, P, a, pay = r.product, r.U, r.P, r.a, r.pay
    rate_pct, rate_unit = r.rate_pct, r.rate_unit
    full = r.full
    irr_text = f"{full.irr:.0%}" if not np.isnan(full.irr) else "n/a"
    payout_text = f"{full.payout_months:.0f} months" if not np.isnan(full.payout_months) else "never"
    headline = [("Net pay (log)", f"{pay['net_pay_ft']:.1f} ft"), (U["in_place"], volume(r.in_place, product)),
                ("EUR", volume(r.well_eur, product)),
                ("Recovery factor", f"{r.rf:.1%}") if r.has_prod else ("Recovery factor (assumed)", f"{r.rf_assumed:.0%}"),
                (f"NPV @ {rate_pct}", money(full.npv)), ("IRR", irr_text), ("Payout", payout_text),
                (r.be_label, r.be_text)]
    if r.has_prod:
        headline.append((f"Remaining (PDP) value @ {rate_pct}", money(r.pdp.npv)))
    if mc:
        headline += [("EUR P90 / P50 / P10", " / ".join(volume(mc["eur"][q], product) for q in ("P90", "P50", "P10"))),
                     ("NPV P90 / P50 / P10", " / ".join(money(mc["npv"][q]) for q in ("P90", "P50", "P10"))),
                     ("Chance NPV > 0", f"{mc['chance']:.0%}")]

    has_pay = bool(pay["net_pay_ft"])
    log = r.log
    log_section = {
        "heading": "1. Well log",
        "text": [f"Zone evaluated: {r.z_top:,.0f} - {r.z_base:,.0f} ft ({r.lithology.lower()}). A depth counts as pay "
                 f"when shale volume ≤ {r.vsh_max:.2f}, porosity ≥ {r.phi_min:.2f} and water saturation ≤ "
                 f"{r.sw_max:.2f}; depths with missing data never count."],
        "tables": [
            {"title": "Interpretation inputs", "header": ["Input", "Value"], "widths": (55, 45), "rows": [
                ["Curves (GR / density / deep resistivity)", f"{r.gr_col} / {r.rhob_col} / {r.rt_col}"],
                ["GR clean / shale (API)", f"{r.gr_clean:g} / {r.gr_shale:g}"],
                ["Matrix / fluid density (g/cc)", f"{r.rho_matrix:.2f} / {r.rho_fluid:.2f}"],
                ["Rw (ohm-m), Archie a=1, m=2, n=2", f"{r.rw:.3f}"]]},
            {"title": "Results over the pay", "header": ["Result", "Value"], "widths": (55, 45), "rows": [
                ["Gross / net pay", f"{pay['gross_ft']:.1f} ft / {pay['net_pay_ft']:.1f} ft"],
                ["Net-to-gross", f"{pay['net_to_gross']:.0%}"],
                ["Average porosity", f"{pay['avg_phi']:.1%}" if has_pay else "n/a"],
                ["Average water saturation (pore-volume weighted)", f"{pay['avg_sw']:.1%}" if has_pay else "n/a"]]}],
        "charts": [{"type": "log_tracks", "depth": log["DEPT"].to_numpy(), "pay": log["PAY"].to_numpy(),
                    "title": "Log tracks (pay shaded green)",
                    "tracks": [{"x": log[r.gr_col].to_numpy(), "label": "GR (API)"},
                               {"x": log[r.rt_col].to_numpy(), "label": "Rt (ohm-m)", "logx": True},
                               {"x": log["PHI"].to_numpy(), "label": "Porosity"},
                               {"x": log["SW"].to_numpy(), "label": "Water sat."}]}],
    }
    vol_section = {
        "heading": "2. Volumetrics", "text": [U["formula"]],
        "tables": [{"header": ["Input", "Value"], "widths": (55, 45), "rows": [
            ["Drainage area, A", f"{r.area:g} acres"], ["Net pay, h", f"{pay['net_pay_ft']:.1f} ft"],
            ["Porosity, φ", f"{pay['avg_phi']:.1%}" if has_pay else "n/a"],
            ["Water saturation, Sw", f"{pay['avg_sw']:.1%}" if has_pay else "n/a"],
            [U["fvf_label"], f"{r.fvf:g}"], [U["in_place"], volume(r.in_place, product)]]}],
    }

    fit, fc = r.fit, r.fc
    if r.has_prod:
        t_all = np.arange(0, int(fc["t"].max() if len(fc) else r.hist["t"].max()) + 1)
        fc_series = [
            {"x": r.lease["date"], "y": r.lease[P["rate"]].where(r.lease[P["rate"]] > 0), "label": "Actual",
             "style": "scatter", "size": 8},
            {"x": [fit.t0 + pd.DateOffset(months=int(t)) for t in t_all],
             "y": fit.rate(t_all, nominal_from_effective_annual(r.d_term)),
             "label": f"{r.model.capitalize()} fit and forecast", "color": ORANGE}]
        fc_chart = {"type": "xy", "logy": True, "series": fc_series, "xlabel": "",
                    "ylabel": f"{product.capitalize()} rate ({rate_unit})", "title": "Decline curve"}
        fc_rows = [["Model", r.model], ["Fit from", r.hist["date"].iloc[0].strftime("%b %Y")],
                   ["qi", f"{fit.qi:,.0f} {rate_unit}"], ["b-factor", f"{fit.b:.2f}"],
                   ["First-year decline", f"{fit.di_annual_eff:.0%}"], ["Terminal decline", f"{r.d_term:.0%}/yr"],
                   ["Produced to date", volume(r.cum, product)],
                   ["Remaining (forecast)", volume(r.well_eur - r.cum, product)], ["EUR", volume(r.well_eur, product)]]
        fc_text = [f"Arps {r.model} decline fitted to this well's own production ({r.lease_label}), with a robust "
                   "loss on log rate; zero and unreported months excluded."]
    else:
        fc_series = []
        if r.use_analog:
            fc_series.append({"x": r.analog_hist["t"], "y": r.analog_hist["q"],
                              "label": f"Analog actual ({r.lease_label})", "style": "scatter", "size": 8})
        if r.use_tc:
            fc_series += [{"x": r.tc.profile["t"], "y": r.tc.profile[c], "label": lbl, "style": sty, "width": w}
                          for c, lbl, sty, w in [("p10", "Field P10", "dash", 1.2),
                                                 ("p50", "Field P50 type curve", "line", 2.2),
                                                 ("p90", "Field P90", "dash", 1.2)]]
        if len(fc):
            fc_series.append({"x": fc["t"], "y": fc["q"], "label": "Your well (forecast)", "color": ORANGE,
                              "width": 2.4})
        fc_chart = {"type": "xy", "logy": True, "series": fc_series, "ylabel": f"Rate ({rate_unit})",
                    "xlabel": "Months since peak" if r.use_tc else "Months on production", "title": "Forecast"}
        fc_rows = [["EUR = volume in place × recovery factor",
                    f"{volume(r.in_place, product)} × {r.rf_assumed:.0%}"],
                   ["Decline shape", ("analog " + r.lease_label) if r.use_analog else
                    ("P50 type curve, " + r.tc_label) if r.use_tc else "typical for the well type"],
                   ["b-factor / first-year decline", f"{r.b:.2f} / {r.d_eff:.0%}"],
                   ["Terminal decline / cutoff", f"{r.d_term:.0%}/yr / {r.q_limit:g} {rate_unit}"],
                   ["Initial rate", f"{fit.qi:,.0f} {rate_unit}" if len(fc) else "n/a"],
                   ["Producing life", f"{len(fc) / 12:.1f} years"], ["EUR", volume(r.well_eur, product)]]
        fc_text = ["No production history is used for this well: the forecast recovers the volume in place × "
                   "recovery factor before falling below the cutoff rate."]
        if r.use_tc:
            q = r.tc.eurs.quantile([0.1, 0.5, 0.9])
            fc_text.append(f"Type curve from {r.tc.n_wells} wells lined up at their peak month. Field well EUR "
                           f"P90 / P50 / P10: {volume(q[0.1], product)} / {volume(q[0.5], product)} / "
                           f"{volume(q[0.9], product)}.")
    fc_section = {"heading": "3. Production forecast", "new_page": True, "text": fc_text,
                  "tables": [{"header": ["Item", "Value"], "widths": (55, 45), "rows": fc_rows}],
                  "charts": [fc_chart] if fc_chart["series"] else []}

    econ_rows = [["Price outlook", f"{r.deck_kind}: {U['price']} from ${r.main_now:,.2f}"],
                 ["WTI / Henry Hub, first forecast year", f"${r.oil_deck[0]:,.2f}/bbl / ${r.gas_deck[0]:,.2f}/MCF"],
                 ["Oil differential / gas realized",
                  f"{'-' if a.oil_diff < 0 else '+'}${abs(a.oil_diff):.2f}/bbl / {a.gas_diff_pct:.0%} of Henry Hub"],
                 ["Working interest / royalty (NRI)", f"{a.working_interest:.0%} / {a.royalty:.0%} ({a.nri:.1%})"],
                 ["Severance oil / gas, ad valorem", f"{a.severance_oil:.1%} / {a.severance_gas:.1%}, {a.ad_valorem:.1%}"],
                 ["LOE", f"${a.loe_fixed:,.0f}/month + ${a.loe_var:g}/bbl + ${a.loe_var_gas:g}/Mcf"],
                 ["Capex", f"${a.capex:,.0f}"], ["Discount rate", f"{a.discount_rate:.0%}"]]
    res_rows = [[f"NPV @ {rate_pct}", money(full.npv)], ["Undiscounted net cash", money(full.undiscounted)],
                ["IRR", irr_text], ["Payout", payout_text], [r.be_label, r.be_text]]
    if r.has_prod:
        res_rows.append([f"Remaining (PDP) value @ {rate_pct}", money(r.pdp.npv)])
    econ_section = {
        "heading": "4. Economics", "new_page": True,
        "text": ["Monthly cash flow: net revenue after royalty, minus severance and ad valorem taxes, LOE and "
                 "capex, discounted mid-month; production stops at the economic limit."
                 + (" Months already produced use historical WTI and Henry Hub." if r.has_prod else "")],
        "tables": [{"title": "Assumptions", "header": ["Item", "Value"], "widths": (55, 45), "rows": econ_rows},
                   {"title": "Results", "header": ["Result", "Value"], "widths": (55, 45), "rows": res_rows}],
        "charts": [{"type": "bar", "x": r.annual["year"], "y": r.annual["net_cf"] / 1e6,
                    "ylabel": "Net cash flow ($M)", "title": "Annual net cash flow (full-cycle)"}],
    }
    sections = [log_section, vol_section, fc_section, econ_section]
    if mc:
        t = mc["table"]
        ps = ("P90", "P50", "P10")
        sections.append({
            "heading": "5. Uncertainty", "new_page": True,
            "text": [f"{mc['n']:,} Monte Carlo simulations with triangular distributions (low, most likely, high), "
                     "sampled independently; decline shape held fixed. P90 is the low case (90% chance of "
                     "exceeding), P10 the high case."],
            "tables": [
                {"title": "Input ranges", "header": ["Input", "Low", "Most likely", "High"], "widths": (46, 18, 18, 18),
                 "rows": [[row["Input"], f"{float(row['Low']):.4g}", f"{float(row['Most likely']):.4g}",
                           f"{float(row['High']):.4g}"] for _, row in t.iterrows()]},
                {"title": "Results", "header": ["Result", "P90", "P50", "P10"], "widths": (46, 18, 18, 18),
                 "rows": [["EUR"] + [volume(mc["eur"][q], product) for q in ps],
                          [f"NPV @ {rate_pct}"] + [money(mc["npv"][q]) for q in ps]]
                 + ([["PDP value"] + [money(mc["pdp"][q]) for q in ps],
                     ["Recovery factor"] + [f"{mc['rf'][q]:.0%}" for q in ps]] if r.has_prod else [])
                 + [["Chance NPV > 0", f"{mc['chance']:.0%}", "", ""]]}],
            "charts": [{"type": "row", "charts": [
                {"type": "hist", "samples": mc["npv_samples"] / 1e6, "xlabel": f"NPV @ {rate_pct} ($M)",
                 "marks": {q: mc["npv"][q] / 1e6 for q in ps}, "title": "NPV distribution"},
                {"type": "tornado", "labels": [s.split(" (")[0] for s in mc["tornado"]["input"]],
                 "low": (mc["tornado"]["low"] - mc["base_npv"]) / 1e6,
                 "high": (mc["tornado"]["high"] - mc["base_npv"]) / 1e6,
                 "xlabel": "Change in NPV ($M)", "title": "What moves NPV most"}]}],
        })
    sources = ["Petrophysics and volumetrics: PETE Python Log Reader (Archie water saturation, density porosity, "
               "linear gamma-ray shale volume)."]
    if r.source == SRC_REAL:
        sources.append(LOG_PRESETS[SRC_REAL]["note"])
    if r.lease is not None and r.prod_origin == "KGS":
        sources.append("Production: Kansas Geological Survey (oil sales, spread evenly within each year).")
    elif r.lease is not None or r.use_tc:
        sources.append("Production: Texas Railroad Commission Production Data Query (oil by lease, gas by well).")
    sources += ["Historical prices: FRED, WTI (MCOILWTICO) and Henry Hub (MHHNGSP).",
                "Screening-level estimate from public data and stated assumptions; not a reserves report."]
    return {
        "title": f"Upstream appraisal: {r.well_name}",
        "subtitle": f"{r.well_type} · {description(r)[0].lower() + description(r)[1:]}"
                    + (f" · API {r.api}" if r.api else ""),
        "generated": f"Generated {pd.Timestamp.today():%B %d, %Y} with the PETE Production Analyzer",
        "headline": headline, "verdict": r.cross, "sections": sections, "sources": sources,
        "footer": f"{r.well_name} · upstream appraisal",
    }
