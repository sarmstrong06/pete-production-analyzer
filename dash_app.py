"""Upstream appraisal dashboard (Dash + Dash Mantine Components).

Same appraisal as the Streamlit app (app.py): well log -> volume in place ->
production forecast -> value, with uncertainty and a PDF report.

Run from the project folder with:  python dash_app.py   then open http://localhost:8050

How it fits together:
- dashboard/layout.py builds the page. Every appraisal input has the id
  {"type": "p", "name": ...}, so update() below receives them all as one dict.
- dashboard/model.py does the calculations (no UI code); dashboard/views.py and
  figures.py turn a result into cards and charts.
- The small callbacks reset inputs to sensible defaults when the log, well type,
  mode or production source changes, like the Streamlit app's widget keys did.
"""

import hashlib
import json
import re
from collections import OrderedDict

from dash import ALL, Dash, Input, Output, State, _dash_renderer, ctx, dcc, no_update
import dash_mantine_components as dmc

# Dash 4.5 ships React 18 and 19 but loads 18 by default; Mantine Components 3 needs 19
_dash_renderer._set_react_version("19.2.4")

from production.report import build_pdf

from dashboard import model, views
from dashboard.config import (ANALOG, BY_API, BY_LEASE, EXAMPLE, FIELD, MATRIX, MODE_HELP, OWN, PRICE_CUSTOM,
                              PRICE_ESC, SRC_UPLOAD, TC_RRC, UNITS, WELL_TYPES)
from dashboard.defaults import custom_deck, well_type_inputs
from dashboard.layout import (HIDE, NAVBAR, SHAPE_DESC, SHOW, build, date_options, example_label, log_caption,
                              pid)

FONTS = "https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap"
DATES_CSS = dmc.styles.DATES if isinstance(dmc.styles.DATES, list) else [dmc.styles.DATES]

app = Dash(__name__, external_stylesheets=[FONTS, *DATES_CSS], title="Upstream Appraisal",
           update_title=None, suppress_callback_exceptions=False)
server = app.server
app.layout = build


class Recent(OrderedDict):
    """Keeps the last few results, so switching back and forth is instant."""

    def __init__(self, size):
        super().__init__()
        self.size = size

    def put(self, key, value):
        self[key] = value
        self.move_to_end(key)
        while len(self) > self.size:
            self.popitem(last=False)


RESULTS, SIMS = Recent(30), Recent(30)


def show(flag):
    return SHOW if flag else HIDE


# ---------------------------------------------------------------- the appraisal
@app.callback(
    Output("well-strip", "children"), Output("summary-body", "children"), Output("log-body", "children"),
    Output("vol-body", "children"), Output("fc-body", "children"), Output("econ-body", "children"),
    Output("deck-chart", "children"), Output("prod-notes", "children"), Output("result-token", "data"),
    Output("fc-own-wrap", "style"), Output("fc-pros-wrap", "style"), Output("ratio-wrap", "style"),
    Output("asking-wrap", "style"), Output("share-wrap", "style"),
    Input({"type": "p", "name": ALL}, "value"), Input("deck-table", "data"), Input("upload-key", "data"),
    Input("api-query", "data"), Input("lease-query", "data"), Input("field-query", "data"), Input("dark", "checked"),
)
def update(values, deck, upload_key, api_query, lease_query, field_query, dark):
    names = [item["id"]["name"] for item in ctx.inputs_list[0]]
    p = dict(zip(names, values), deck=deck, upload_key=upload_key, api_query=api_query, lease_query=lease_query,
             field_query=field_query)
    token = hashlib.md5(json.dumps(p, sort_keys=True, default=str).encode()).hexdigest()
    try:
        r = RESULTS.get(token) or model.appraise(p)
    except model.AppraisalError as e:
        err = views.error_view(str(e))
        bodies = {"summary": err, "log": None, "vol": None, "fc": None, "econ": None}
        bodies[e.tab if e.tab in bodies else "summary"] = err
        return (None, bodies["summary"], bodies["log"], bodies["vol"], bodies["fc"], bodies["econ"], None, None,
                None, *[no_update] * 5)
    RESULTS.put(token, r)
    split = r.mode == OWN and r.has_prod and r.n_wells > 1
    return (views.strip(r), views.summary(r, dark), views.log_view(r, dark), views.vol_view(r),
            views.fc_view(r, dark), views.econ_view(r, dark), views.deck_view(r, dark),
            views.notes_view(r.notes["prod"]), token,
            show(r.has_prod), show(not r.has_prod), show(not r.has_prod), show(r.has_prod), show(split))


@app.callback(
    Output("mc-body", "children"), Output("mc-table", "data"), Output("mc-sig", "data"),
    Output("summary-unc", "children"),
    Input("result-token", "data"), Input("mc-table", "data"), Input("n-sims", "value"), Input("mc-reset", "n_clicks"),
    Input("dark", "checked"), State("mc-sig", "data"),
)
def uncertainty(token, table, n_sims, _reset, dark, sig):
    r = RESULTS.get(token) if token else None
    if r is None:
        return None, [], None, None
    if not model.can_simulate(r):
        return (dmc.Alert("No pay in the log zone, so there is nothing to simulate.", color="petro", variant="light"),
                [], None, None)
    new_sig = model.mc_signature(r)
    table_out = no_update
    if new_sig != sig or not table or ctx.triggered_id == "mc-reset":
        table = table_out = model.mc_table(r)  # base case changed: start from fresh ranges
    key = (token, json.dumps(table, sort_keys=True), n_sims)
    try:
        mc = SIMS.get(key) or model.monte_carlo(r, table, int(n_sims))
    except model.AppraisalError as e:
        return views.error_view(str(e)), table_out, new_sig, None
    SIMS.put(key, mc)
    return views.mc_view(r, mc, dark), table_out, new_sig, views.uncertainty_summary(r, mc)


@app.callback(
    Output("pdf-dl", "data"), Input("pdf-btn", "n_clicks"),
    State("result-token", "data"), State("mc-table", "data"), State("n-sims", "value"),
    prevent_initial_call=True, running=[(Output("pdf-btn", "loading"), True, False)],
)
def pdf(_, token, table, n_sims):
    r = RESULTS.get(token) if token else None
    if r is None:
        return no_update
    mc = None
    if model.can_simulate(r) and table:
        key = (token, json.dumps(table, sort_keys=True), n_sims)
        mc = SIMS.get(key)
        if mc is None:
            try:
                mc = model.monte_carlo(r, table, int(n_sims))
            except model.AppraisalError:
                mc = None
    name = re.sub(r"[^A-Za-z0-9]+", "_", r.well_name).strip("_") or "well"
    return dcc.send_bytes(bytes(build_pdf(model.report(r, mc))), f"appraisal_{name}.pdf")


# ---------------------------------------------------------------- defaults when the context changes
CURVES = ("gr_col", "rhob_col", "rt_col")


@app.callback(
    *[Output(pid(c), "data") for c in CURVES], *[Output(pid(c), "value") for c in CURVES],
    *[Output(pid(z), prop) for z in ("z_top", "z_base") for prop in ("value", "min", "max")],
    Output(pid("lithology"), "value"), Output(pid("gr_clean"), "value"), Output(pid("gr_shale"), "value"),
    Output(pid("rw"), "value"), Output("log-caption", "children"),
    Input(pid("las_source"), "value"), Input("upload-key", "data"),
    prevent_initial_call=True,
)
def log_changed(source, upload_key):
    try:
        ld = model.log_defaults(source, upload_key)
    except model.AppraisalError as e:
        return (*[no_update] * 16, str(e))
    return (ld["columns"], ld["columns"], ld["columns"], ld["gr"], ld["rhob"], ld["rt"],
            ld["top"], ld["d_min"], ld["d_max"], ld["base"], ld["d_min"], ld["d_max"],
            ld["lithology"], ld["gr_clean"], ld["gr_shale"], ld["rw"], log_caption(source, ld))


@app.callback(Output(pid("rho_matrix"), "value"), Input(pid("lithology"), "value"), prevent_initial_call=True)
def lithology_changed(lithology):
    return MATRIX.get(lithology, 2.65)


@app.callback(
    *[Output(pid(k), "value") for k in well_type_inputs(next(iter(WELL_TYPES)))],
    Output(pid("fvf"), "label"), Output(pid("fvf"), "step"), Output(pid("fvf"), "description"),
    Output(pid("q_limit"), "label"), Output(pid("oil_diff"), "label"), Output(pid("loe_var"), "label"),
    Output(pid("ratio"), "label"), Output(pid("ratio"), "step"), Output("vol-formula", "children"),
    Output("wt-note", "children"), Output(pid("example_lease"), "data"), Output(pid("example_lease"), "value"),
    Output(pid("example_lease"), "label"),
    Input(pid("well_type"), "value"), prevent_initial_call=True,
)
def well_type_changed(well_type):
    wt = WELL_TYPES[well_type]
    product = wt["product"]
    U = UNITS[product]
    liquid = "oil" if product == "oil" else "condensate"
    examples = model.example_wells(product)
    return (*well_type_inputs(well_type).values(),
            U["fvf_label"], U["fvf_step"], U["fvf_help"], f"Forecast cutoff ({U['rate']})",
            f"{liquid.capitalize()} differential to WTI ($/bbl)", f"Variable LOE ($/bbl {liquid})",
            f"{U['other']} ({U['other_unit']})", U["other_step"], U["formula"],
            wt["note"] + " Sets starting assumptions; all are editable.",
            [{"value": v, "label": lbl} for v, lbl in examples], examples[0][0], example_label(product))


@app.callback(
    Output("mode-help", "children"), Output(pid("prod_source"), "value"), Output("api-in", "value"),
    Output("prod-title", "children"), Output(pid("b"), "description"),
    Input(pid("mode"), "value"), State(pid("las_source"), "value"), State("upload-key", "data"),
    prevent_initial_call=True,
)
def mode_changed(mode, source, upload_key):
    try:
        api = model.log_defaults(source, upload_key)["api"]
    except model.AppraisalError:
        api = ""
    # A producing well's own log usually carries its API number: look that up first
    src = BY_API if mode == OWN and model.api_target(api) else EXAMPLE
    title = "Analog well" if mode == ANALOG else "This well's production"
    return MODE_HELP[mode], src, api if mode == OWN else "", title, SHAPE_DESC[mode]


@app.callback(
    Output(pid("b"), "value"), Output(pid("d_eff"), "value"), Output(pid("ratio"), "value"),
    Output(pid("fit_start"), "data"), Output(pid("fit_start"), "value"), Output(pid("share"), "value"),
    Input(pid("well_type"), "value"), Input(pid("mode"), "value"), Input(pid("tc_source"), "value"),
    Input(pid("prod_source"), "value"), Input(pid("example_lease"), "value"), Input("api-query", "data"),
    Input("lease-query", "data"), Input("field-query", "data"),
    prevent_initial_call=True,
)
def shape_changed(well_type, mode, tc_source, prod_source, example_lease, api_query, lease_query, field_query):
    """New analog, type curve or producing well: start from its decline shape."""
    sd = model.shape_defaults(dict(well_type=well_type, mode=mode, tc_source=tc_source, prod_source=prod_source,
                                   example_lease=example_lease, api_query=api_query, lease_query=lease_query,
                                   field_query=field_query))
    dates = sd["fit_dates"]
    return sd["b"], sd["d_eff"], sd["ratio"], date_options(dates), dates[0] if dates else None, sd["n_wells"]


@app.callback(
    Output("upload-wrap", "style"), Output("field-wrap", "style"), Output("field-form-wrap", "style"),
    Output("prod-wrap", "style"), Output("ex-wrap", "style"), Output("api-wrap", "style"),
    Output("lease-wrap", "style"), Output("flat-wrap", "style"), Output("esc-wrap", "style"),
    Output("custom-wrap", "style"),
    Input(pid("las_source"), "value"), Input(pid("mode"), "value"), Input(pid("prod_source"), "value"),
    Input(pid("tc_source"), "value"), Input(pid("deck_kind"), "value"),
)
def visibility(source, mode, prod_source, tc_source, deck_kind):
    prod = mode in (ANALOG, OWN)
    return (show(source == SRC_UPLOAD), show(mode == FIELD), show(tc_source == TC_RRC), show(prod),
            show(prod_source == EXAMPLE), show(prod_source == BY_API), show(prod_source == BY_LEASE),
            show(deck_kind != PRICE_CUSTOM), show(deck_kind == PRICE_ESC), show(deck_kind == PRICE_CUSTOM))


# ---------------------------------------------------------------- lookups (buttons)
@app.callback(
    Output("api-query", "data"), Output("api-msg", "children"),
    Input("api-btn", "n_clicks"), Input("api-in", "n_submit"), State("api-in", "value"),
    prevent_initial_call=True, running=[(Output("api-btn", "loading"), True, False)],
)
def find_api(_, __, text):
    target = model.api_target(text)
    if not target:
        return no_update, "Enter a Texas (42-CCC-WWWWW) or Kansas (15-CCC-WWWWW) API number."
    try:
        model.lookup_by_api(target)
    except ValueError as e:
        return no_update, str(e)
    except Exception as e:  # network trouble, site changes
        agency = "Kansas Geological Survey" if target[0] == "KS" else "Railroad Commission"
        return no_update, f"Couldn't reach the {agency}: {e}"
    return list(target), ""


@app.callback(
    Output("lease-query", "data"), Output("lease-msg", "children"),
    Input("lease-btn", "n_clicks"), Input("lease-in", "n_submit"), State("lease-in", "value"),
    State("district", "value"),
    prevent_initial_call=True, running=[(Output("lease-btn", "loading"), True, False)],
)
def find_lease(_, __, lease_in, district):
    lease_no = (lease_in or "").strip()
    if not lease_no.isdigit():
        return no_update, "The lease number must be digits only."
    try:
        model.lookup_by_lease(lease_no, district)
    except ValueError as e:
        return no_update, str(e)
    except Exception as e:
        return no_update, f"Couldn't reach the Railroad Commission: {e}"
    return [lease_no, district], ""


@app.callback(
    Output("field-query", "data"), Output("field-msg", "children"),
    Input("field-btn", "n_clicks"), State("field-no", "value"), State("field-n", "value"),
    State(pid("well_type"), "value"),
    prevent_initial_call=True, running=[(Output("field-btn", "loading"), True, False)],
)
def find_field(_, field_no, n, well_type):
    field_no = (field_no or "").strip()
    if not field_no.isdigit():
        return no_update, "The field number must be digits only."
    n = int(n or 15)
    kind = "Oil" if WELL_TYPES[well_type]["product"] == "oil" else "Gas"
    try:
        model.field_wells(field_no, kind, n)
    except ValueError as e:
        return no_update, str(e)
    except Exception as e:
        return no_update, f"Couldn't reach the Railroad Commission: {e}"
    return [field_no, n], ""


@app.callback(
    Output("upload-key", "data"), Output("upload-status", "children"),
    Input("las-upload", "contents"), State("las-upload", "filename"), prevent_initial_call=True,
)
def uploaded(contents, filename):
    key = model.save_upload(contents)
    try:
        model.read_las(SRC_UPLOAD, key)
    except model.AppraisalError as e:
        return no_update, str(e)
    return key, f"Loaded {filename}"


@app.callback(Output("deck-table", "data"), Input("deck-add", "n_clicks"), State("deck-table", "data"),
              prevent_initial_call=True)
def add_deck_year(_, rows):
    rows = rows or []
    last = rows[-1] if rows else custom_deck(1)[0]
    return rows + [dict(last, Year=int(last.get("Year") or 0) + 1)]


# ---------------------------------------------------------------- page chrome
@app.callback(Output("provider", "forceColorScheme"), Input("dark", "checked"))
def color_scheme(dark):
    return "dark" if dark else "light"


@app.callback(Output("shell", "navbar"), Input("burger", "opened"))
def mobile_menu(opened):
    return {**NAVBAR, "collapsed": {"mobile": not opened}}


if __name__ == "__main__":
    app.run(debug=False, port=8050)
