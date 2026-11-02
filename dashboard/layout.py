"""Page layout for the Dash dashboard (Dash Mantine Components).

Every input that feeds the appraisal has the id {"type": "p", "name": <input name>},
so one callback can collect them all. Results go into the *-body containers.
"""

import pandas as pd
from dash import dash_table, dcc, html
import dash_mantine_components as dmc

from production.decline import MODELS
from production.rrc import DISTRICT_CODES

from . import model
from .config import (ANALOG, BY_API, BY_LEASE, EXAMPLE, FIELD, LOG_PRESETS, MATRIX, MODE_HELP, OWN,
                     PRICE_CUSTOM, PRICE_ESC, PRICE_FLAT, SRC_REAL, SRC_SAMPLE, SRC_UPLOAD, TC_EXAMPLE, TC_RRC,
                     TYPICAL, UNITS, WELL_TYPES)
from .defaults import custom_deck, params

FONT = "Inter, system-ui, -apple-system, Segoe UI, sans-serif"
THEME = {
    "primaryColor": "petro",
    "primaryShade": {"light": 6, "dark": 5},
    "colors": {"petro": ["#e8f1fb", "#d0e2f6", "#a3c5ee", "#73a6e6", "#4b8cdf", "#337ddb", "#2a78d6",
                         "#1f64b8", "#1a57a3", "#0f4a8f"]},
    "fontFamily": FONT,
    "headings": {"fontFamily": FONT, "fontWeight": "650"},
    "defaultRadius": "md",
    "components": {"Card": {"defaultProps": {"withBorder": True, "shadow": "xs"}},
                   "Paper": {"defaultProps": {"withBorder": True}}},
}
HIDE, SHOW = {"display": "none"}, {}


def pid(name):
    return {"type": "p", "name": name}


def num(name, label, value, step=1.0, desc=None, decimals=None, **kw):
    return dmc.NumberInput(id=pid(name), label=label, value=value, step=step, description=desc, debounce=500,
                           decimalScale=decimals, size="sm", **kw)


def radios(name, options, value, **kw):
    return dmc.RadioGroup(dmc.Stack([dmc.Radio(label=o, value=o) for o in options], gap=6), id=pid(name),
                          value=value, size="sm", **kw)


def step(n, title, *children, title_id=None, **kw):
    """A numbered section of the sidebar."""
    return html.Div([
        dmc.Group([dmc.ThemeIcon(str(n), radius="xl", size=22, variant="light"),
                   dmc.Text(title, fw=650, size="sm", **({"id": title_id} if title_id else {}))], gap=8, mb=8),
        dmc.Stack(list(children), gap=8, pl=30),
    ], **kw)


def caption(text, **kw):
    return dmc.Text(text, size="xs", c="dimmed", **kw)


def section_title(text):
    return dmc.Text(text, size="xs", fw=700, tt="uppercase", c="dimmed", mb=4, style={"letterSpacing": "0.04em"})


# ---------------------------------------------------------------- reusable result pieces
def kpi(label, value, sub=None, color=None, tip=None, size=24):
    """A metric card: small label, big value, optional note below."""
    label_el = dmc.Text(label, size="xs", c="dimmed", fw=600, tt="uppercase", style={"letterSpacing": "0.03em"})
    if tip:
        label_el = dmc.Tooltip(label_el, label=tip, multiline=True, w=280, withArrow=True)
    return dmc.Paper([
        label_el,
        dmc.Text(value, fz=size, fw=700, mt=2, style={"fontVariantNumeric": "tabular-nums"},
                 **({"c": color} if color else {})),  # Mantine can't parse a null color
        caption(sub) if sub else None,
    ], p="md", radius="md", className="kpi")


def kpis(items, cols=4):
    return dmc.SimpleGrid([kpi(*i) if isinstance(i, tuple) else i for i in items],
                          cols={"base": 1, "xs": 2, "md": cols}, spacing="md")


ALERT_COLOR = {"info": "petro", "warning": "yellow", "error": "red", "success": "teal"}


def notes_view(notes):
    out = []
    for kind, text in notes:
        if kind == "caption":
            out.append(caption(text))
        else:
            out.append(dmc.Alert(text, color=ALERT_COLOR[kind], variant="light", p="sm"))
    return dmc.Stack(out, gap=6) if out else None


def table(rows, header):
    return dmc.Table(data={"head": header, "body": rows}, striped=True, highlightOnHover=True,
                     withTableBorder=True, tabularNums=True, fz="sm")


def chart(fig, **kw):
    return dcc.Graph(figure=fig, config={"displaylogo": False, "responsive": True}, **kw)


def card(*children, title=None, **kw):
    return dmc.Card([section_title(title) if title else None, *children], p="lg", radius="md", **kw)


# ---------------------------------------------------------------- sidebar
def sidebar(p, ld):
    product = WELL_TYPES[p["well_type"]]["product"]
    examples = model.example_wells(product)
    return dmc.ScrollArea(dmc.Stack([
        step(1, "Well log",
             radios("las_source", [SRC_SAMPLE, SRC_REAL, SRC_UPLOAD], p["las_source"]),
             html.Div([
                 dcc.Upload(id="las-upload", accept=".las,.LAS", children=dmc.Paper(
                     dmc.Stack([dmc.Text("Drop a LAS file here", size="sm", fw=600), caption("or click to choose one")],
                               gap=2, align="center"), p="md", className="dropzone")),
                 dmc.Text(id="upload-status", size="xs", mt=4),
             ], id="upload-wrap", style=HIDE),
             caption(log_caption(p["las_source"], ld), id="log-caption")),
        step(2, "Well type",
             radios("well_type", list(WELL_TYPES), p["well_type"]),
             caption(WELL_TYPES[p["well_type"]]["note"] + " Sets starting assumptions; all are editable.", id="wt-note")),
        step(3, "Appraisal mode",
             radios("mode", [TYPICAL, ANALOG, FIELD, OWN], p["mode"]),
             caption(MODE_HELP[p["mode"]], id="mode-help")),
        step(4, "Field wells",
             radios("tc_source", [TC_EXAMPLE, TC_RRC], p["tc_source"]),
             html.Div(dmc.Stack([
                 dmc.Group([dmc.TextInput(id="field-no", label="RRC field number", placeholder="e.g. 85280300",
                                          style={"flex": 1}),
                            dmc.NumberInput(id="field-n", label="Wells", value=15, min=5, max=40, step=5, w=90)],
                           align="flex-end", gap="xs"),
                 dmc.Button("Build type curve", id="field-btn", fullWidth=True, variant="light"),
                 dmc.Text(id="field-msg", size="xs", c="red"),
                 caption("85280300 is Spraberry (Trend Area); 65280200 is Newark, East (Barnett Shale). Samples recent "
                         "producing wells, skipping disposal and brine wells. About a second per well."),
             ], gap=6), id="field-form-wrap", style=HIDE),
             id="field-wrap", style=HIDE),
        step(
            4, "Production",
            radios("prod_source", [EXAMPLE, BY_API, BY_LEASE], p["prod_source"]),
            html.Div(dmc.Select(id=pid("example_lease"), label=example_label(product),
                                data=[{"value": v, "label": lbl} for v, lbl in examples], value=p["example_lease"],
                                searchable=True, size="sm"), id="ex-wrap"),
            html.Div(dmc.Stack([
                dmc.TextInput(id="api-in", label="API number", placeholder="e.g. 42-227-40326",
                              description="Texas (42-…) or Kansas (15-…). Filled from the log header in "
                                          "producing-well mode."),
                dmc.Button("Look up production", id="api-btn", fullWidth=True, variant="light"),
                dmc.Text(id="api-msg", size="xs", c="red"),
            ], gap=6), id="api-wrap", style=HIDE),
            html.Div(dmc.Stack([
                dmc.Group([dmc.TextInput(id="lease-in", label="Lease no. or gas well ID", placeholder="e.g. 50678",
                                         style={"flex": 1}),
                           dmc.Select(id="district", label="District", data=list(DISTRICT_CODES), value="08", w=90)],
                          align="flex-end", gap="xs"),
                dmc.Button("Fetch from RRC", id="lease-btn", fullWidth=True, variant="light"),
                dmc.Text(id="lease-msg", size="xs", c="red"),
                caption("Oil leases have 5-digit numbers; gas wells have 6-digit IDs. The number is on the lease "
                        "sign and drilling permits."),
            ], gap=6), id="lease-wrap", style=HIDE),
            html.Div(num("share", "Wells sharing the lease production", p["share"], step=1, min=1,
                         desc="Lease volumes are divided equally. Set to 1 if the other wellbores never produced."),
                     id="share-wrap", style=HIDE),
            title_id="prod-title", id="prod-wrap", style=HIDE),
        html.Div(id="prod-notes"),
    ], gap="lg", p="md"), type="auto", h="100%")


def example_label(product):
    return "Spraberry oil lease" if product == "oil" else "Barnett Shale gas well"


def log_caption(source, ld):
    preset = LOG_PRESETS.get(source, {})
    line = f"Log: {ld['well']}" + (f" · API {ld['api']}" if ld["api"] else "")
    return (preset["note"] + " " if preset else "") + line


# ---------------------------------------------------------------- tabs
def log_panel(p, ld):
    curve = lambda name, label, value: dmc.Select(id=pid(name), label=label, value=value, data=ld["columns"],
                                                  searchable=True, size="sm")
    return dmc.Stack([
        dmc.Accordion(dmc.AccordionItem([
            dmc.AccordionControl("Interpretation parameters"),
            dmc.AccordionPanel(dmc.SimpleGrid([
                dmc.Stack([section_title("Zone to evaluate"),
                           num("z_top", "Top (ft)", p["z_top"], 10, min=ld["d_min"], max=ld["d_max"],
                               desc="Limit the evaluation to the producing formation."),
                           num("z_base", "Base (ft)", p["z_base"], 10, min=ld["d_min"], max=ld["d_max"])], gap="xs"),
                dmc.Stack([section_title("Curves"), curve("gr_col", "Gamma ray", p["gr_col"]),
                           curve("rhob_col", "Bulk density", p["rhob_col"]),
                           curve("rt_col", "Deep resistivity", p["rt_col"])], gap="xs"),
                dmc.Stack([section_title("Rock and fluid"),
                           dmc.Select(id=pid("lithology"), label="Lithology", data=list(MATRIX), value=p["lithology"],
                                      size="sm"),
                           num("rho_matrix", "Matrix density (g/cc)", p["rho_matrix"], 0.01, decimals=3),
                           dmc.Group([num("gr_clean", "GR clean", p["gr_clean"], 5, w="47%"),
                                      num("gr_shale", "GR shale", p["gr_shale"], 5, w="47%")], grow=True, gap="xs"),
                           dmc.Group([num("rho_fluid", "Fluid (g/cc)", p["rho_fluid"], 0.05, w="47%"),
                                      num("rw", "Rw (ohm-m)", p["rw"], 0.005, decimals=3, w="47%")], grow=True,
                                     gap="xs")], gap="xs"),
                dmc.Stack([section_title("Pay cutoffs"), num("vsh_max", "Shale volume ≤", p["vsh_max"], 0.05),
                           num("phi_min", "Porosity ≥", p["phi_min"], 0.01),
                           num("sw_max", "Water saturation ≤", p["sw_max"], 0.05)], gap="xs"),
            ], cols={"base": 1, "sm": 2, "lg": 4}, spacing="lg")),
        ], value="params"), variant="separated", value=None, id="log-acc"),
        html.Div(id="log-body"),
    ], gap="md")


def vol_panel(p):
    U = UNITS[WELL_TYPES[p["well_type"]]["product"]]
    return dmc.Stack([
        card(dmc.Text(U["formula"], id="vol-formula", fw=600, ff="monospace", size="sm"),
             dmc.SimpleGrid([
                 num("area", "Drainage area, A (acres)", p["area"], 10,
                     desc="The area one well drains. Not in the log; set by well type and spacing."),
                 num("fvf", U["fvf_label"], p["fvf"], U["fvf_step"], desc=U["fvf_help"], decimals=4),
             ], cols={"base": 1, "sm": 2}, mt="sm"), title="Inputs"),
        html.Div(id="vol-body"),
    ], gap="md")


def fc_panel(p, sd):
    U = UNITS[WELL_TYPES[p["well_type"]]["product"]]
    return dmc.Stack([
        card(
            html.Div(dmc.SimpleGrid([
                dmc.Select(id=pid("fit_start"), label="Fit from", data=date_options(sd["fit_dates"]),
                           value=p["fit_start"], size="sm", searchable=True,
                           description="Defaults to the peak month. Move it later to fit only the decline after a "
                                       "workover or refrac."),
                dmc.Stack([dmc.Text("Forecast model", size="sm", fw=500),
                           dmc.SegmentedControl(id=pid("model"), data=[{"value": m, "label": m.capitalize()}
                                                                        for m in MODELS],
                                                value=p["model"], fullWidth=True)], gap=4),
            ], cols={"base": 1, "sm": 2}), id="fc-own-wrap", style=HIDE),
            html.Div(dmc.SimpleGrid([
                num("rf", "Recovery factor (%)", p["rf"], 1,
                    desc="Share of the volume in place the well will recover: the biggest unknown in a log-only "
                         "appraisal."),
                dmc.DateInput(id=pid("first_prod"), label="First production", value=p["first_prod"],
                              valueFormat="MMM YYYY", size="sm", description="Month the well starts producing."),
                num("b", "b-factor", p["b"], 0.1, decimals=2, min=0, max=2, desc=SHAPE_DESC[p["mode"]]),
                num("d_eff", "First-year decline (%)", p["d_eff"], 5, min=1, max=99,
                    desc="How much the rate drops in year one."),
            ], cols={"base": 1, "sm": 2, "lg": 4}), id="fc-pros-wrap"),
            dmc.SimpleGrid([
                num("d_term", "Terminal decline (%/yr)", p["d_term"], 1,
                    desc="Hyperbolic decline switches to exponential at this rate, so b > 1 can't forecast infinite "
                         "reserves."),
                num("q_limit", f"Forecast cutoff ({U['rate']})", p["q_limit"], 1,
                    desc="The forecast stops below this rate. Economics apply their own limit on top."),
            ], cols={"base": 1, "sm": 2}, mt="md"),
            title="Forecast inputs"),
        html.Div(id="fc-body"),
    ], gap="md")


SHAPE_DESC = {TYPICAL: "Decline shape, typical for the well type.", OWN: "Decline shape, typical for the well type.",
              ANALOG: "Decline shape, from the analog's fit.", FIELD: "Decline shape, from the field's P50 type curve."}


def date_options(dates):
    return [{"value": d, "label": pd.Timestamp(d).strftime("%b %Y")} for d in dates]


def econ_panel(p):
    U = UNITS[WELL_TYPES[p["well_type"]]["product"]]
    liquid = "oil" if U is UNITS["oil"] else "condensate"
    deck_table = dash_table.DataTable(
        id="deck-table", data=custom_deck(), editable=True, row_deletable=True,
        columns=[{"name": c, "id": c, "type": "numeric"} for c in ("Year", "WTI ($/bbl)", "Henry Hub ($/MCF)")],
        style_as_list_view=True, css=[{"selector": ".dash-spreadsheet", "rule": "font-family: inherit"}])
    return dmc.Stack([
        dmc.Accordion([
            dmc.AccordionItem([
                dmc.AccordionControl("Price outlook"),
                dmc.AccordionPanel(dmc.Stack([
                    dmc.SegmentedControl(id=pid("deck_kind"), data=[PRICE_FLAT, PRICE_ESC, PRICE_CUSTOM],
                                         value=p["deck_kind"], w=360),
                    caption("Months already produced always use actual historical prices (FRED)."),
                    html.Div(dmc.SimpleGrid([
                        num("wti0", "WTI ($/bbl)", p["wti0"], 1, decimals=2,
                            desc="Defaults to the last 12 months' average (FRED)."),
                        num("hh0", "Henry Hub ($/MCF)", p["hh0"], 0.25, decimals=2,
                            desc="Defaults to the last 12 months' average (FRED)."),
                        html.Div(num("esc", "Escalation (%/yr)", p["esc"], 0.5,
                                     desc="Prices grow this much a year for 10 years, then stay flat."),
                                 id="esc-wrap", style=HIDE),
                    ], cols={"base": 1, "sm": 3}), id="flat-wrap"),
                    html.Div([deck_table, dmc.Button("Add a year", id="deck-add", variant="subtle", size="xs", mt=6)],
                             id="custom-wrap", style=HIDE, className="table-wrap"),
                    html.Div(id="deck-chart"),
                ], gap="sm")),
            ], value="prices"),
            dmc.AccordionItem([
                dmc.AccordionControl("Cost and fiscal assumptions"),
                dmc.AccordionPanel(dmc.SimpleGrid([
                    dmc.Stack([section_title("Pricing"),
                               num("oil_diff", f"{liquid.capitalize()} differential to WTI ($/bbl)", p["oil_diff"],
                                   0.25, decimals=2),
                               num("gas_realized", "Gas realized (% of Henry Hub)", p["gas_realized"], 5,
                                   desc="Casinghead gas sells at a bigger discount than gas-well gas.")], gap="xs"),
                    dmc.Stack([section_title("Interest and taxes"),
                               num("wi", "Working interest (%)", p["wi"], 5), num("royalty", "Royalty (%)", p["royalty"], 1),
                               num("sev_oil", "Oil severance tax (%)", p["sev_oil"], 0.1, decimals=2),
                               num("sev_gas", "Gas severance tax (%)", p["sev_gas"], 0.1, decimals=2),
                               num("ad_valorem", "Ad valorem tax (%)", p["ad_valorem"], 0.5)], gap="xs"),
                    dmc.Stack([section_title("Operating costs"),
                               num("loe_fixed", "Fixed LOE ($/month)", p["loe_fixed"], 500, thousandSeparator=","),
                               num("loe_var", f"Variable LOE ($/bbl {liquid})", p["loe_var"], 0.5, decimals=2),
                               num("loe_var_gas", "Variable LOE ($/Mcf gas)", p["loe_var_gas"], 0.05, decimals=2,
                                   desc="Compression, gathering, treating.")], gap="xs"),
                    dmc.Stack([section_title("Capital"),
                               num("capex", "Drill & complete capex ($)", p["capex"], 250_000, thousandSeparator=","),
                               num("discount", "Discount rate (%/yr)", p["discount"], 1),
                               html.Div(num("ratio", f"{U['other']} ({U['other_unit']})", p["ratio"], U["other_step"],
                                            decimals=1), id="ratio-wrap")], gap="xs"),
                ], cols={"base": 1, "sm": 2, "lg": 4}, spacing="lg")),
            ], value="costs"),
        ], multiple=True, variant="separated", value=[]),
        html.Div(num("asking", "Asking price for this well ($)", p["asking"], 100_000, thousandSeparator=",",
                     desc="Compare against the remaining (PDP) value.", w=320), id="asking-wrap", style=HIDE),
        html.Div(id="econ-body"),
    ], gap="md")


def mc_panel():
    return dmc.Stack([
        dmc.Text(["Each uncertain input gets a range: ", html.B("low, most likely, high"),
                  " (a triangular distribution). The appraisal runs thousands of times with random values from "
                  "those ranges. ", html.B("P90"), " is the low case (90% chance of doing at least this well), ",
                  html.B("P50"), " the median, ", html.B("P10"), " the high case."], size="sm"),
        card(dmc.Grid([
            dmc.GridCol(html.Div(dash_table.DataTable(
                id="mc-table", editable=True,
                columns=[{"name": "Input", "id": "Input", "editable": False}] +
                        [{"name": c, "id": c, "type": "numeric", "format": {"specifier": ",.4~r"}}
                         for c in ("Low", "Most likely", "High")],
                style_cell_conditional=[{"if": {"column_id": "Input"}, "textAlign": "left"}],
                style_as_list_view=True), className="table-wrap"), span={"base": 12, "md": 9}),
            dmc.GridCol(dmc.Stack([
                dmc.Text("Simulations", size="sm", fw=500),
                dmc.SegmentedControl(id="n-sims", data=["1000", "2000", "5000"], value="2000", fullWidth=True),
                caption("Defaults are built around the base case on the other tabs; click a cell to edit it."),
                dmc.Button("Reset ranges", id="mc-reset", variant="subtle", size="xs"),
            ], gap="xs"), span={"base": 12, "md": 3}),
        ]), title="Input ranges"),
        html.Div(id="mc-body"),
    ], gap="md")


TABS = [("summary", "Summary"), ("log", "Well log"), ("vol", "Volumetrics"), ("fc", "Production forecast"),
        ("econ", "Economics"), ("mc", "Uncertainty")]


def build():
    p = params()
    ld = model.log_defaults(p["las_source"])
    sd = model.shape_defaults(p)
    panels = {"summary": html.Div([html.Div(id="summary-body"), html.Div(id="summary-unc")]),
              "log": log_panel(p, ld), "vol": vol_panel(p), "fc": fc_panel(p, sd), "econ": econ_panel(p),
              "mc": mc_panel()}
    header = dmc.Group([
        dmc.Group([
            dmc.Burger(id="burger", size="sm", hiddenFrom="sm", opened=False),
            dmc.ThemeIcon("⛽", size=36, radius="md", variant="light", visibleFrom="xs"),
            html.Div([dmc.Title("Upstream Appraisal", order=4, lh=1.1),
                      caption("Well log → volume in place → forecast → value", visibleFrom="sm")]),
        ], gap="sm", wrap="nowrap"),
        dmc.Group([
            dmc.Button("PDF report", id="pdf-btn", variant="filled", size="sm"),
            dcc.Download(id="pdf-dl"),
            dmc.Tooltip(dmc.Switch(id="dark", checked=True, persistence=True, size="sm"), label="Dark mode"),
            dmc.Text("Dark", size="sm", visibleFrom="sm", ml=-8),
        ], gap="md", wrap="nowrap"),
    ], justify="space-between", h="100%", px={"base": "sm", "sm": "lg"}, wrap="nowrap")
    main = dmc.Container([
        html.Div(id="well-strip"),
        dmc.Tabs([
            dmc.TabsList([dmc.TabsTab(label, value=v) for v, label in TABS], mb="md"),
            *[dmc.TabsPanel(panels[v], value=v) for v, _ in TABS],
        # display-none, not the default React "Activity": that holds back updates to hidden panels,
        # so a tab could show results from before the last change
        ], value="summary", id="tabs", variant="outline", keepMounted=True, keepMountedMode="display-none", mt="md"),
    ], fluid=True, px="lg", py="md")
    stores = [dcc.Store(id=i) for i in ("upload-key", "api-query", "lease-query", "field-query", "result-token",
                                        "mc-sig")]
    return dmc.MantineProvider(dmc.AppShell([
        dmc.AppShellHeader(header),
        dmc.AppShellNavbar(sidebar(p, ld)),
        dmc.AppShellMain([main, *stores]),
    ], header={"height": 64}, navbar=NAVBAR, padding=0, id="shell"),
        id="provider", theme=THEME, forceColorScheme="dark")


NAVBAR = {"width": 340, "breakpoint": "sm", "collapsed": {"mobile": True}}
