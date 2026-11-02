"""Result views: turn an appraisal result into the cards, charts and tables of each tab."""

import numpy as np
from dash import html
import dash_mantine_components as dmc

from production.decline import eur

from . import figures as figs
from .layout import caption, card, chart, kpi, kpis, notes_view, section_title, table
from .config import MODE_SHORT, PRICE_FLAT
from .model import description, money, volume

CROSS_COLOR = {"pass": "teal", "fail": "red", "review": "yellow", "info": "petro"}


def error_view(message):
    return dmc.Alert(message, title="Can't finish the appraisal", color="red", variant="light")


def fmt_pct(x, digits=1):
    return f"{x:.{digits}%}" if x is not None and not np.isnan(x) else "n/a"


def irr_text(full):
    return f"{full.irr:.0%}" if not np.isnan(full.irr) else "n/a"


def payout_text(full, unit="mo"):
    return f"{full.payout_months:.0f} {unit}" if not np.isnan(full.payout_months) else "never"


def strip(r):
    """Which well, how it's being appraised, at what price."""
    badges = [dmc.Badge(r.well_type, variant="light", size="lg"),
              dmc.Badge(MODE_SHORT[r.mode], variant="outline", size="lg")]
    if r.api:
        badges.append(dmc.Badge(f"API {r.api}", variant="default", size="lg"))
    price = f"{r.U['price']} ${r.main_now:,.2f} ({r.deck_kind.lower()})"
    badges.append(dmc.Badge(price, variant="default", size="lg"))
    return dmc.Paper(dmc.Group([
        html.Div([dmc.Title(r.well_name, order=3), caption(description(r))]),
        dmc.Group(badges, gap="xs"),
    ], justify="space-between", align="center"), p="md", radius="md")


# ---------------------------------------------------------------- summary
def summary(r, dark):
    full, product, U = r.full, r.product, r.U
    good = full.npv > 0
    if r.has_prod:
        headline = "Drilling this well paid off" if good else "Drilling this well did not pay off"
        sub = "Full-cycle, from first production and including capex, at actual then forecast prices."
    else:
        headline = "Worth drilling at this price outlook" if good else "Not worth drilling at this price outlook"
        sub = "The log-based forecast at the price outlook, including capex."
    hero = dmc.Card(dmc.Grid([
        dmc.GridCol(dmc.Stack([
            dmc.Badge("Producing well" if r.has_prod else "Prospect", variant="dot", color="teal" if good else "red"),
            dmc.Title(headline, order=2, lh=1.15),
            caption(sub),
            dmc.Group([dmc.Text(money(full.npv), fz=44, fw=800, c="teal" if good else "red", lh=1,
                                style={"fontVariantNumeric": "tabular-nums"}),
                       dmc.Text(f"NPV @ {r.rate_pct}", c="dimmed", size="sm")], align="baseline", gap="sm"),
        ], gap=8), span={"base": 12, "md": 7}),
        dmc.GridCol(dmc.SimpleGrid([
            mini("IRR", irr_text(full)),
            mini("Payout", payout_text(full, "months")),
            mini(r.be_label, r.be_text),
            mini(f"PDP value @ {r.rate_pct}", money(r.pdp.npv)) if r.has_prod
            else mini("Capex", f"${r.a.capex/1e6:,.1f}M"),
        ], cols=2, spacing="sm"), span={"base": 12, "md": 5}),
    ], align="center"), p="xl", radius="lg", className=f"hero {'hero-good' if good else 'hero-bad'}")

    in_place = volume(r.in_place, product)
    flow = kpis([
        ("1 · Net pay (log)", f"{r.pay['net_pay_ft']:.1f} ft",
         f"φ {fmt_pct(r.pay['avg_phi'])} · Sw {fmt_pct(r.pay['avg_sw'])}" if r.pay["net_pay_ft"] else "No pay in zone"),
        (f"2 · {U['in_place']}", in_place, f"{r.area:g} acres"),
        ("3 · EUR", volume(r.well_eur, product),
         f"{volume(r.cum, product)} produced" if r.has_prod else f"over {len(r.fc) / 12:.0f} years"),
        ("4 · Recovery factor" + ("" if r.has_prod else " (assumed)"),
         fmt_pct(r.rf) if r.has_prod else f"{r.rf_assumed:.0%}",
         "EUR ÷ volume in place" if r.has_prod else "Input on the forecast tab"),
    ])
    kind, text = r.cross
    cross = dmc.Alert(text if r.has_prod else text + " Once the well has its own production, switch to "
                      "'Producing well' mode to test these assumptions.", color=CROSS_COLOR[kind], variant="light",
                      title="Log vs production cross-check" if r.has_prod else "How EUR was set")
    asking = (dmc.Alert(r.verdict_asking[1], color={"success": "teal", "error": "red", "info": "petro"}
                        [r.verdict_asking[0]], variant="light") if r.verdict_asking else None)
    charts = dmc.SimpleGrid([
        card(chart(figs.forecast_chart(r, dark, height=340)) if len(r.fc) or r.has_prod
             else caption("No forecast: the well never produces above the cutoff."), title="Forecast"),
        card(chart(figs.cumulative_cash(r, dark, height=340)),
             caption("Where the curve crosses zero, the well has paid back its capex in today's dollars."),
             title="Cumulative discounted cash flow"),
    ], cols={"base": 1, "lg": 2}, spacing="md")
    return dmc.Stack([hero, section_title("Rock → " + product + " in place → recovery → dollars"), flow, cross,
                      asking, notes_view(r.notes["summary"]), charts], gap="md")


def mini(label, value):
    return dmc.Paper([dmc.Text(label, size="xs", c="dimmed", fw=600),
                      dmc.Text(value, fw=700, fz=20, style={"fontVariantNumeric": "tabular-nums"})],
                     p="sm", radius="md", className="mini")


def uncertainty_summary(r, mc):
    if mc is None:
        return None
    lo, hi = volume(mc["eur"]["P90"], r.product).split(), volume(mc["eur"]["P10"], r.product).split()
    eur_range = f"{lo[0]}–{hi[0]} {hi[1]}" if lo[1] == hi[1] else f"{' '.join(lo)} – {' '.join(hi)}"
    return card(dmc.SimpleGrid([
        kpi("EUR, P90 to P10", eur_range, f"P50 {volume(mc['eur']['P50'], r.product)}", size=20),
        kpi(f"NPV @ {r.rate_pct}, P90 to P10", f"{money(mc['npv']['P90'])} to {money(mc['npv']['P10'])}",
            f"P50 {money(mc['npv']['P50'])}", size=20),
        kpi("Chance NPV > 0", f"{mc['chance']:.0%}", f"{mc['n']:,} simulations",
            color="teal" if mc["chance"] >= 0.5 else "red", size=20),
        kpi("Biggest driver", mc["tornado"]["input"].iloc[0].split(" (")[0], "See the Uncertainty tab", size=20),
    ], cols={"base": 1, "xs": 2, "md": 4}), title="Uncertainty", mt="md")


# ---------------------------------------------------------------- tabs
def log_view(r, dark):
    pay = r.pay
    has = bool(pay["net_pay_ft"])
    return dmc.Stack([
        kpis([("Net pay", f"{pay['net_pay_ft']:.1f} ft", f"of {pay['gross_ft']:.1f} ft gross"),
              ("Net-to-gross", f"{pay['net_to_gross']:.0%}"),
              ("Avg porosity (pay)", fmt_pct(pay["avg_phi"]) if has else "n/a"),
              ("Avg water saturation (pay)", fmt_pct(pay["avg_sw"]) if has else "n/a", "Pore-volume weighted")]),
        notes_view(r.notes["log"]),
        card(chart(figs.log_tracks(r, dark)),
             caption("Shaded: pay, where shale volume, porosity and water saturation all pass the cutoffs "
                     "(dotted lines)."), title=f"Log tracks · {r.z_top:,.0f}–{r.z_base:,.0f} ft"),
        dmc.Accordion(dmc.AccordionItem([
            dmc.AccordionControl("Pay zone table"),
            dmc.AccordionPanel(dmc.ScrollArea(table(
                [[f"{d:,.1f}", f"{v:.3f}", f"{p_:.3f}", f"{s:.3f}"]
                 for d, v, p_, s in r.log.loc[r.log["PAY"], ["DEPT", "VSH", "PHI", "SW"]].itertuples(index=False)],
                ["Depth (ft)", "Shale volume", "Porosity", "Water saturation"]), h=320)),
        ], value="pay"), variant="separated"),
    ], gap="md")


def vol_view(r):
    pay, U = r.pay, r.U
    has = bool(pay["net_pay_ft"])
    return dmc.Stack([
        kpis([(U["abbr"], volume(r.in_place, r.product), U["in_place"]),
              ("Net pay, h", f"{pay['net_pay_ft']:.1f} ft"),
              ("Porosity, φ", fmt_pct(pay["avg_phi"]) if has else "n/a"),
              ("Water saturation, Sw", fmt_pct(pay["avg_sw"]) if has else "n/a")]),
        caption("h, φ and Sw come from the well log tab. Sw is averaged by pore volume."),
    ], gap="sm")


def fc_view(r, dark):
    product, rate_unit = r.product, r.rate_unit
    notes = notes_view(r.notes["fc"])
    if r.has_prod:
        fit = r.fit
        rows = [[m.capitalize(), f"{f.qi:,.0f}", f"{f.di_annual_eff:.0%}", f"{f.b:.2f}", f"{f.rmse_log:.2f}",
                 volume(eur(r.lease, r.forecasts[m], r.P["volume"]), product)] for m, f in r.fits.items()]
        return dmc.Stack([
            dmc.Text([html.B("Decline curve fitted to actual production"), f" · {r.lease_label}"], size="sm"),
            kpis([("EUR", volume(r.well_eur, product)), ("Produced to date", volume(r.cum, product)),
                  ("Remaining (forecast)", volume(r.well_eur - r.cum, product)),
                  ("Initial decline · b", f"{fit.di_annual_eff:.0%}/yr · {fit.b:.2f}")]),
            notes,
            card(chart(figs.decline(r, dark)),
                 caption("Dashed vertical line: last reported month. Solid curve: the selected model."), title="Decline"),
            card(table(rows, ["Model", f"qi ({rate_unit})", "Di (%/yr)", "b", "Fit error (log RMSE)", "EUR"]),
                 caption("The fit uses a robust loss that down-weights months with partial downtime. Zero and "
                         "unreported months are left out.", mt="xs"), title="All three models"),
        ], gap="md")

    intro = ("Your log sets how much (volume in place × recovery factor); "
             + (f"the analog {r.lease_label} sets how fast." if r.use_analog
                else f"the field's P50 type curve ({r.tc_label}) sets how fast." if r.use_tc
                else "a typical decline shape for the well type sets how fast."))
    extra = []
    if r.use_analog:
        extra = kpis([("Analog EUR", volume(eur(r.lease, r.analog_fc, r.P["volume"]), product)),
                      ("Analog peak rate", f"{r.analog_hist['q'].iloc[0]:,.0f} {rate_unit}"),
                      ("Analog b-factor", f"{r.analog_fit.b:.2f}"),
                      ("Analog first-year decline", f"{r.analog_fit.di_annual_eff:.0%}")])
    elif r.use_tc:
        q = r.tc.eurs.quantile([0.1, 0.5, 0.9])
        p50 = r.tc.fits["P50"]
        extra = kpis([("Wells in type curve", f"{r.tc.n_wells}"),
                      ("Field well EUR, P50", volume(q[0.5], product),
                       f"P90–P10 {volume(q[0.1], product)} – {volume(q[0.9], product)}"),
                      ("P50 b-factor", f"{p50.b:.2f}"), ("P50 first-year decline", f"{p50.di_annual_eff:.0%}")])
    fc = r.fc
    body = [dmc.Text(intro, size="sm"), extra or None,
            kpis([("EUR", volume(r.well_eur, product)),
                  ("Initial rate", f"{r.fit.qi:,.0f} {rate_unit}" if len(fc) else "n/a"),
                  ("First-year volume", volume(float(fc["volume"].head(12).sum()), product)),
                  ("Producing life", f"{len(fc) / 12:.1f} years")]),
            notes]
    if len(fc):
        cap = ("Same shape, different size: your forecast follows the analog's decline, scaled to your log's volume."
               if r.use_analog else
               "Gray: each field well, lined up at its peak month. Blue: the P10/P50/P90 rate at each month (P10 = "
               "high case). Your forecast follows the P50 shape, scaled to your log's volume." if r.use_tc else None)
        body.append(card(chart(figs.prospect_forecast(r, dark)), caption(cap) if cap else None, title="Forecast"))
    body.append(dmc.Alert("This forecast is only as good as its assumptions. If the well already produces, switch to "
                          "'Producing well' mode to use its actual decline.", color="petro", variant="light"))
    return dmc.Stack(body, gap="md")


def econ_view(r, dark):
    full = r.full
    blocks = [
        dmc.Title("Full-cycle: was drilling this well worth it?" if r.has_prod
                  else "Drilling decision: is this well worth drilling?", order=4),
        caption("From first production, including capex. Produced months use actual historical prices; forecast "
                "months use the price outlook." if r.has_prod else "The log-based forecast at the price outlook, "
                                                                     "including capex."),
        kpis([(f"NPV @ {r.rate_pct}", money(full.npv), None, "teal" if full.npv > 0 else "red"),
              ("IRR", irr_text(full)), ("Payout", payout_text(full)),
              (r.be_label, r.be_text, None, None, f"Flat {r.U['price']} price over the well's life that gives NPV = 0.")]),
    ]
    if r.has_prod:
        blocks += [
            dmc.Title("Remaining value: what is the producing well worth today?", order=4, mt="sm"),
            caption("Forecast only (proved developed producing, PDP), at the price outlook, no capex."),
            kpis([(f"PDP value @ {r.rate_pct}", money(r.pdp.npv)),
                  (f"Remaining economic {r.product}", volume(r.remaining, r.product))], cols=2),
        ]
        if r.verdict_asking:
            kind, text = r.verdict_asking
            blocks.append(dmc.Alert(text, color={"success": "teal", "error": "red", "info": "petro"}[kind],
                                    variant="light"))
    cf = r.full_cf.assign(date=r.full_cf["date"].dt.strftime("%Y-%m"))
    num_cols = [c for c in cf.columns if c != "date"]
    blocks += [
        dmc.SimpleGrid([card(chart(figs.annual_cash_flow(r, dark))), card(chart(figs.price_sensitivity(r, dark)))],
                       cols={"base": 1, "lg": 2}, spacing="md"),
        dmc.Accordion(dmc.AccordionItem([
            dmc.AccordionControl("Monthly cash flow table (full-cycle)"),
            dmc.AccordionPanel(dmc.ScrollArea(table(
                [[row[0]] + [f"{v:,.2f}" for v in row[1:]] for row in cf[["date"] + num_cols].itertuples(index=False)],
                ["Month"] + num_cols), h=420)),
        ], value="cf"), variant="separated"),
    ]
    return dmc.Stack(blocks, gap="md")


def deck_view(r, dark):
    if r.deck_kind == PRICE_FLAT:
        return None
    return dmc.Stack([chart(figs.price_deck(r, dark)), caption("After the last deck year, prices stay flat.")], gap=0)


def mc_view(r, mc, dark):
    ps = ("P90", "P50", "P10")
    rows = [kpis([(f"EUR, {p}", volume(mc["eur"][p], r.product)) for p in ps] +
                 [("Chance NPV > 0", f"{mc['chance']:.0%}", None, "teal" if mc["chance"] >= 0.5 else "red")]),
            kpis([(f"NPV @ {r.rate_pct}, {p}", money(mc["npv"][p])) for p in ps] +
                 [("Recovery factor, P90–P10", f"{mc['rf']['P90']:.0%} – {mc['rf']['P10']:.0%}",
                   f"P50 {mc['rf']['P50']:.0%}") if r.has_prod
                  else ("Base case NPV", money(mc["base_npv"]), "All inputs at most likely")])]
    if r.has_prod:
        rows.append(kpis([(f"PDP value, {p}", money(mc["pdp"][p])) for p in ps], cols=4))
    return dmc.Stack([
        dmc.Title(f"Results from {mc['n']:,} simulations", order=4),
        *rows,
        dmc.SimpleGrid([card(chart(figs.npv_histogram(r, mc, dark))), card(chart(figs.tornado_chart(mc, dark)))],
                       cols={"base": 1, "lg": 2}, spacing="md"),
        caption("Tornado: each input moved to its low and high value with the others at most likely. The decline "
                "shape is held fixed, and inputs are sampled independently."
                + (" Months already produced keep their actual volumes and prices." if r.has_prod else "")),
    ], gap="md")
