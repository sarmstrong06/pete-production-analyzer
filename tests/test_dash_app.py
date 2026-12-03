"""The Dash dashboard's calculations and views, with the bundled example data (no network)."""

import json

import plotly
import pytest

from dashboard import model, views
from dashboard.config import (ANALOG, FIELD, OWN, PRICE_CUSTOM, PRICE_ESC, SRC_SAMPLE, TYPICAL, WELL_TYPES)
from dashboard.defaults import custom_deck, params
from production.report import build_pdf

MODES = (TYPICAL, ANALOG, FIELD, OWN)


def render(component):
    """Serialize like Dash does when it sends a component to the browser."""
    return json.dumps(component, cls=plotly.utils.PlotlyJSONEncoder)


def run(well_type="Horizontal oil (tight)", mode=TYPICAL, **kw):
    p = params(las_source=kw.pop("las_source", SRC_SAMPLE), well_type=well_type, mode=mode, **kw)
    return p, model.appraise(p)


@pytest.mark.parametrize("well_type", WELL_TYPES)
@pytest.mark.parametrize("mode", MODES)
def test_every_mode_renders(well_type, mode):
    _, r = run(well_type, mode)
    assert r.has_prod == (mode == OWN) and r.use_analog == (mode == ANALOG) and r.use_tc == (mode == FIELD)
    mc = model.monte_carlo(r, model.mc_table(r), 500) if model.can_simulate(r) else None
    for dark in (True, False):
        for view in (views.strip(r), views.summary(r, dark), views.log_view(r, dark), views.vol_view(r),
                     views.fc_view(r, dark), views.econ_view(r, dark), views.deck_view(r, dark)):
            render(view)
        if mc:
            render(views.mc_view(r, mc, dark))
            render(views.uncertainty_summary(r, mc))


def test_real_kansas_log_matches_the_readme():
    """Nuss 1 as a prospect: the worked example in the README."""
    r = model.appraise(params())
    assert f"{r.pay['net_pay_ft']:.1f}" == "23.0" and f"{r.pay['avg_phi']:.1%}" == "17.8%"
    assert r.lithology == "Limestone" and r.z_top == 3106
    mc = model.monte_carlo(r, model.mc_table(r), 2000)
    assert [model.volume(mc["eur"][q], "oil") for q in ("P90", "P50", "P10")] == ["90 Mbbl", "131 Mbbl", "181 Mbbl"]
    assert f"{mc['chance']:.0%}" == "86%"


def test_field_type_curve_sets_shape():
    p, r = run(mode=FIELD)
    assert r.tc.n_wells == 8
    assert p["b"] == round(r.tc.fits["P50"].b, 2)


def test_analog_defaults_follow_the_analog():
    oil = model.example_wells("oil")
    b = [params(well_type="Horizontal oil (tight)", mode=ANALOG, example_lease=oil[i][0])["b"] for i in (0, 3)]
    assert b[0] != b[1]


def test_producing_well_fit_starts_at_peak():
    p, r = run(mode=OWN)
    assert r.has_prod and r.hist["date"].iloc[0] == r.lease.loc[r.lease["bopd"].idxmax(), "date"]
    later = model.shape_defaults(p)["fit_dates"][6]
    _, r2 = run(mode=OWN, fit_start=later)
    assert r2.hist["date"].iloc[0].strftime("%Y-%m-%d") == later


def test_gas_units():
    _, r = run("Horizontal gas (shale)", OWN)
    assert model.volume(r.well_eur, "gas").endswith(("Bcf", "MMcf"))
    assert r.be_label.startswith("Breakeven Henry Hub")


@pytest.mark.parametrize("deck", [PRICE_ESC, PRICE_CUSTOM])
def test_price_decks(deck):
    _, flat = run()
    _, r = run(deck_kind=deck, deck=[dict(row, **{"WTI ($/bbl)": 90.0}) for row in custom_deck()])
    assert r.full.npv != flat.full.npv


def test_input_problems_name_their_tab():
    with pytest.raises(model.AppraisalError) as e:
        run(z_top=500.0, z_base=400.0)
    assert e.value.tab == "log"
    with pytest.raises(model.AppraisalError) as e:
        run(deck_kind=PRICE_CUSTOM, deck=[])
    assert e.value.tab == "econ"


def test_edited_ranges_are_checked():
    _, r = run()
    table = model.mc_table(r)
    table[0]["Low"] = table[0]["High"] + 1
    with pytest.raises(model.AppraisalError):
        model.monte_carlo(r, table, 200)


@pytest.mark.parametrize("mode", MODES)
def test_pdf_report(mode):
    _, r = run(mode=mode)
    mc = model.monte_carlo(r, model.mc_table(r), 500)
    pdf = bytes(build_pdf(model.report(r, mc)))
    assert pdf[:5] == b"%PDF-" and len(pdf) > 50_000


@pytest.mark.parametrize("name", ["wti0", "hh0"])
def test_zero_first_year_price_cannot_be_simulated(name):
    """The base case works at $0, but the simulation scales prices by the first year's."""
    _, r = run(**{name: 0})
    with pytest.raises(model.AppraisalError, match="non-zero"):
        model.monte_carlo(r, model.mc_table(r), 200)


def test_page_builds():
    import dash_app
    render(dash_app.app.layout())
