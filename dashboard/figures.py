"""Plotly charts for the Dash dashboard. Each takes the appraisal result and whether
the page is in dark mode, so axis text and gridlines suit the background."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from production.decline import MODELS, nominal_from_effective_annual

from .config import AQUA, BLUE, MODEL_COLOR, MUTED, ORANGE, YELLOW

FONT = "Inter, system-ui, -apple-system, Segoe UI, sans-serif"


def style(fig, dark, height=420, legend=True):
    """Shared look: transparent background, quiet grid, legend under the plot."""
    ink = "#c9cdd4" if dark else "#3d4148"
    grid = "rgba(255,255,255,0.08)" if dark else "rgba(20,30,50,0.08)"
    x_titled = any(ax.title.text for ax in fig.select_xaxes())
    fig.update_layout(
        template="plotly_dark" if dark else "plotly_white", height=height,
        margin=dict(l=10, r=10, t=40, b=10), font=dict(family=FONT, size=13, color=ink),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", showlegend=legend,
        legend=dict(orientation="h", y=-0.24 if x_titled else -0.12, yanchor="top", x=0),
        hovermode="x unified", hoverlabel=dict(font_family=FONT),
        title=dict(font=dict(size=15, color=ink), x=0, xanchor="left"))
    fig.update_xaxes(gridcolor=grid, zeroline=False, linecolor=grid)
    fig.update_yaxes(gridcolor=grid, zeroline=False, linecolor=grid)
    # Log axes: one gridline and label per decade, not the default minor clutter
    fig.for_each_xaxis(lambda ax: ax.update(dtick=1) if ax.type == "log" else None)
    fig.for_each_yaxis(lambda ax: ax.update(dtick=1) if ax.type == "log" else None)
    return fig


def log_tracks(r, dark):
    """Classic log layout: GR, deep resistivity, porosity and water saturation side by side,
    pay intervals shaded across every track."""
    log = r.log
    tracks = [(r.gr_col, "Gamma ray (API)", AQUA, False), (r.rt_col, "Resistivity (ohm-m)", ORANGE, True),
              ("PHI", "Porosity (v/v)", BLUE, False), ("SW", "Water saturation", BLUE, False)]
    fig = make_subplots(rows=1, cols=4, shared_yaxes=True, horizontal_spacing=0.025,
                        subplot_titles=[t[1] for t in tracks])
    big = len(log) >= 2000
    for i, (col, name, color, logx) in enumerate(tracks, start=1):
        fig.add_trace(go.Scatter(x=log[col], y=log["DEPT"], mode="lines", name=name, showlegend=False,
                                 line=dict(color=color, width=1 if big else 1.8),
                                 hovertemplate="%{x:.3g} at %{y:,.0f} ft<extra></extra>"), row=1, col=i)
        if logx:
            fig.update_xaxes(type="log", row=1, col=i)
    # Cutoff lines on the computed tracks
    fig.add_vline(x=r.phi_min, line=dict(color=MUTED, width=1, dash="dot"), row=1, col=3)
    fig.add_vline(x=r.sw_max, line=dict(color=MUTED, width=1, dash="dot"), row=1, col=4)
    step = float(np.median(np.diff(log["DEPT"])))
    runs = (log["PAY"] != log["PAY"].shift()).cumsum()
    for _, run in log[log["PAY"]].groupby(runs[log["PAY"]]):
        for i in range(1, 5):
            fig.add_hrect(y0=run["DEPT"].min() - step / 2, y1=run["DEPT"].max() + step / 2,
                          fillcolor=YELLOW, opacity=0.28, line_width=0, layer="below", row=1, col=i)
    fig.update_yaxes(autorange="reversed", title_text="Depth (ft)", row=1, col=1)
    style(fig, dark, height=800 if big else 620, legend=False).update_layout(hovermode="closest")
    fig.update_annotations(font_size=13)
    return fig


def decline(r, dark):
    """Producing well: actual rates, the three Arps fits and the forecast."""
    P, rate_unit, lease, hist = r.P, r.rate_unit, r.lease, r.hist
    fig = go.Figure()
    excluded = lease[(lease["date"] < hist["date"].iloc[0]) | ~(lease[P["rate"]] > 0)]
    fig.add_trace(go.Scatter(x=excluded["date"], y=excluded[P["rate"]].clip(lower=0.5), mode="markers",
                             name="Not fitted", marker=dict(color=MUTED, size=7, symbol="circle-open")))
    fig.add_trace(go.Scatter(x=hist["date"], y=hist["q"], mode="markers", name="Actual (fitted)",
                             marker=dict(color=BLUE, size=8 if len(hist) < 150 else 5,
                                         line=dict(color="rgba(255,255,255,0.8)", width=1))))
    for mdl in MODELS:
        f, fc = r.fits[mdl], r.forecasts[mdl]
        t_all = np.arange(0, int(fc["t"].max() if len(fc) else hist["t"].max()) + 1)
        fig.add_trace(go.Scatter(x=[f.t0 + pd.DateOffset(months=int(t)) for t in t_all],
                                 y=f.rate(t_all, nominal_from_effective_annual(r.d_term)), mode="lines",
                                 name=mdl.capitalize(),
                                 line=dict(color=MODEL_COLOR[mdl], width=3 if mdl == r.model else 1.6,
                                           dash=None if mdl == r.model else "dot")))
    fig.add_vline(x=lease["date"].max(), line=dict(color=MUTED, width=1, dash="dash"))
    fig.update_yaxes(type="log", title_text=f"{r.product.capitalize()} rate ({rate_unit}, log scale)")
    return style(fig, dark, height=480)


def prospect_forecast(r, dark, height=440):
    """Prospect: the log-sized forecast, with the analog or field wells it borrows its shape from."""
    fc, rate_unit = r.fc, r.rate_unit
    fig = go.Figure()
    hover = f"Month %{{x}}: %{{y:,.0f}} {rate_unit}<extra></extra>"
    if r.use_analog:
        ah = r.analog_hist
        fig.add_trace(go.Scatter(x=ah["t"], y=ah["q"], mode="markers", name=f"Analog actual ({r.lease_label})",
                                 marker=dict(color=BLUE, size=8 if len(ah) < 150 else 5,
                                             line=dict(color="rgba(255,255,255,0.8)", width=1)),
                                 hovertemplate=hover))
        t_a = np.arange(0, int(max(r.analog_fc["t"].max() if len(r.analog_fc) else 0, ah["t"].max())) + 1)
        fig.add_trace(go.Scatter(x=t_a, y=r.analog_fit.rate(t_a, nominal_from_effective_annual(r.d_term)),
                                 mode="lines", name="Analog fit", line=dict(color=BLUE, width=2, dash="dot"),
                                 hovertemplate=hover))
    if r.use_tc:
        for i, (well_id, s) in enumerate(r.tc.curves.items()):
            s = s.dropna()
            fig.add_trace(go.Scatter(x=s.index, y=s.values, mode="lines", line=dict(color=MUTED, width=1),
                                     opacity=0.35, name="Field wells", legendgroup="wells", showlegend=i == 0,
                                     hovertemplate=f"{r.tc.names.get(well_id, well_id)}<br>{hover}"))
        prof = r.tc.profile
        for col, name, dash, width in [("p10", "P10 (high)", "dash", 2), ("p50", "P50 type curve", None, 3),
                                       ("p90", "P90 (low)", "dash", 2)]:
            fig.add_trace(go.Scatter(x=prof["t"], y=prof[col], mode="lines", name=name,
                                     line=dict(color=BLUE, width=width, dash=dash), hovertemplate=hover))
    fig.add_trace(go.Scatter(x=fc["t"], y=fc["q"], mode="lines", name="Your well (forecast)",
                             line=dict(color=ORANGE, width=3), hovertemplate=hover))
    fig.update_xaxes(title_text="Months since peak" if r.use_tc else "Months on production")
    fig.update_yaxes(type="log", title_text=f"{r.product.capitalize()} rate ({rate_unit}, log scale)")
    return style(fig, dark, height=height, legend=r.use_analog or r.use_tc).update_layout(hovermode="closest")


def forecast_chart(r, dark, height=440):
    return decline(r, dark) if r.has_prod else prospect_forecast(r, dark, height)


def price_deck(r, dark):
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12, subplot_titles=["WTI ($/bbl)", "Henry Hub ($/MCF)"])
    for i, (vals, fmt) in enumerate([(r.oil_deck, "$.0f"), (r.gas_deck, "$.2f")], start=1):
        fig.add_trace(go.Scatter(x=r.years, y=vals, mode="lines+markers", showlegend=False,
                                 line=dict(color=BLUE, width=2), marker=dict(size=7),
                                 hovertemplate=f"%{{x}}: %{{y:{fmt}}}<extra></extra>"), row=1, col=i)
        fig.update_yaxes(tickformat=fmt, rangemode="tozero", row=1, col=i)
        fig.update_xaxes(dtick=2, row=1, col=i)
    return style(fig, dark, height=260, legend=False).update_layout(hovermode="closest")


def annual_cash_flow(r, dark):
    y = r.annual["net_cf"] / 1e6
    fig = go.Figure(go.Bar(x=r.annual["year"], y=y, marker_color=[BLUE if v >= 0 else ORANGE for v in y],
                           name="Net cash flow", hovertemplate="%{x}: $%{y:.2f}M<extra></extra>"))
    fig.update_yaxes(title_text="Net cash flow ($M)")
    return style(fig, dark, height=380, legend=False).update_layout(title="Annual net cash flow (full-cycle)",
                                                                    hovermode="closest")


def cumulative_cash(r, dark, height=320):
    """Cumulative discounted cash flow: where it crosses zero is the discounted payout."""
    cf = r.full_cf
    cum = cf["pv"].cumsum() / 1e6
    fig = go.Figure(go.Scatter(x=cf["date"], y=cum, mode="lines", line=dict(color=BLUE, width=2.5),
                               fill="tozeroy", fillcolor="rgba(42,120,214,0.15)", name="Cumulative PV",
                               hovertemplate="%{x|%b %Y}: $%{y:.2f}M<extra></extra>"))
    fig.add_hline(y=0, line=dict(color=MUTED, width=1))
    fig.update_yaxes(title_text=f"Cumulative PV @ {r.rate_pct} ($M)")
    return style(fig, dark, height=height, legend=False).update_layout(hovermode="closest")


def price_sensitivity(r, dark):
    U = r.U
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=U["sens"], y=r.sens_full / 1e6, mode="lines+markers", name="Full-cycle NPV",
                             line=dict(color=BLUE, width=2), marker=dict(size=7)))
    if r.has_prod:
        fig.add_trace(go.Scatter(x=U["sens"], y=r.sens_pdp / 1e6, mode="lines+markers", name="PDP value",
                                 line=dict(color=ORANGE, width=2), marker=dict(size=7)))
    fig.add_hline(y=0, line=dict(color=MUTED, width=1))
    fig.update_xaxes(title_text=f"Forecast {U['price']} ({U['price_unit']}, flat)")
    fig.update_yaxes(title_text=f"Value @ {r.rate_pct} ($M)")
    return style(fig, dark, height=380, legend=r.has_prod).update_layout(title=f"{U['price']} price sensitivity")


def npv_histogram(r, mc, dark):
    samples = mc["npv_samples"] / 1e6
    fig = go.Figure(go.Histogram(x=samples, nbinsx=60, marker_color=BLUE, opacity=0.85, name="Simulations",
                                 hovertemplate="NPV $%{x:.2f}M: %{y} runs<extra></extra>"))
    for p, dash, pos in (("P90", "dash", "top left"), ("P50", "solid", "top"), ("P10", "dash", "top right")):
        fig.add_vline(x=mc["npv"][p] / 1e6, line=dict(color=MUTED, width=2, dash=dash),
                      annotation_text=p, annotation_position=pos)
    if samples.min() <= 0 <= samples.max():  # mark breakeven only when some runs lose money and some make it
        fig.add_vline(x=0, line=dict(color=ORANGE, width=2), annotation_text="$0", annotation_position="bottom right")
    fig.update_xaxes(title_text=f"NPV @ {r.rate_pct} ($M)")
    fig.update_yaxes(title_text="Simulations")
    return style(fig, dark, height=380, legend=False).update_layout(title="NPV distribution", hovermode="closest",
                                                                    bargap=0.05)


def tornado_chart(mc, dark):
    tor, base = mc["tornado"], mc["base_npv"]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=tor["input"], x=(tor["low"] - base) / 1e6, orientation="h", name="Input at low",
                         marker_color=BLUE, hovertemplate="%{y}: %{x:+.2f} $M<extra>low</extra>"))
    fig.add_trace(go.Bar(y=tor["input"], x=(tor["high"] - base) / 1e6, orientation="h", name="Input at high",
                         marker_color=ORANGE, hovertemplate="%{y}: %{x:+.2f} $M<extra>high</extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title_text="Change in NPV from the base case ($M)")
    return style(fig, dark, height=380).update_layout(title="What moves NPV most (tornado)", barmode="overlay",
                                                      hovermode="closest")
