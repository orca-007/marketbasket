"""
viz.py
------
Streamlit-free visualisation layer for the Market Basket Analysis project.
All chart builders return a Plotly Figure so the exact same function can be
called from the Colab notebook (fig.show()) or the Streamlit dashboard
(st.plotly_chart(fig)) with identical results and a consistent visual
language across both deliverables.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

# --------------------------------------------------------------------------
# BRAND PALETTE — warm, earthy "grocery aisle" theme used everywhere
# --------------------------------------------------------------------------
BG = "#FAF8F3"
INK = "#22302A"
PRIMARY = "#2F6F4E"      # avocado green   — brand / structure
ACCENT = "#D9622B"       # burnt orange    — highlight / call-to-action
GOLD = "#E3A93A"         # turmeric gold   — tertiary accent / High margin
SAGE = "#8FA396"         # muted sage      — gridlines / Medium margin
CLAY = "#B6543C"         # clay red        — warnings / negative
LOW_MARGIN_COLOR = "#9AA7A0"
MED_MARGIN_COLOR = "#2F6F4E"
HIGH_MARGIN_COLOR = "#E3A93A"

MARGIN_COLOR_MAP = {"Low": LOW_MARGIN_COLOR, "Medium": MED_MARGIN_COLOR, "High": HIGH_MARGIN_COLOR}

FONT = "Avenir Next, Helvetica Neue, Arial, sans-serif"

TEMPLATE_LAYOUT = dict(
    paper_bgcolor=BG,
    plot_bgcolor=BG,
    font=dict(family=FONT, color=INK, size=13),
    margin=dict(l=50, r=30, t=60, b=50),
    title_font=dict(size=18, color=INK),
)


def _style(fig: go.Figure, title: str = "", height: int = 440) -> go.Figure:
    fig.update_layout(**TEMPLATE_LAYOUT, title=title, height=height)
    fig.update_xaxes(showgrid=True, gridcolor="#E7E2D8", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#E7E2D8", zeroline=False)
    return fig


# --------------------------------------------------------------------------
# EDA charts
# --------------------------------------------------------------------------

def fig_item_frequency(item_freq: pd.DataFrame, top_n: int = 20) -> go.Figure:
    d = item_freq.head(top_n).sort_values("count")
    fig = go.Figure(
        go.Bar(
            x=d["count"], y=d["item"], orientation="h",
            marker=dict(color=PRIMARY),
            hovertemplate="%{y}: %{x} purchases<extra></extra>",
        )
    )
    return _style(fig, f"Top {top_n} items by purchase frequency", height=520)


def fig_long_tail(item_freq: pd.DataFrame) -> go.Figure:
    d = item_freq.sort_values("count", ascending=False).reset_index(drop=True)
    d["rank"] = np.arange(1, len(d) + 1)
    fig = go.Figure(
        go.Bar(x=d["rank"], y=d["count"], marker=dict(color=SAGE),
               hovertemplate="Rank %{x}<br>%{customdata}: %{y}<extra></extra>",
               customdata=d["item"])
    )
    fig.update_layout(xaxis_title="Item rank (1 = most popular)", yaxis_title="Purchase count")
    return _style(fig, "The long tail: 167 items, very few of them dominant", height=400)


def fig_basket_size_hist(baskets: pd.DataFrame) -> go.Figure:
    fig = go.Figure(
        go.Histogram(x=baskets["basket_size"], marker=dict(color=ACCENT),
                      xbins=dict(start=1.5, end=12.5, size=1))
    )
    fig.update_layout(xaxis_title="Items per basket", yaxis_title="Number of baskets")
    return _style(fig, "Basket size distribution — most trips are small top-ups", height=380)


def fig_weekday_pattern(baskets: pd.DataFrame) -> go.Figure:
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    counts = baskets["weekday_name"].value_counts().reindex(order)
    colors = [ACCENT if d in ("Saturday", "Sunday") else PRIMARY for d in order]
    fig = go.Figure(go.Bar(x=order, y=counts.values, marker=dict(color=colors)))
    fig.update_layout(yaxis_title="Number of baskets")
    return _style(fig, "Baskets by day of week (orange = weekend)", height=380)


def fig_monthly_trend(baskets: pd.DataFrame) -> go.Figure:
    monthly = baskets.groupby(baskets["Date"].dt.to_period("M")).size()
    x = monthly.index.astype(str)
    fig = go.Figure(go.Scatter(x=x, y=monthly.values, mode="lines+markers",
                                line=dict(color=PRIMARY, width=2), marker=dict(color=ACCENT)))
    fig.update_layout(yaxis_title="Baskets", xaxis_title="Month")
    return _style(fig, "Basket volume over time", height=380)


# --------------------------------------------------------------------------
# Rule-mining charts
# --------------------------------------------------------------------------

def fig_rules_scatter(rules: pd.DataFrame) -> go.Figure:
    if rules.empty:
        return _style(go.Figure(), "No rules at current thresholds", height=420)
    d = rules.copy()
    d["label"] = d["antecedents_str"] + " → " + d["consequents_str"]
    fig = px.scatter(
        d, x="support", y="confidence", size="lift", color="lift",
        color_continuous_scale=[SAGE, PRIMARY, ACCENT, GOLD],
        hover_name="label",
        hover_data={"support": ":.4f", "confidence": ":.3f", "lift": ":.2f"},
    )
    fig.update_traces(marker=dict(line=dict(width=0.5, color=INK)))
    fig.update_layout(coloraxis_colorbar=dict(title="Lift"))
    return _style(fig, "Every discovered pairing — support vs. confidence, sized & colored by lift", height=460)


def fig_top_rules_bar(rules: pd.DataFrame, top_n: int = 15, metric: str = "lift") -> go.Figure:
    if rules.empty:
        return _style(go.Figure(), "No rules at current thresholds", height=420)
    d = rules.sort_values(metric, ascending=False).head(top_n).copy()
    d["label"] = d["antecedents_str"] + " → " + d["consequents_str"]
    d = d.sort_values(metric)
    fig = go.Figure(
        go.Bar(x=d[metric], y=d["label"], orientation="h", marker=dict(color=ACCENT),
               hovertemplate="%{y}<br>" + metric + ": %{x:.3f}<extra></extra>")
    )
    return _style(fig, f"Top {top_n} rules by {metric}", height=460)


def fig_anchor_bar(anchor_scores: pd.DataFrame, top_n: int = 15) -> go.Figure:
    if anchor_scores.empty:
        return _style(go.Figure(), "No anchors at current thresholds", height=420)
    d = anchor_scores.head(top_n).sort_values("anchor_score")
    fig = go.Figure(
        go.Bar(x=d["anchor_score"], y=d["item"], orientation="h", marker=dict(color=PRIMARY),
               hovertemplate="%{y}<br>Anchor score: %{x:.2f}<extra></extra>")
    )
    return _style(fig, f"Top {top_n} anchor products (most & strongest attachments)", height=460)


def fig_margin_tier_donut(margin_lookup: pd.DataFrame) -> go.Figure:
    counts = margin_lookup["margin_tier"].value_counts().reindex(["Low", "Medium", "High"])
    fig = go.Figure(
        go.Pie(labels=counts.index, values=counts.values, hole=0.55,
               marker=dict(colors=[MARGIN_COLOR_MAP[t] for t in counts.index]))
    )
    return _style(fig, "Catalogue split by illustrative margin tier", height=360)


def fig_margin_opportunity(opp: pd.DataFrame, top_n: int = 12) -> go.Figure:
    if opp.empty:
        return _style(go.Figure(), "No margin-step-up rules found", height=420)
    d = opp.head(top_n).copy()
    d["label"] = d["antecedent_item"] + " → " + d["consequent_item"]
    d = d.sort_values("margin_opportunity_score")
    colors = [MARGIN_COLOR_MAP.get(t, PRIMARY) for t in d["consequent_margin_tier"]]
    fig = go.Figure(
        go.Bar(x=d["margin_opportunity_score"], y=d["label"], orientation="h",
               marker=dict(color=colors),
               hovertemplate="%{y}<br>Score: %{x:.2f}<extra></extra>")
    )
    return _style(fig, f"Top {top_n} margin-mix opportunities (low-margin anchor → richer attachment)", height=460)


def fig_support_sensitivity(curve: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=curve["min_support"], y=curve["n_pairs"], name="Pairs",
                              mode="lines+markers", line=dict(color=PRIMARY, width=3)))
    fig.add_trace(go.Scatter(x=curve["min_support"], y=curve["n_triples_plus"], name="Triples+",
                              mode="lines+markers", line=dict(color=ACCENT, width=3)))
    fig.update_layout(xaxis_title="Minimum support threshold", yaxis_title="Number of combinations found",
                       legend=dict(orientation="h", y=1.1))
    return _style(fig, "Coverage vs. specificity: how many product combinations survive at each threshold", height=420)


def fig_bootstrap_ci(boot: pd.DataFrame) -> go.Figure:
    if boot.empty:
        return _style(go.Figure(), "No bootstrap results", height=380)
    d = boot.copy()
    d["label"] = d["antecedent"] + " → " + d["consequent"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=d["boot_mean_lift"], y=d["label"], mode="markers",
        marker=dict(size=12, color=ACCENT),
        error_x=dict(
            type="data",
            symmetric=False,
            array=d["boot_ci_high"] - d["boot_mean_lift"],
            arrayminus=d["boot_mean_lift"] - d["boot_ci_low"],
            color=PRIMARY, thickness=2, width=6,
        ),
        hovertemplate="%{y}<br>Mean lift: %{x:.2f}<extra></extra>",
    ))
    fig.add_vline(x=1.0, line_dash="dash", line_color=CLAY,
                  annotation_text="lift = 1 (no association)")
    fig.update_layout(xaxis_title="Bootstrap lift (mean, 95% CI)")
    return _style(fig, "Bootstrap stability of selected rules (200+ resamples)", height=380)


def fig_segment_comparison(cmp: pd.DataFrame, label_a: str, label_b: str, top_n: int = 12) -> go.Figure:
    if cmp.empty:
        return _style(go.Figure(), "No comparable rules", height=420)
    d = cmp.head(top_n).sort_values(f"lift_{label_a}", na_position="first")
    fig = go.Figure()
    fig.add_trace(go.Bar(y=d["pair"], x=d[f"lift_{label_a}"], name=label_a.title(),
                          orientation="h", marker=dict(color=PRIMARY)))
    fig.add_trace(go.Bar(y=d["pair"], x=d[f"lift_{label_b}"], name=label_b.title(),
                          orientation="h", marker=dict(color=ACCENT)))
    fig.update_layout(barmode="group", xaxis_title="Lift", legend=dict(orientation="h", y=1.08))
    return _style(fig, f"Lift comparison: {label_a} vs {label_b}", height=460)


# --------------------------------------------------------------------------
# Network graph (NetworkX layout -> Plotly render)
# --------------------------------------------------------------------------

def build_network_figure(
    edges: pd.DataFrame,
    margin_lookup: pd.DataFrame | None = None,
    anchor_scores: pd.DataFrame | None = None,
    seed: int = 42,
) -> go.Figure:
    """Render a product-affinity network: nodes = items, edges = rules (weighted by lift)."""
    if edges.empty:
        return _style(go.Figure(), "No edges to display at current thresholds", height=520)

    G = nx.DiGraph()
    for _, row in edges.iterrows():
        G.add_edge(row["source"], row["target"], weight=row["lift"])

    pos = nx.spring_layout(G, seed=seed, k=0.9 / max(len(G.nodes()) ** 0.5, 0.1))

    edge_x, edge_y = [], []
    for u, v in G.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x += [x0, x1, None]
        edge_y += [y0, y1, None]
    edge_trace = go.Scatter(x=edge_x, y=edge_y, mode="lines",
                             line=dict(width=1, color="#C9C2B2"), hoverinfo="none")

    margin_map = {}
    if margin_lookup is not None:
        margin_map = dict(zip(margin_lookup["item"], margin_lookup["margin_tier"]))
    score_map = {}
    if anchor_scores is not None and not anchor_scores.empty:
        score_map = dict(zip(anchor_scores["item"], anchor_scores["anchor_score"]))

    node_x, node_y, node_text, node_color, node_size = [], [], [], [], []
    for node in G.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        deg = G.degree(node)
        node_text.append(f"{node}<br>connections: {deg}")
        node_color.append(MARGIN_COLOR_MAP.get(margin_map.get(node, "Medium"), PRIMARY))
        node_size.append(14 + 6 * np.sqrt(score_map.get(node, deg)))

    node_trace = go.Scatter(
        x=node_x, y=node_y, mode="markers+text",
        text=[n for n in G.nodes()], textposition="top center",
        textfont=dict(size=9, color=INK),
        marker=dict(size=node_size, color=node_color, line=dict(width=1, color=INK)),
        hovertext=node_text, hoverinfo="text",
    )

    fig = go.Figure(data=[edge_trace, node_trace])
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(showlegend=False)
    return _style(fig, "Product-affinity network (node color = margin tier, size = anchor strength)", height=600)
