"""
LEGO Explorer Dashboard
=======================
A multi-page Dash dashboard to explore how the LEGO company has changed over the years.

SETUP:
1. Install dependencies:
   pip install dash plotly pandas numpy dash-bootstrap-components

2. Download the Lego Database from Kaggle:
   https://www.kaggle.com/datasets/rtatman/lego-database
   Extract the CSV files into a folder called 'legos/' in the same directory as this script.

   Required files in legos/:
     - sets.csv
     - themes.csv
     - colors.csv
     - inventories.csv

3. Run:
   python lego_explorer.py

4. Open http://127.0.0.1:8050 in your browser.
"""

import os
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import dash
from dash import dcc, html, Input, Output, State, dash_table, callback_context
import dash_bootstrap_components as dbc

# ─────────────────────────────────────────────
#  DATA LOADING
# ─────────────────────────────────────────────
DATA_DIR = "legos"

def load_data():
    sets        = pd.read_csv(f"{DATA_DIR}/sets.csv")
    themes      = pd.read_csv(f"{DATA_DIR}/themes.csv")
    colors      = pd.read_csv(f"{DATA_DIR}/colors.csv")
    inventories = pd.read_csv(f"{DATA_DIR}/inventories.csv")
    return sets, themes, colors, inventories

try:
    sets, themes, colors, inventories = load_data()
    DATA_LOADED = True
except FileNotFoundError:
    DATA_LOADED = False
    sets = themes = colors = inventories = None

# ─────────────────────────────────────────────
#  PRE-COMPUTE AGGREGATIONS
# ─────────────────────────────────────────────
if DATA_LOADED:
    # Resolve parent theme names
    themes_named = themes.rename(columns={"id": "theme_id", "name": "theme_name"})
    parent_map   = themes.set_index("id")["name"].to_dict()
    themes_named["parent_name"] = themes_named["parent_id"].map(parent_map)

    # Sets enriched with theme info
    sets_full = sets.merge(themes_named[["theme_id","theme_name","parent_name"]], on="theme_id", how="left")
    sets_full["top_theme"] = sets_full["parent_name"].fillna(sets_full["theme_name"])

    YEAR_MIN = int(sets_full["year"].min())
    YEAR_MAX = int(sets_full["year"].max())
    ALL_THEMES = sorted(sets_full["top_theme"].dropna().unique().tolist())

    # Yearly aggregates
    yearly = (
        sets_full.groupby("year")
        .agg(num_sets=("set_num","count"), avg_parts=("num_parts","mean"), total_parts=("num_parts","sum"))
        .reset_index()
    )

    # Theme counts over time
    theme_year = (
        sets_full.groupby(["year","top_theme"])
        .size().reset_index(name="count")
    )

    # Color palette from colors.csv — transparent vs opaque counts
    colors_clean = colors.copy()
    colors_clean["Type"] = colors_clean["is_trans"].astype(str).str.strip().str.lower().map(
        {"true": "Transparent", "false": "Opaque", "t": "Transparent", "f": "Opaque",
         "1": "Transparent", "0": "Opaque"}
    ).fillna("Opaque")
    color_type_counts = colors_clean.groupby("Type").size().reset_index(name="count")

    # Parts complexity buckets from sets.csv
    parts_clean = sets_full["num_parts"].fillna(0).clip(lower=0)
    sets_full["parts_bucket"] = pd.cut(
        parts_clean,
        bins=[0, 50, 100, 200, 500, 1000, 5000, 99999],
        labels=["1-50", "51-100", "101-200", "201-500", "501-1000", "1001-5000", "5000+"],
        include_lowest=True,
    )
    _bc = sets_full["parts_bucket"].value_counts().sort_index()
    bucket_counts = pd.DataFrame({"bucket": _bc.index.astype(str), "count": _bc.values})

    # Avg parts by top theme (top 15)
    theme_complexity = (
        sets_full.groupby("top_theme")["num_parts"]
        .mean().reset_index().rename(columns={"num_parts": "avg_parts"})
        .sort_values("avg_parts", ascending=False).head(15)
    )

else:
    YEAR_MIN, YEAR_MAX = 1949, 2017
    ALL_THEMES = []

# ─────────────────────────────────────────────
#  STYLE CONSTANTS  (dark LEGO-yellow theme)
# ─────────────────────────────────────────────
BG        = "#0d0d0d"
SURFACE   = "#161616"
CARD      = "#1e1e1e"
BORDER    = "#2a2a2a"
YELLOW    = "#FFD700"
RED       = "#E3000B"
BLUE      = "#006DB7"
WHITE     = "#F0F0F0"
MUTED     = "#888"
FONT_HEAD = "'Bebas Neue', 'Arial Black', sans-serif"
FONT_BODY = "'DM Sans', 'Segoe UI', sans-serif"

PLOT_TEMPLATE = dict(
    layout=dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=WHITE, family=FONT_BODY),
        xaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER),
        yaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER),
        colorway=[YELLOW, RED, BLUE, "#FF6B6B", "#4ECDC4", "#45B7D1", "#96CEB4", "#FFEAA7"],
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=WHITE)),
        margin=dict(t=40, r=20, b=40, l=50),
    )
)

# ─────────────────────────────────────────────
#  HELPER: card wrapper
# ─────────────────────────────────────────────
def card(children, style=None):
    base = {
        "background": CARD,
        "border": f"1px solid {BORDER}",
        "borderRadius": "12px",
        "padding": "24px",
        "marginBottom": "20px",
    }
    if style:
        base.update(style)
    return html.Div(children, style=base)

def stat_card(label, value, color=YELLOW):
    return html.Div([
        html.Div(value, style={"fontSize":"2.4rem","fontWeight":"700","color":color,"fontFamily":FONT_HEAD,"letterSpacing":"1px"}),
        html.Div(label, style={"fontSize":"0.8rem","color":MUTED,"textTransform":"uppercase","letterSpacing":"2px","marginTop":"4px"}),
    ], style={
        "background": CARD, "border": f"1px solid {BORDER}", "borderRadius": "12px",
        "padding": "20px 24px", "flex": "1", "minWidth": "150px",
    })

def nav_btn(label, href, color=YELLOW):
    return dcc.Link(html.Button(label, style={
        "background": color, "color": BG, "border": "none", "borderRadius": "8px",
        "padding": "12px 28px", "fontFamily": FONT_HEAD, "fontSize": "1rem",
        "letterSpacing": "1px", "cursor": "pointer", "textTransform": "uppercase",
        "marginRight": "10px", "transition": "opacity .2s",
    }), href=href)

def back_btn(href="/experience-2"):
    return dcc.Link("← Back to Hub", href=href, style={
        "color": MUTED, "textDecoration": "none", "fontSize": "0.85rem",
        "display": "inline-block", "marginBottom": "20px",
        "fontFamily": FONT_BODY, "letterSpacing": "1px",
    })

def section_title(text, accent=YELLOW):
    return html.H2(text, style={
        "fontFamily": FONT_HEAD, "fontSize": "2rem", "letterSpacing": "3px",
        "color": WHITE, "marginBottom": "4px",
        "borderLeft": f"4px solid {accent}", "paddingLeft": "14px",
    })

def apply_template(fig):
    fig.update_layout(**PLOT_TEMPLATE["layout"])
    return fig

# ─────────────────────────────────────────────
#  PAGE LAYOUTS
# ─────────────────────────────────────────────

# ── HOME PAGE ──────────────────────────────────────────────────────────────────
def layout_home():
    if DATA_LOADED:
        total_sets   = f"{len(sets):,}"
        total_themes = f"{sets_full['top_theme'].nunique():,}"
        total_parts  = f"{int(sets['num_parts'].sum()):,}"
        years_span   = f"{YEAR_MAX - YEAR_MIN}"
    else:
        total_sets = total_themes = total_parts = years_span = "—"

    return html.Div([
        # Hero
        html.Div([
            html.Div("●", style={"color": RED, "fontSize": "3rem", "lineHeight": "1"}),
            html.H1("LEGO EXPLORER", style={
                "fontFamily": FONT_HEAD, "fontSize": "clamp(3rem,8vw,6rem)",
                "letterSpacing": "6px", "color": WHITE, "margin": "0",
                "lineHeight": "1",
            }),
            html.Div("HOW THE BRICK EMPIRE CHANGED THE WORLD", style={
                "fontFamily": FONT_BODY, "color": YELLOW, "letterSpacing": "4px",
                "fontSize": "0.85rem", "marginTop": "10px",
            }),
            html.P(
                f"A data-driven journey through {years_span} years of LEGO history — "
                "from humble wooden toys to a global cultural phenomenon.",
                style={"color": MUTED, "maxWidth": "540px", "margin": "20px auto 0",
                       "fontSize": "1rem", "fontFamily": FONT_BODY, "lineHeight": "1.7"}
            ),
            html.Div([
                nav_btn("Explore Now", "/experience-2"),
            ], style={"marginTop": "32px"}),
        ], style={
            "textAlign": "center", "padding": "80px 20px 60px",
            "borderBottom": f"1px solid {BORDER}",
        }),

        # Stats row
        html.Div([
            stat_card("Total Sets", total_sets, YELLOW),
            stat_card("Unique Themes", total_themes, RED),
            stat_card("Total Parts", total_parts, BLUE),
            stat_card("Years of Data", years_span, "#4ECDC4"),
        ], style={"display":"flex","gap":"16px","flexWrap":"wrap","padding":"32px 40px"}),

        # Teaser cards
        html.Div([
            html.Div([
                card([
                    html.Div("01", style={"fontFamily":FONT_HEAD,"fontSize":"3rem","color":BORDER,"lineHeight":"1"}),
                    html.H3("SETS & GROWTH", style={"fontFamily":FONT_HEAD,"color":YELLOW,"letterSpacing":"2px","margin":"8px 0 4px"}),
                    html.P("How LEGO's catalogue exploded from a handful of sets to thousands per year.", style={"color":MUTED,"fontFamily":FONT_BODY,"fontSize":"0.9rem"}),
                    dcc.Link("View Experience →", href="/experience-1", style={"color":YELLOW,"fontFamily":FONT_BODY,"fontSize":"0.85rem"}),
                ]),
                card([
                    html.Div("02", style={"fontFamily":FONT_HEAD,"fontSize":"3rem","color":BORDER,"lineHeight":"1"}),
                    html.H3("THEME UNIVERSE", style={"fontFamily":FONT_HEAD,"color":RED,"letterSpacing":"2px","margin":"8px 0 4px"}),
                    html.P("Explore the thematic empires LEGO built — from City to Star Wars.", style={"color":MUTED,"fontFamily":FONT_BODY,"fontSize":"0.9rem"}),
                    dcc.Link("View Experience →", href="/experience-2", style={"color":RED,"fontFamily":FONT_BODY,"fontSize":"0.85rem"}),
                ]),
                card([
                    html.Div("03", style={"fontFamily":FONT_HEAD,"fontSize":"3rem","color":BORDER,"lineHeight":"1"}),
                    html.H3("PARTS & COLORS", style={"fontFamily":FONT_HEAD,"color":BLUE,"letterSpacing":"2px","margin":"8px 0 4px"}),
                    html.P("Dive into color diversity and part complexity across the decades.", style={"color":MUTED,"fontFamily":FONT_BODY,"fontSize":"0.9rem"}),
                    dcc.Link("View Experience →", href="/experience-3", style={"color":BLUE,"fontFamily":FONT_BODY,"fontSize":"0.85rem"}),
                ]),
            ], style={"display":"grid","gridTemplateColumns":"repeat(auto-fit,minmax(220px,1fr))","gap":"16px","padding":"0 40px 40px"}),
        ]),
    ], style={"background": BG, "minHeight": "100vh"})


# ── EXPERIENCE 2: HUB (Theme Universe) ─────────────────────────────────────────
def layout_exp2():
    if DATA_LOADED:
        top_themes = (
            sets_full.groupby("top_theme")
            .agg(sets=("set_num","count"), avg_parts=("num_parts","mean"))
            .reset_index().sort_values("sets", ascending=False).head(25)
        )
        fig_treemap = px.treemap(
            top_themes, path=["top_theme"], values="sets",
            color="avg_parts", color_continuous_scale=["#1e1e1e", YELLOW],
            title="Theme Landscape by Set Count (color = avg parts)",
        )
        fig_treemap.update_layout(**PLOT_TEMPLATE["layout"], height=480,
                                   coloraxis_colorbar=dict(title="Avg Parts", tickfont=dict(color=WHITE)))
        fig_treemap.update_traces(textfont=dict(color="white"))

        # Theme growth over time (top 8 themes)
        top8 = top_themes["top_theme"].head(8).tolist()
        growth = theme_year[theme_year["top_theme"].isin(top8)]
        fig_line = px.line(growth, x="year", y="count", color="top_theme",
                           title="Annual Sets Released — Top 8 Themes")
        fig_line.update_layout(**PLOT_TEMPLATE["layout"], height=320)
        fig_line.update_layout(legend=dict(orientation="h", y=-0.25))
        fig_line.update_traces(line=dict(width=2))
    else:
        fig_treemap = go.Figure()
        fig_line    = go.Figure()

    return html.Div([
        html.Div([
            dcc.Link("← Home", href="/", style={"color":MUTED,"textDecoration":"none","fontSize":"0.85rem","fontFamily":FONT_BODY}),
        ], style={"padding":"24px 40px 0"}),

        html.Div([
            html.Div([
                section_title("THEME UNIVERSE", RED),
                html.P("The hub of LEGO exploration — discover how themes evolved.", style={"color":MUTED,"fontFamily":FONT_BODY}),
            ], style={"flex":"1"}),
            html.Div([
                nav_btn("← Sets & Growth", "/experience-1", YELLOW),
                nav_btn("Parts & Colors →", "/experience-3", BLUE),
            ], style={"display":"flex","alignItems":"center"}),
        ], style={"display":"flex","alignItems":"flex-start","justifyContent":"space-between","padding":"24px 40px 16px","flexWrap":"wrap","gap":"16px"}),

        html.Div([
            card([dcc.Graph(figure=fig_treemap, config={"displayModeBar":False})]),
            card([dcc.Graph(figure=fig_line,    config={"displayModeBar":False})]),
            html.Div([
                nav_btn("Deep-dive Filters", "/filters", RED),
                nav_btn("Raw Data", "/raw-data", MUTED),
            ], style={"display":"flex","gap":"10px","flexWrap":"wrap"}),
        ], style={"padding":"0 40px 40px"}),
    ], style={"background": BG, "minHeight": "100vh"})


# ── EXPERIENCE 1: Sets & Growth ────────────────────────────────────────────────
def layout_exp1():
    if DATA_LOADED:
        fig_sets = px.bar(yearly, x="year", y="num_sets",
                          title="Number of Sets Released Per Year",
                          color="num_sets", color_continuous_scale=["#1e1e1e", YELLOW])
        fig_sets.update_layout(**PLOT_TEMPLATE["layout"], height=320, showlegend=False)
        fig_sets.update_coloraxes(showscale=False)

        fig_parts = go.Figure()
        fig_parts.add_trace(go.Scatter(x=yearly["year"], y=yearly["avg_parts"].round(1),
            mode="lines+markers", line=dict(color=YELLOW, width=2.5),
            marker=dict(color=YELLOW, size=5), name="Avg Parts/Set"))
        fig_parts.add_trace(go.Bar(x=yearly["year"], y=yearly["total_parts"],
            name="Total Parts", marker_color=BLUE, opacity=0.35,
            yaxis="y2"))
        fig_parts.update_layout(**PLOT_TEMPLATE["layout"], height=340,
                                title="Complexity Over Time — Avg Parts per Set & Total Parts")
        fig_parts.update_layout(
            yaxis=dict(title="Avg Parts/Set", gridcolor=BORDER, color=YELLOW),
            yaxis2=dict(title="Total Parts", overlaying="y", side="right", color=BLUE, showgrid=False),
            legend=dict(orientation="h", y=-0.25)
        )

        # Decade analysis — use a local copy to avoid mutating global sets_full
        _sets = sets_full.copy()
        _sets["decade"] = (_sets["year"] // 10 * 10).astype(str) + "s"
        decade_theme = (
            _sets.groupby(["decade","top_theme"]).size().reset_index(name="count")
        )
        top10 = _sets["top_theme"].value_counts().head(10).index.tolist()
        decade_theme_top = decade_theme[decade_theme["top_theme"].isin(top10)]
        fig_decade = px.bar(decade_theme_top, x="decade", y="count", color="top_theme",
                            title="Set Releases by Decade — Top 10 Themes",
                            barmode="stack")
        fig_decade.update_layout(**PLOT_TEMPLATE["layout"], height=340)
        fig_decade.update_layout(legend=dict(orientation="h", y=-0.3))
    else:
        fig_sets = fig_parts = fig_decade = go.Figure()

    return html.Div([
        html.Div([back_btn()], style={"padding":"24px 40px 0"}),
        html.Div([
            section_title("SETS & GROWTH", YELLOW),
            html.P("How LEGO's product catalogue exploded over seven decades.", style={"color":MUTED,"fontFamily":FONT_BODY}),
        ], style={"padding":"8px 40px 20px"}),
        html.Div([
            card([dcc.Graph(figure=fig_sets,   config={"displayModeBar":False})]),
            card([dcc.Graph(figure=fig_parts,  config={"displayModeBar":False})]),
            card([dcc.Graph(figure=fig_decade, config={"displayModeBar":False})]),
            html.Div([
                nav_btn("Explore with Filters", "/filters", YELLOW),
                nav_btn("Raw Data", "/raw-data", MUTED),
            ], style={"display":"flex","gap":"10px","flexWrap":"wrap"}),
        ], style={"padding":"0 40px 40px"}),
    ], style={"background": BG, "minHeight": "100vh"})


# ── EXPERIENCE 3: Parts & Colors ───────────────────────────────────────────────
def layout_exp3():
    if DATA_LOADED:
        # Parts complexity histogram (bucket bar chart)
        fig_buckets = px.bar(
            bucket_counts, x="bucket", y="count",
            title="Set Complexity — Distribution of Parts Count",
            color="count", color_continuous_scale=["#1e1e1e", BLUE],
        )
        fig_buckets.update_layout(**PLOT_TEMPLATE["layout"], height=300,
                                   showlegend=False, xaxis_title="Parts Range", yaxis_title="Number of Sets")
        fig_buckets.update_coloraxes(showscale=False)

        # Avg parts by theme
        fig_theme_parts = px.bar(
            theme_complexity.sort_values("avg_parts"), x="avg_parts", y="top_theme",
            orientation="h", title="Average Parts per Set — Top 15 Most Complex Themes",
            color="avg_parts", color_continuous_scale=["#1e1e1e", YELLOW],
        )
        fig_theme_parts.update_layout(**PLOT_TEMPLATE["layout"], height=420,
                                       showlegend=False, yaxis_title="", xaxis_title="Avg Parts / Set")
        fig_theme_parts.update_coloraxes(showscale=False)

        # Avg parts per set over time
        fig_complexity = go.Figure()
        fig_complexity.add_trace(go.Scatter(
            x=yearly["year"], y=yearly["avg_parts"].round(1),
            mode="lines+markers", fill="tozeroy",
            line=dict(color=YELLOW, width=2.5),
            fillcolor="rgba(255,215,0,0.08)",
            marker=dict(color=YELLOW, size=4), name="Avg Parts/Set",
        ))
        fig_complexity.update_layout(**PLOT_TEMPLATE["layout"], height=280,
                                      title="Rising Complexity — Avg Parts per Set Over Time",
                                      yaxis_title="Avg Parts / Set")

        # Transparent vs opaque color count (from colors.csv palette)
        fig_trans = px.pie(
            color_type_counts, names="Type", values="count",
            title="Color Palette — Transparent vs Opaque Colors",
            hole=0.5,
            color_discrete_map={"Transparent": BLUE, "Opaque": YELLOW},
        )
        fig_trans.update_layout(**PLOT_TEMPLATE["layout"], height=300)
        fig_trans.update_traces(textfont_color="white")
    else:
        fig_buckets = fig_theme_parts = fig_complexity = fig_trans = go.Figure()

    return html.Div([
        html.Div([back_btn()], style={"padding":"24px 40px 0"}),
        html.Div([
            section_title("PARTS & COLORS", BLUE),
            html.P("Set complexity and color diversity across the decades.", style={"color":MUTED,"fontFamily":FONT_BODY}),
        ], style={"padding":"8px 40px 20px"}),
        html.Div([
            card([dcc.Graph(figure=fig_complexity,   config={"displayModeBar":False})]),
            html.Div([
                card([dcc.Graph(figure=fig_buckets,      config={"displayModeBar":False})],
                     style={"flex":"1","minWidth":"300px"}),
                card([dcc.Graph(figure=fig_trans,        config={"displayModeBar":False})],
                     style={"flex":"1","minWidth":"280px"}),
            ], style={"display":"flex","gap":"16px","flexWrap":"wrap"}),
            card([dcc.Graph(figure=fig_theme_parts, config={"displayModeBar":False})]),
            html.Div([
                nav_btn("Explore with Filters", "/filters", BLUE),
                nav_btn("Raw Data", "/raw-data", MUTED),
            ], style={"display":"flex","gap":"10px","flexWrap":"wrap"}),
        ], style={"padding":"0 40px 40px"}),
    ], style={"background": BG, "minHeight": "100vh"})


# ── FILTERS / VIEWS ────────────────────────────────────────────────────────────
def layout_filters():
    theme_opts = [{"label": t, "value": t} for t in ALL_THEMES]
    return html.Div([
        html.Div([back_btn("/experience-2")], style={"padding":"24px 40px 0"}),
        html.Div([
            section_title("FILTERS & VIEWS", "#4ECDC4"),
            html.P("Slice the data any way you like across years and themes.", style={"color":MUTED,"fontFamily":FONT_BODY}),
        ], style={"padding":"8px 40px 16px"}),

        html.Div([
            # Filter panel
            card([
                html.H4("YEAR RANGE", style={"fontFamily":FONT_HEAD,"color":YELLOW,"letterSpacing":"2px","marginTop":"0","fontSize":"1.1rem"}),
                dcc.RangeSlider(
                    id="year-slider", min=YEAR_MIN, max=YEAR_MAX,
                    value=[YEAR_MIN, YEAR_MAX], step=1,
                    marks={y: {"label":str(y),"style":{"color":MUTED,"fontSize":"0.7rem"}}
                           for y in range(YEAR_MIN, YEAR_MAX+1, 10)},
                    tooltip={"placement":"bottom","always_visible":True},
                ),
                html.H4("THEMES", style={"fontFamily":FONT_HEAD,"color":YELLOW,"letterSpacing":"2px","marginTop":"24px","fontSize":"1.1rem"}),
                dcc.Dropdown(
                    id="theme-dropdown", options=theme_opts,
                    multi=True, placeholder="All themes...",
                    style={"background":SURFACE,"color":WHITE},
                    className="dark-dropdown",
                ),
                html.H4("METRIC", style={"fontFamily":FONT_HEAD,"color":YELLOW,"letterSpacing":"2px","marginTop":"24px","fontSize":"1.1rem"}),
                dcc.RadioItems(
                    id="metric-radio",
                    options=[
                        {"label":"  Number of Sets",  "value":"num_sets"},
                        {"label":"  Avg Parts/Set",   "value":"avg_parts"},
                        {"label":"  Total Parts",     "value":"total_parts"},
                    ],
                    value="num_sets",
                    style={"color":WHITE,"fontFamily":FONT_BODY,"lineHeight":"2"},
                    inputStyle={"marginRight":"8px","accentColor":YELLOW},
                ),
                html.Div([
                    html.Button("Apply Filters", id="apply-btn", n_clicks=0, style={
                        "background":YELLOW,"color":BG,"border":"none","borderRadius":"8px",
                        "padding":"12px 28px","fontFamily":FONT_HEAD,"fontSize":"1rem",
                        "letterSpacing":"1px","cursor":"pointer","marginTop":"20px","width":"100%",
                    }),
                ]),
            ], style={"width":"280px","flexShrink":"0"}),

            # Charts panel
            html.Div([
                card([dcc.Graph(id="filter-bar-chart",   config={"displayModeBar":False})]),
                card([dcc.Graph(id="filter-line-chart",  config={"displayModeBar":False})]),
                card([dcc.Graph(id="filter-theme-chart", config={"displayModeBar":False})]),
                dcc.Link(
                    html.Button("View Raw Data →", style={
                        "background":MUTED,"color":WHITE,"border":"none","borderRadius":"8px",
                        "padding":"12px 28px","fontFamily":FONT_HEAD,"fontSize":"1rem",
                        "letterSpacing":"1px","cursor":"pointer",
                    }), href="/raw-data"
                ),
            ], style={"flex":"1","minWidth":"0"}),
        ], style={"display":"flex","gap":"20px","padding":"0 40px 40px","alignItems":"flex-start","flexWrap":"wrap"}),
    ], style={"background": BG, "minHeight": "100vh"})


# ── RAW DATA ───────────────────────────────────────────────────────────────────
def layout_raw():
    if DATA_LOADED:
        display_df = sets_full[["set_num","name","year","top_theme","theme_name","num_parts"]].copy()
        display_df.columns = ["Set #","Name","Year","Top Theme","Sub-Theme","# Parts"]
        display_df = display_df.sort_values("Year", ascending=False)
    else:
        display_df = pd.DataFrame(columns=["Set #","Name","Year","Top Theme","Sub-Theme","# Parts"])

    return html.Div([
        html.Div([back_btn("/filters")], style={"padding":"24px 40px 0"}),
        html.Div([
            section_title("RAW DATA", MUTED),
            html.P("Browse, search and sort the underlying dataset.", style={"color":MUTED,"fontFamily":FONT_BODY}),
        ], style={"padding":"8px 40px 20px"}),

        html.Div([
            card([
                dcc.Input(id="search-box", type="text", placeholder="Search sets, themes...",
                    debounce=True,
                    style={"background":SURFACE,"border":f"1px solid {BORDER}","borderRadius":"8px",
                           "color":WHITE,"padding":"10px 16px","width":"100%","fontFamily":FONT_BODY,
                           "fontSize":"0.95rem","marginBottom":"16px","boxSizing":"border-box"}),
                dash_table.DataTable(
                    id="raw-table",
                    columns=[{"name":c,"id":c} for c in display_df.columns],
                    data=display_df.to_dict("records"),
                    page_size=20,
                    sort_action="native",
                    filter_action="native",
                    style_table={"overflowX":"auto"},
                    style_cell={
                        "background":SURFACE,"color":WHITE,"border":f"1px solid {BORDER}",
                        "fontFamily":FONT_BODY,"fontSize":"0.85rem","padding":"10px 14px",
                        "textAlign":"left",
                    },
                    style_header={
                        "background":CARD,"color":YELLOW,"fontFamily":FONT_HEAD,
                        "letterSpacing":"1px","borderBottom":f"2px solid {YELLOW}",
                        "fontSize":"0.85rem",
                    },
                    style_data_conditional=[
                        {"if":{"row_index":"odd"},"background":"#1a1a1a"},
                    ],
                ),
            ]),
        ], style={"padding":"0 40px 40px"}),
    ], style={"background": BG, "minHeight": "100vh"})


# ─────────────────────────────────────────────
#  APP INIT
# ─────────────────────────────────────────────
external_stylesheets = [
    dbc.themes.BOOTSTRAP,
    "https://fonts.googleapis.com/css2?family=Bebas+Neue&family=DM+Sans:wght@400;500;600&display=swap",
]

app = dash.Dash(
    __name__,
    external_stylesheets=external_stylesheets,
    suppress_callback_exceptions=True,
    title="LEGO Explorer",
)

# Expose the Flask server for Gunicorn
server = app.server

app.layout = html.Div([
    dcc.Location(id="url", refresh=False),
    html.Div(id="page-content"),

    # Global nav bar (minimal)
    html.Div([
        dcc.Link("HOME",     href="/",             style={"color":MUTED,"margin":"0 12px","textDecoration":"none","fontFamily":FONT_HEAD,"fontSize":"0.85rem","letterSpacing":"2px"}),
        dcc.Link("GROWTH",   href="/experience-1", style={"color":MUTED,"margin":"0 12px","textDecoration":"none","fontFamily":FONT_HEAD,"fontSize":"0.85rem","letterSpacing":"2px"}),
        dcc.Link("THEMES",   href="/experience-2", style={"color":MUTED,"margin":"0 12px","textDecoration":"none","fontFamily":FONT_HEAD,"fontSize":"0.85rem","letterSpacing":"2px"}),
        dcc.Link("PARTS",    href="/experience-3", style={"color":MUTED,"margin":"0 12px","textDecoration":"none","fontFamily":FONT_HEAD,"fontSize":"0.85rem","letterSpacing":"2px"}),
        dcc.Link("FILTERS",  href="/filters",      style={"color":MUTED,"margin":"0 12px","textDecoration":"none","fontFamily":FONT_HEAD,"fontSize":"0.85rem","letterSpacing":"2px"}),
        dcc.Link("RAW DATA", href="/raw-data",     style={"color":MUTED,"margin":"0 12px","textDecoration":"none","fontFamily":FONT_HEAD,"fontSize":"0.85rem","letterSpacing":"2px"}),
    ], style={
        "position":"fixed","bottom":"0","left":"0","right":"0","zIndex":"1000",
        "background":"rgba(13,13,13,0.95)","backdropFilter":"blur(10px)",
        "borderTop":f"1px solid {BORDER}","padding":"12px","textAlign":"center",
    }),

    # Data not loaded warning
    html.Div([
        html.Div("⚠  Data not found. Please download the Lego Database from Kaggle and place sets.csv, themes.csv, colors.csv, inventories.csv in a 'legos/' folder. See script header for instructions.",
            style={"color":RED,"fontFamily":FONT_BODY,"fontSize":"0.85rem","textAlign":"center","padding":"8px","background":"rgba(227,0,11,0.1)","borderBottom":f"1px solid {RED}"})
    ] if not DATA_LOADED else []),
], style={"background": BG, "paddingBottom": "56px"})


# ─────────────────────────────────────────────
#  ROUTING CALLBACK
# ─────────────────────────────────────────────
@app.callback(Output("page-content", "children"), Input("url", "pathname"))
def display_page(pathname):
    routes = {
        "/":             layout_home,
        "/experience-1": layout_exp1,
        "/experience-2": layout_exp2,
        "/experience-3": layout_exp3,
        "/filters":      layout_filters,
        "/raw-data":     layout_raw,
    }
    fn = routes.get(pathname, layout_home)
    try:
        return fn()
    except Exception as e:
        import traceback
        return html.Div([
            html.H3("⚠ Page Error", style={"color": RED, "fontFamily": FONT_HEAD, "padding": "40px 40px 8px"}),
            html.Pre(traceback.format_exc(), style={
                "color": WHITE, "background": CARD, "padding": "20px 40px",
                "fontFamily": "monospace", "fontSize": "0.8rem",
                "whiteSpace": "pre-wrap", "margin": "0 40px", "borderRadius": "8px",
                "border": f"1px solid {BORDER}",
            }),
        ], style={"background": BG, "minHeight": "100vh"})


# ─────────────────────────────────────────────
#  FILTER PAGE CALLBACKS
# ─────────────────────────────────────────────
@app.callback(
    Output("filter-bar-chart",   "figure"),
    Output("filter-line-chart",  "figure"),
    Output("filter-theme-chart", "figure"),
    Input("apply-btn",      "n_clicks"),
    State("year-slider",    "value"),
    State("theme-dropdown", "value"),
    State("metric-radio",   "value"),
    prevent_initial_call=False,
)
def update_filters(n, year_range, selected_themes, metric):
    if not DATA_LOADED:
        empty = go.Figure()
        return empty, empty, empty

    y0, y1 = year_range
    df = sets_full[(sets_full["year"] >= y0) & (sets_full["year"] <= y1)].copy()
    if selected_themes:
        df = df[df["top_theme"].isin(selected_themes)]

    agg = df.groupby("year").agg(
        num_sets=("set_num","count"),
        avg_parts=("num_parts","mean"),
        total_parts=("num_parts","sum"),
    ).reset_index()

    labels = {"num_sets":"Number of Sets","avg_parts":"Avg Parts / Set","total_parts":"Total Parts"}
    m_label = labels[metric]

    # Bar chart — yearly
    fig_bar = px.bar(agg, x="year", y=metric, title=f"{m_label} Per Year",
                     color=metric, color_continuous_scale=["#1e1e1e", YELLOW])
    fig_bar.update_layout(**PLOT_TEMPLATE["layout"], height=300, showlegend=False)
    fig_bar.update_coloraxes(showscale=False)
    fig_bar.update_yaxes(title=m_label)

    # Line chart — cumulative
    agg["cumulative"] = agg["num_sets"].cumsum()
    fig_line = go.Figure()
    fig_line.add_trace(go.Scatter(
        x=agg["year"], y=agg["cumulative"], fill="tozeroy",
        mode="lines", line=dict(color=YELLOW, width=2.5),
        fillcolor="rgba(255,215,0,0.1)", name="Cumulative Sets",
    ))
    fig_line.update_layout(**PLOT_TEMPLATE["layout"], height=260,
                           title="Cumulative Sets Released", yaxis_title="Total Sets")

    # Theme breakdown pie
    theme_agg = df.groupby("top_theme").agg(
        num_sets=("set_num","count"),
        avg_parts=("num_parts","mean"),
        total_parts=("num_parts","sum"),
    ).reset_index().sort_values(metric, ascending=False).head(12)

    fig_theme = px.pie(theme_agg, names="top_theme", values=metric,
                       title=f"{m_label} by Theme — Top 12",
                       hole=0.45, color_discrete_sequence=px.colors.qualitative.Bold)
    fig_theme.update_layout(**PLOT_TEMPLATE["layout"], height=380)
    fig_theme.update_layout(legend=dict(orientation="h", y=-0.15, font=dict(size=10)))
    fig_theme.update_traces(textfont_color="white")

    return fig_bar, fig_line, fig_theme


# ─────────────────────────────────────────────
#  RAW DATA SEARCH CALLBACK
# ─────────────────────────────────────────────
@app.callback(
    Output("raw-table", "data"),
    Input("search-box", "value"),
    prevent_initial_call=False,
)
def search_raw(query):
    if not DATA_LOADED:
        return []
    df = sets_full[["set_num","name","year","top_theme","theme_name","num_parts"]].copy()
    df.columns = ["Set #","Name","Year","Top Theme","Sub-Theme","# Parts"]
    df = df.sort_values("Year", ascending=False)
    if query:
        mask = df.apply(lambda row: query.lower() in str(row).lower(), axis=1)
        df = df[mask]
    return df.to_dict("records")


# ─────────────────────────────────────────────
#  RUN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("\n🧱  LEGO Explorer Dashboard")
    print("   Open http://127.0.0.1:8050 in your browser\n")
    if not DATA_LOADED:
        print("⚠  WARNING: legos/ folder not found.")
        print("   Download the dataset from: https://www.kaggle.com/datasets/rtatman/lego-database")
        print("   Place sets.csv, themes.csv, colors.csv, inventories.csv into a 'legos/' folder next to this script.\n")
    app.run(debug=True)