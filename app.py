import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import nflreadpy as nfl
from sklearn.decomposition import PCA

st.set_page_config(page_title="Who's He Like? NFL WR Comps", page_icon="🏈", layout="wide")

# ---------------------------------------------------------------- settings
SEASONS = list(range(2016, 2026))  # Next Gen Stats tracking data starts in 2016
MIN_TARGETS = 50

BLOCKS = {
    "production": ["target_share", "air_yards_share", "yards_per_target",
                   "epa_per_target", "catch_rate", "td_rate"],
    "style": ["adot", "yac_per_rec", "avg_separation", "avg_cushion",
              "yac_above_expected", "racr"],
    "physical": ["height", "weight"],
    "context": ["team_pass_rate", "team_pass_epa", "team_target_competition"],
}

MODES = {
    "Play style": {"production": 1.0, "style": 1.5, "physical": 1.0, "context": 0.0},
    "Style + offense": {"production": 1.0, "style": 1.0, "physical": 0.5, "context": 1.5},
}
MODE_HELP = {
    "Play style": "Who plays like him? Ignores the quarterback and offense around him.",
    "Style + offense": "Who played like him in a similar offense? Team passing context counts too.",
}

LABELS = {
    "target_share": "Target share", "air_yards_share": "Air-yards share",
    "yards_per_target": "Yards per target", "epa_per_target": "EPA per target",
    "catch_rate": "Catch rate", "td_rate": "TD rate", "adot": "Avg. depth of target",
    "yac_per_rec": "YAC per catch", "avg_separation": "Separation",
    "avg_cushion": "Cushion", "yac_above_expected": "YAC above expected",
    "racr": "Air-yards conversion", "height": "Height", "weight": "Weight",
    "team_pass_rate": "Team pass rate", "team_pass_epa": "Team pass EPA",
    "team_target_competition": "Teammates' target share",
}
ALL_FEATS = [f for fs in BLOCKS.values() for f in fs]


# ---------------------------------------------------------------- data
def _pd(df):
    return df.to_pandas() if hasattr(df, "to_pandas") else df


@st.cache_data(show_spinner="Loading NFL data (the first load takes about 30 seconds)...")
def build_features():
    stats = _pd(nfl.load_player_stats(seasons=SEASONS, summary_level="reg"))
    wr = stats[(stats.position == "WR") & (stats.targets >= MIN_TARGETS)].copy()

    wr["yards_per_target"] = wr.receiving_yards / wr.targets
    wr["epa_per_target"] = wr.receiving_epa / wr.targets
    wr["catch_rate"] = wr.receptions / wr.targets
    wr["td_rate"] = wr.receiving_tds / wr.targets
    wr["adot"] = wr.receiving_air_yards / wr.targets
    wr["yac_per_rec"] = wr.receiving_yards_after_catch / wr.receptions.clip(lower=1)

    ngs = _pd(nfl.load_nextgen_stats(seasons=SEASONS, stat_type="receiving"))
    ngs = ngs[(ngs.week == 0) & (ngs.season_type == "REG")][
        ["season", "player_gsis_id", "avg_separation", "avg_cushion",
         "avg_yac_above_expectation"]
    ].rename(columns={"player_gsis_id": "player_id",
                      "avg_yac_above_expectation": "yac_above_expected"})
    wr = wr.merge(ngs, on=["season", "player_id"], how="left")

    ros = _pd(nfl.load_rosters(seasons=SEASONS))
    ros = (ros.dropna(subset=["gsis_id"])
              .sort_values("season")
              .drop_duplicates(["season", "gsis_id"], keep="last")
              [["season", "gsis_id", "height", "weight", "headshot_url"]]
              .rename(columns={"gsis_id": "player_id"}))
    wr = wr.drop(columns=["headshot_url"], errors="ignore")  # use the roster's version
    wr = wr.merge(ros, on=["season", "player_id"], how="left")

    team = _pd(nfl.load_team_stats(seasons=SEASONS, summary_level="reg"))
    team["team_pass_rate"] = team.attempts / (team.attempts + team.carries)
    team["team_pass_epa"] = team.passing_epa / team.attempts
    team = team[["season", "team", "team_pass_rate", "team_pass_epa"]]
    wr = wr.merge(team, left_on=["season", "recent_team"],
                  right_on=["season", "team"], how="left").drop(columns="team")

    tot = wr.groupby(["season", "recent_team"]).target_share.transform("sum")
    wr["team_target_competition"] = tot - wr.target_share

    keep = ["player_id", "player_display_name", "season", "recent_team",
            "targets", "headshot_url"] + ALL_FEATS
    return wr[keep].reset_index(drop=True)


@st.cache_data
def zscores(df):
    out = df.copy()
    g = out.groupby("season")[ALL_FEATS]
    out[ALL_FEATS] = (out[ALL_FEATS] - g.transform("mean")) / g.transform("std")
    out[ALL_FEATS] = out[ALL_FEATS].fillna(0.0)
    return out


# ---------------------------------------------------------------- engine
def feature_weights(mode):
    w = MODES[mode]
    feats, weights = [], []
    for block, fs in BLOCKS.items():
        for f in fs:
            feats.append(f)
            weights.append(np.sqrt(w[block] / len(fs)))
    return np.array(feats), np.array(weights)


def find_comps(df, z, name, season, mode, n, exclude_same_player):
    feats, weights = feature_weights(mode)
    X = z[feats].values * weights
    q_idx = z[(z.player_display_name == name) & (z.season == season)].index[0]
    qv = X[q_idx]
    dist = np.sqrt(((X - qv) ** 2).sum(axis=1))

    cand = pd.Series(dist, index=z.index).drop(q_idx)
    if exclude_same_player:
        same = z.index[z.player_display_name == name]
        cand = cand.drop([i for i in same if i in cand.index])
    median_dist = cand.median()
    top = cand.sort_values().head(n)

    active = weights > 0
    rows = []
    for idx, d in top.items():
        gap = np.abs(X[idx] - qv)
        gap[~active] = np.inf
        closest = [LABELS[f] for f in feats[np.argsort(gap)[:3]]]
        rows.append({
            "row": idx,
            "Photo": df.loc[idx, "headshot_url"] if pd.notna(df.loc[idx, "headshot_url"]) else None,
            "Player": df.loc[idx, "player_display_name"],
            "Season": int(df.loc[idx, "season"]),
            "Team": df.loc[idx, "recent_team"],
            "Match": float(np.clip(1 - d / median_dist, 0, 1) * 100),
            "Most alike on": ", ".join(closest),
            "Target share": df.loc[idx, "target_share"],
            "Avg. depth": df.loc[idx, "adot"],
            "Yds/target": df.loc[idx, "yards_per_target"],
            "Team pass rate": df.loc[idx, "team_pass_rate"],
        })
    return pd.DataFrame(rows), X, q_idx


# ---------------------------------------------------------------- charts
def profile_chart(z, q_idx, c_idx, mode, q_label, c_label):
    feats, weights = feature_weights(mode)
    keep = [f for f, w in zip(feats, weights) if w > 0]
    labels = [LABELS[f] for f in keep]
    fig = go.Figure()
    fig.add_bar(y=labels, x=z.loc[q_idx, keep].values.astype(float), orientation="h",
                name=q_label, marker_color="#1f77b4")
    fig.add_bar(y=labels, x=z.loc[c_idx, keep].values.astype(float), orientation="h",
                name=c_label, marker_color="#ff7f0e")
    fig.update_layout(barmode="group", height=520, margin=dict(l=0, r=0, t=30, b=0),
                      xaxis_title="Standard deviations above / below the league average that season",
                      yaxis=dict(autorange="reversed"),
                      legend=dict(orientation="h", y=1.08))
    return fig


def map_chart(df, X, q_idx, comp_rows):
    pts = PCA(n_components=2, random_state=0).fit_transform(X)
    hover = (df.player_display_name + " " + df.season.astype(str)
             + " (" + df.recent_team.astype(str) + ")")
    fig = go.Figure()
    fig.add_scatter(x=pts[:, 0], y=pts[:, 1], mode="markers", text=hover,
                    hoverinfo="text", name="All WR seasons",
                    marker=dict(size=6, color="lightgray"))
    fig.add_scatter(x=pts[comp_rows, 0], y=pts[comp_rows, 1], mode="markers",
                    text=hover.loc[comp_rows], hoverinfo="text", name="Comps",
                    marker=dict(size=11, color="#ff7f0e"))
    fig.add_scatter(x=[pts[q_idx, 0]], y=[pts[q_idx, 1]], mode="markers",
                    text=[hover.loc[q_idx]], hoverinfo="text", name="Selected",
                    marker=dict(size=15, color="#1f77b4", line=dict(width=2, color="white")))
    fig.update_layout(height=520, margin=dict(l=0, r=0, t=30, b=0),
                      xaxis_title="Profile dimension 1", yaxis_title="Profile dimension 2",
                      legend=dict(orientation="h", y=1.08))
    return fig


# ---------------------------------------------------------------- page
DEFAULT_PLAYER, DEFAULT_SEASON = "Justin Jefferson", 2022

st.title("🏈 Who's He Like?")
st.caption("Pick an NFL wide receiver season (2016-2025) and find the most similar "
           "receiver seasons, with an explanation of why they match.")

df = build_features()
z = zscores(df)
names = sorted(df.player_display_name.unique())
qp = st.query_params

# Start from the link's settings (if any), otherwise from the defaults
if "player" not in st.session_state:
    st.session_state["player"] = qp.get("player", DEFAULT_PLAYER)
if st.session_state["player"] not in names:
    st.session_state["player"] = DEFAULT_PLAYER
if "mode" not in st.session_state:
    st.session_state["mode"] = qp.get("mode", list(MODES)[0])
if st.session_state["mode"] not in MODES:
    st.session_state["mode"] = list(MODES)[0]

with st.sidebar:
    st.header("Settings")
    mode = st.radio("What counts as similar?", list(MODES), key="mode",
                    help="Changes how much team context matters.")
    st.caption(MODE_HELP[mode])
    n = st.slider("Number of comps", 5, 20, 10, key="n")
    exclude_same = st.checkbox("Hide the player's own other seasons", value=True,
                               key="exclude_same")
    st.divider()
    st.caption("The page address always holds a link to exactly what you are "
               "looking at, so you can copy it and share it.")
    st.markdown("[View the code on GitHub](https://github.com/therocket1308/wr-comps)")

c1, c2 = st.columns([2, 1])
name = c1.selectbox("Player", names, key="player")
player_seasons = sorted((int(s) for s in df[df.player_display_name == name].season.unique()),
                        reverse=True)
if "season" not in st.session_state:
    try:
        st.session_state["season"] = int(qp.get("season", DEFAULT_SEASON))
    except ValueError:
        st.session_state["season"] = DEFAULT_SEASON
if st.session_state["season"] not in player_seasons:
    st.session_state["season"] = player_seasons[0]
season = c2.selectbox("Season", player_seasons, key="season")

comp_table, X, q_idx = find_comps(df, z, name, season, mode, n, exclude_same)
q = df.loc[q_idx]

# ---- selected player header
h_img, h_info = st.columns([1, 6])
if pd.notna(q.headshot_url):
    h_img.image(q.headshot_url, width=110)
with h_info:
    st.subheader(f"{name}, {season} ({q.recent_team})")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Targets", int(q.targets))
    m2.metric("Target share", f"{q.target_share:.1%}")
    m3.metric("Avg. depth of target", f"{q.adot:.1f} yds")
    m4.metric("Yards per target", f"{q.yards_per_target:.1f}")
    m5.metric("Height / weight", f"{int(q.height)} in / {int(q.weight)} lb"
              if pd.notna(q.height) and pd.notna(q.weight) else "n/a")

# ---- comps table
st.markdown("### Most similar receiver seasons")
table = comp_table.drop(columns="row").copy()
table["Target share"] = table["Target share"] * 100
table["Team pass rate"] = table["Team pass rate"] * 100
st.dataframe(
    table,
    hide_index=True,
    width="stretch",
    column_config={
        "Photo": st.column_config.ImageColumn("", width="small"),
        "Match": st.column_config.ProgressColumn("Match", min_value=0, max_value=100,
                                                 format="%d%%"),
        "Target share": st.column_config.NumberColumn("Target share", format="%.1f%%"),
        "Avg. depth": st.column_config.NumberColumn("Avg. depth", format="%.1f yds"),
        "Yds/target": st.column_config.NumberColumn("Yds/target", format="%.1f"),
        "Team pass rate": st.column_config.NumberColumn("Team pass rate", format="%.0f%%"),
        "Season": st.column_config.NumberColumn("Season", format="%d"),
    },
)
st.caption("Match = how close the comp is, compared with how far the typical "
           "receiver is (100% = identical, 0% = no closer than average). "
           "Team pass rate shows the offense each comp played in.")

csv = table.drop(columns="Photo").round(3).to_csv(index=False).encode("utf-8")
st.download_button("Download these comps (CSV)", csv,
                   file_name=f"{name.replace(' ', '_')}_{season}_comps.csv",
                   mime="text/csv")

# ---- charts
tab1, tab2 = st.tabs(["Why they match", "Map of all receivers"])
with tab1:
    options = [f"{r.Player} {r.Season}" for r in comp_table.itertuples()]
    pick = st.selectbox("Compare with", options)
    c_row = comp_table.iloc[options.index(pick)]["row"]
    st.plotly_chart(profile_chart(z, q_idx, c_row, mode, f"{name} {season}", pick),
                    width="stretch")
    st.caption("Bars that point the same way and have similar length are where the "
               "two receivers look alike.")
with tab2:
    st.plotly_chart(map_chart(df, X, q_idx, comp_table["row"].tolist()),
                    width="stretch")
    st.caption("Each dot is one receiver season, flattened to two dimensions "
               "(PCA). Nearby dots have similar profiles. The map is a rough "
               "summary, so use the table for the exact ranking.")

with st.expander("How it works, and how well it predicts"):
    st.markdown("""
**Data:** nflverse (via `nflreadpy`): player stats, Next Gen Stats tracking data, rosters,
and team stats, for 2016-2025. Only receivers with 50+ targets in a season are included.

**Features:** four blocks. *Production* (target share, air-yards share, yards and EPA per
target, catch and TD rate), *style* (depth of target, YAC, separation, cushion, YAC above
expected), *physical* (height, weight), and *context* (team pass rate, passing EPA,
teammates' target share). Everything is a rate or share, not a total.

**Method:** each feature is standardized *within its season*, so a big year in a low-passing
era is judged against its own era. Features are weighted by block, then comps are the
nearest neighbors by Euclidean distance. The "most alike on" column lists the three
features where the two seasons are closest.

**Validation:** I tested whether comps can predict a receiver's *next-season* target share
and yards per target, comparing against two baselines (repeat this season, and a
regression-to-the-mean line). Comps beat "repeat" slightly but did **not** beat
regression to the mean, and blending them in did not help. So this tool is best
used to **describe and compare** players, not to forecast them.

**Limitations:** team context is simple (no quarterback adjustment), players traded
mid-season appear under their last team, and small samples make some rates noisy.
""")

st.caption("Built with Python, pandas, scikit-learn, Plotly, and Streamlit. "
           "Data: nflverse. Headshots: NFL, via nflverse.")

# ---- remember this view in the page address so it can be shared
st.query_params["player"] = name
st.query_params["season"] = str(season)
st.query_params["mode"] = mode
