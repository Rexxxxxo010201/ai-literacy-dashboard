import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


COLORS = {
    "none": "#b2bec3",
    "basic": "#fdcb6e",
    "intermediate": "#00cec9",
    "advanced": "#6c5ce7",
    "no_change": "#636e72",
    "positive": "#00b894",
    "negative": "#d63031",
    "mixed": "#e17055",
    "neutral": "#b2bec3",
    "domestic": "#74b9ff",
    "international": "#a29bfe",
    "unknown": "#636e72",
    "personal_only": "#fd79a8",
    "professional_only": "#fdcb6e",
    "both": "#55efc4",
    "true": "#00b894",
    "false": "#d63031",
}

st.set_page_config(
    page_title="AI Literacy Dashboard",
    layout="wide",
    page_icon="🎓",
)

st.markdown("""
<style>
span[data-baseweb="tag"] {
    background-color: #2d3436 !important;
    border: 1px solid #636e72 !important;
    color: #dfe6e9 !important;
}
</style>
""", unsafe_allow_html=True)


def load_json_as_df(path: Path, label: str) -> pd.DataFrame:
    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        if isinstance(data, list):
            return pd.DataFrame(data)
        st.error(f"{label} did not contain a JSON array: {path}")
        return pd.DataFrame()
    except FileNotFoundError:
        st.error(f"{label} not found: {path}")
        return pd.DataFrame()
    except json.JSONDecodeError as exc:
        st.error(f"Could not parse {label}: {exc}")
        return pd.DataFrame()
    except Exception as exc:
        st.error(f"Unexpected error loading {label}: {exc}")
        return pd.DataFrame()


def load_json_as_dict(path: Path, label: str) -> dict:
    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        if isinstance(data, dict):
            return data
        st.error(f"{label} did not contain a JSON object: {path}")
        return {}
    except FileNotFoundError:
        st.error(f"{label} not found: {path}")
        return {}
    except json.JSONDecodeError as exc:
        st.error(f"Could not parse {label}: {exc}")
        return {}
    except Exception as exc:
        st.error(f"Unexpected error loading {label}: {exc}")
        return {}


def hex_to_rgba(hex_color: str, opacity: float) -> str:
    cleaned = hex_color.lstrip("#")
    if len(cleaned) != 6:
        return f"rgba(99,110,114,{opacity})"
    red = int(cleaned[0:2], 16)
    green = int(cleaned[2:4], 16)
    blue = int(cleaned[4:6], 16)
    return f"rgba({red},{green},{blue},{opacity})"


def get_first_coded_theme_value(student: pd.Series, field_name: str) -> str:
    themes = student.get("themes", {})
    if not isinstance(themes, dict):
        return "unknown"

    items = themes.get(field_name, [])
    if not isinstance(items, list) or not items:
        return "unknown"

    first_item = items[0]
    if not isinstance(first_item, dict):
        return "unknown"

    coded_value = str(first_item.get("coded", "")).strip()
    return coded_value or "unknown"


def get_group(theme_type: str, coded: str) -> str:
    try:
        details = theme_groups.get(theme_type, {}).get(coded, {})
        group = str(details.get("group", "")).strip()
        return group or coded.replace("_", " ").title()
    except Exception:
        return coded.replace("_", " ").title()


def get_group_details(theme_type: str) -> dict[str, list[dict[str, str]]]:
    result: dict[str, list[dict[str, str]]] = {}
    try:
        for coded, details in theme_groups.get(theme_type, {}).items():
            group = str(details.get("group", "")).strip() or coded.replace("_", " ").title()
            reasoning = str(details.get("reasoning", "")).strip()
            result.setdefault(group, []).append({"coded": coded, "reasoning": reasoning})
    except Exception:
        pass
    return result


def build_palette(colors: list[str], count: int) -> list[str]:
    if count <= 0:
        return []
    return [colors[index % len(colors)] for index in range(count)]


def build_level_offsets(student_ids: list[str], center: float) -> dict[str, float]:
    if not student_ids:
        return {}
    if len(student_ids) == 1:
        return {student_ids[0]: center}

    step = 0.1
    midpoint = (len(student_ids) - 1) / 2
    return {
        student_id: center + ((index - midpoint) * step)
        for index, student_id in enumerate(student_ids)
    }


project_root = Path(__file__).resolve().parent
data_path = project_root / "data" / "extracted" / "data.json"
quotes_path = project_root / "data" / "extracted" / "quotes.json"
theme_groups_path = project_root / "data" / "extracted" / "theme_groups.json"
tool_tasks_path = project_root / "data" / "extracted" / "tool_tasks.json"
quote_theme_groups_path = project_root / "data" / "extracted" / "quote_theme_groups.json"

df = load_json_as_df(data_path, "Student data")
quotes_df = load_json_as_df(quotes_path, "Quotes data")
theme_groups = load_json_as_dict(theme_groups_path, "Theme groups")
quote_theme_groups = load_json_as_dict(quote_theme_groups_path, "Quote theme groups")

try:
    tool_tasks_data: dict | None = json.loads(tool_tasks_path.read_text(encoding="utf-8"))
except FileNotFoundError:
    tool_tasks_data = None
except Exception:
    tool_tasks_data = None

if df.empty or quotes_df.empty:
    st.warning("One or more extracted datasets are empty. Run the extraction pipeline before exploring the dashboard.")

st.title("AI Literacy Research Dashboard")
st.caption("Empowering Students: Building AI Literacy through Generative AI Tools - UTS 32557")

st.sidebar.title("Filters")

background_options = ["domestic", "international", "unknown"]
sentiment_options = ["positive", "negative", "mixed", "neutral"]

selected_backgrounds = st.sidebar.multiselect(
    "Student Background",
    options=background_options,
    default=background_options,
)

selected_sentiments = st.sidebar.multiselect(
    "Overall Sentiment",
    options=sentiment_options,
    default=sentiment_options,
)

filtered_df = df.copy()

if "student_background" in filtered_df.columns:
    filtered_df = filtered_df[filtered_df["student_background"].isin(selected_backgrounds)]
else:
    filtered_df = filtered_df.iloc[0:0] if not filtered_df.empty else filtered_df

if "overall_sentiment" in filtered_df.columns:
    filtered_df = filtered_df[filtered_df["overall_sentiment"].isin(selected_sentiments)]
else:
    filtered_df = filtered_df.iloc[0:0] if not filtered_df.empty else filtered_df

if len(filtered_df) == 0:
    st.sidebar.error("Students selected: 0")
else:
    st.sidebar.metric("Students selected", len(filtered_df))

if len(filtered_df) == 0:
    st.warning(
        "No students match the selected filters. "
        "Try adjusting the Student Background or "
        "Overall Sentiment filters."
    )
    st.stop()

tab_labels = [
    "Sankey Diagrams",
    "Literacy Journey",
    "Student Profiles",
    "Tool & Task Map",
    "Themes & Insights",
    "Quote Explorer",
]

tabs = st.tabs(tab_labels)

for tab, label in zip(tabs, tab_labels):
    with tab:
        st.subheader(label)

        if label == "Sankey Diagrams":
            st.markdown("""
<div style="background:rgba(255,255,255,0.05);border-radius:8px;padding:16px;margin-bottom:16px;text-align:center">
<span style="color:#74b9ff;font-size:1.1em;font-weight:600">Student</span>
<span style="color:#636e72;font-size:1.3em;margin:0 12px">→</span>
<span style="color:#e17055;font-size:1.1em;font-weight:600">Overall Sentiment</span>
<span style="color:#636e72;font-size:1.3em;margin:0 12px">→</span>
<span style="color:#00b894;font-size:1.1em;font-weight:600">Preferred Tool</span>
<p style="color:#b2bec3;font-size:0.85em;margin:8px 0 0 0">
How each student's experience of AI in the course connected to their tool preference
</p>
</div>
""", unsafe_allow_html=True)

            sankey_df = filtered_df.copy()

            def _hex_to_rgba(hex_color: str, opacity: float) -> str:
                h = hex_color.lstrip("#")
                r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
                return f"rgba({r},{g},{b},{opacity})"

            student_palette = [
                "#74b9ff", "#a29bfe", "#fd79a8", "#fdcb6e",
                "#55efc4", "#00cec9", "#e17055", "#6c5ce7",
                "#00b894", "#d63031", "#0984e3", "#e84393",
                "#81ecec", "#fab1a0", "#dfe6e9",
            ]
            sentiment_color_map = {
                "Positive": "#00b894",
                "Mixed":    "#e17055",
                "Negative": "#d63031",
                "Neutral":  "#b2bec3",
            }
            tool_color_map = {
                "ChatGPT":      "#74b9ff",
                "Copilot":      "#a29bfe",
                "No Preference": "#636e72",
            }
            sentiment_raw_map = {
                "positive": "Positive",
                "mixed":    "Mixed",
                "negative": "Negative",
                "neutral":  "Neutral",
            }

            def _tool_label(raw: str) -> str:
                raw = raw.strip()
                if raw in ("ChatGPT_free", "ChatGPT_plus"):
                    return "ChatGPT"
                if raw == "Copilot":
                    return "Copilot"
                return "No Preference"

            sorted_students = sorted(
                sankey_df["student_id"].astype(str).str.strip().unique(),
                key=lambda x: int(x.replace("S", "")) if x.replace("S", "").isdigit() else 999,
            )
            student_color_map = {
                sid: student_palette[i % len(student_palette)]
                for i, sid in enumerate(sorted_students)
            }

            stage1_nodes = list(sorted_students)
            stage2_nodes = list(sentiment_color_map.keys())
            stage3_nodes = list(tool_color_map.keys())

            seen_nodes: set[str] = set()
            node_labels: list[str] = []
            for stage in [stage1_nodes, stage2_nodes, stage3_nodes]:
                for lbl in stage:
                    if lbl not in seen_nodes:
                        node_labels.append(lbl)
                        seen_nodes.add(lbl)

            node_index = {lbl: i for i, lbl in enumerate(node_labels)}
            full_color_map = {**student_color_map, **sentiment_color_map, **tool_color_map}
            node_colors = [full_color_map.get(lbl, "#636e72") for lbl in node_labels]

            from collections import Counter as _Counter
            sent_tool_counts: dict[tuple[str, str], int] = _Counter()

            src_indices, tgt_indices, values, link_colors = [], [], [], []

            for _, row in sankey_df.iterrows():
                sid = str(row.get("student_id", "")).strip()
                sent_lbl = sentiment_raw_map.get(str(row.get("overall_sentiment", "")).strip(), "Neutral")
                tool_lbl = _tool_label(str(row.get("preferred_tool", "")))

                if sid in node_index and sent_lbl in node_index:
                    src_indices.append(node_index[sid])
                    tgt_indices.append(node_index[sent_lbl])
                    values.append(1)
                    link_colors.append(_hex_to_rgba(student_color_map.get(sid, "#636e72"), 0.3))

                sent_tool_counts[(sent_lbl, tool_lbl)] += 1

            for (sent_lbl, tool_lbl), count in sent_tool_counts.items():
                if sent_lbl in node_index and tool_lbl in node_index:
                    src_indices.append(node_index[sent_lbl])
                    tgt_indices.append(node_index[tool_lbl])
                    values.append(count)
                    link_colors.append(_hex_to_rgba(sentiment_color_map.get(sent_lbl, "#636e72"), 0.3))

            sankey_fig = go.Figure(go.Sankey(
                node=dict(pad=15, thickness=15, label=node_labels, color=node_colors),
                link=dict(source=src_indices, target=tgt_indices, value=values, color=link_colors),
            ))
            sankey_fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font={"color": "white", "size": 12},
                height=700,
            )
            st.plotly_chart(sankey_fig, use_container_width=True)
            st.caption(
                "Each student flows through their overall sentiment toward AI to their preferred tool. "
                "Wider flows show shared patterns."
            )

            sc1, sc2, sc3 = st.columns(3)
            sc1.metric("Positive Sentiment", int((sankey_df["overall_sentiment"] == "positive").sum()))
            sc2.metric(
                "Preferred ChatGPT",
                int(sankey_df["preferred_tool"].isin(["ChatGPT_free", "ChatGPT_plus"]).sum()),
            )
            sc3.metric("Preferred Copilot", int((sankey_df["preferred_tool"] == "Copilot").sum()))

            chatgpt_positive  = sent_tool_counts[("Positive", "ChatGPT")]
            copilot_positive  = sent_tool_counts[("Positive", "Copilot")]
            chatgpt_mixed     = sent_tool_counts[("Mixed", "ChatGPT")]
            copilot_mixed     = sent_tool_counts[("Mixed", "Copilot")]
            no_pref_mixed     = sent_tool_counts[("Mixed", "No Preference")]

            st.info(
                f"Among students with positive sentiment, {chatgpt_positive} preferred ChatGPT and "
                f"{copilot_positive} preferred Copilot. "
                f"Among mixed sentiment students, most ({no_pref_mixed}) had no clear tool preference "
                f"— suggesting uncertainty about AI experience correlates with uncertainty about tool choice."
            )
        elif label == "Literacy Journey":
            journey_df = filtered_df.copy()
            required_columns = {
                "student_id",
                "literacy_start",
                "literacy_end",
                "literacy_start_reasoning",
                "literacy_end_reasoning",
            }

            if journey_df.empty or not required_columns.issubset(journey_df.columns):
                st.info("Visualisations coming soon")
            else:
                level_map = {"none": 0, "basic": 1, "intermediate": 2, "advanced": 3, "no_change": None}
                journey_df = journey_df.dropna(subset=["student_id", "literacy_start", "literacy_end"]).copy()
                journey_df["student_id"] = journey_df["student_id"].astype(str).str.strip()
                journey_df["literacy_start"] = journey_df["literacy_start"].astype(str).str.strip()
                journey_df["literacy_end"] = journey_df["literacy_end"].astype(str).str.strip()
                journey_df["start_num"] = journey_df["literacy_start"].map(level_map)
                journey_df["end_num"] = journey_df["literacy_end"].map(level_map)
                journey_df.loc[journey_df["literacy_end"] == "no_change", "end_num"] = journey_df.loc[
                    journey_df["literacy_end"] == "no_change", "start_num"
                ]
                journey_df = journey_df.dropna(subset=["start_num", "end_num"]).copy()

                if journey_df.empty:
                    st.info("Visualisations coming soon")
                else:
                    fig = go.Figure()

                    def student_sort_key(student_id: str) -> tuple[int, str]:
                        digits = "".join(character for character in student_id if character.isdigit())
                        return (int(digits), student_id) if digits else (999, student_id)

                    journey_df = journey_df.sort_values(
                        by="student_id",
                        key=lambda series: series.map(lambda value: student_sort_key(str(value))),
                    )

                    start_offsets: dict[str, float] = {}
                    end_offsets: dict[str, float] = {}
                    for level in [0, 1, 2, 3]:
                        start_students = journey_df.loc[
                            journey_df["start_num"] == level, "student_id"
                        ].tolist()
                        end_students = journey_df.loc[
                            journey_df["end_num"] == level, "student_id"
                        ].tolist()
                        start_offsets.update(build_level_offsets(start_students, float(level)))
                        end_offsets.update(build_level_offsets(end_students, float(level)))

                    fig.add_trace(
                        go.Scatter(
                            x=[None],
                            y=[None],
                            mode="lines",
                            line={"color": "#00b894", "width": 3},
                            name="Improved",
                            hoverinfo="skip",
                        )
                    )
                    fig.add_trace(
                        go.Scatter(
                            x=[None],
                            y=[None],
                            mode="lines",
                            line={"color": "#636e72", "width": 3},
                            name="No Change",
                            hoverinfo="skip",
                        )
                    )
                    fig.add_trace(
                        go.Scatter(
                            x=[None],
                            y=[None],
                            mode="lines",
                            line={"color": "#d63031", "width": 3},
                            name="Regressed",
                            hoverinfo="skip",
                        )
                    )

                    for _, row in journey_df.iterrows():
                        start_num = float(row["start_num"])
                        end_num = float(row["end_num"])
                        student_id = row["student_id"]
                        start_y = start_offsets.get(student_id, start_num)
                        end_y = end_offsets.get(student_id, end_num)

                        if end_num > start_num:
                            line_color = "#00b894"
                            legend_group = "Improved"
                        elif end_num < start_num:
                            line_color = "#d63031"
                            legend_group = "Regressed"
                        else:
                            line_color = "#636e72"
                            legend_group = "No Change"

                        fig.add_trace(
                            go.Scatter(
                                x=[0, 1],
                                y=[start_y, end_y],
                                mode="lines+markers+text",
                                line={"color": line_color, "width": 3},
                                marker={"color": line_color, "size": 10},
                                text=[student_id, student_id],
                                textposition=["middle left", "middle right"],
                                textfont={"size": 10},
                                legendgroup=legend_group,
                                hovertemplate=(
                                    f"{student_id}<br>"
                                    f"Start: {row['literacy_start']}<br>"
                                    f"End: {row['literacy_end']}<br>"
                                    f"Sentiment: {row.get('overall_sentiment', 'unknown')}<extra></extra>"
                                ),
                                showlegend=False,
                            )
                        )

                    fig.update_layout(
                        title="Individual Student Literacy Progression",
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font={"color": "white"},
                        height=600,
                        xaxis={
                            "tickmode": "array",
                            "tickvals": [0, 1],
                            "ticktext": ["Start of Course", "End of Course"],
                            "range": [-0.1, 1.1],
                            "showgrid": False,
                            "zeroline": False,
                        },
                        yaxis={
                            "tickmode": "array",
                            "tickvals": [0, 1, 2, 3],
                            "ticktext": ["None", "Basic", "Intermediate", "Advanced"],
                            "showgrid": True,
                            "gridcolor": "rgba(255,255,255,0.15)",
                            "zeroline": False,
                            "range": [-0.25, 3.25],
                        },
                    )

                    st.plotly_chart(fig, use_container_width=True)

                    started_basic_or_below = int(journey_df["literacy_start"].isin(["none", "basic"]).sum())
                    reached_advanced = int((journey_df["literacy_end"] == "advanced").sum())
                    no_change_count = int((journey_df["literacy_end"] == "no_change").sum())
                    average_gain = round((journey_df["end_num"] - journey_df["start_num"]).mean(), 1)

                    metric_cols = st.columns(4)
                    metric_cols[0].metric("Started Basic or Below", started_basic_or_below)
                    metric_cols[1].metric("Reached Advanced", reached_advanced)
                    metric_cols[2].metric("No Change", no_change_count)
                    metric_cols[3].metric("Average Gain", f"+{average_gain:.1f} levels")

                    with st.expander("View Literacy Coding Reasoning"):
                        reasoning_columns = [
                            "student_id",
                            "literacy_start",
                            "literacy_end",
                            "literacy_start_reasoning",
                            "literacy_end_reasoning",
                        ]
                        reasoning_df = journey_df[reasoning_columns].copy()
                        reasoning_df = reasoning_df.set_index("student_id")
                        st.dataframe(
                            reasoning_df,
                            use_container_width=True,
                        )
        elif label == "Student Profiles":
            profiles_df = filtered_df.copy()

            if profiles_df.empty:
                st.info("Visualisations coming soon")
            else:
                left_col, right_col = st.columns(2)

                with left_col:
                    background_counts = profiles_df["student_background"].value_counts(dropna=False)
                    background_counts = background_counts.reindex(["international", "unknown"]).dropna()
                    background_labels = [
                        "Background Not Disclosed" if label == "unknown" else label
                        for label in background_counts.index.tolist()
                    ]
                    background_values = background_counts.values.tolist()
                    background_color_map = {
                        "international": "#a29bfe",
                        "Background Not Disclosed": "#636e72",
                    }
                    background_colors = [
                        background_color_map.get(label, "#636e72")
                        for label in background_labels
                    ]

                    background_fig = go.Figure(
                        data=[
                            go.Pie(
                                labels=background_labels,
                                values=background_values,
                                hole=0.5,
                                marker={"colors": background_colors},
                                textinfo="percent+label",
                            )
                        ]
                    )
                    background_fig.update_layout(
                        title="Student Background",
                        paper_bgcolor="rgba(0,0,0,0)",
                        font={"color": "white"},
                        height=350,
                        margin=dict(l=80, r=80, t=60, b=40),
                        annotations=[
                            {
                                "text": f"N={len(profiles_df)}",
                                "showarrow": False,
                                "font": {"size": 18, "color": "white"},
                            }
                        ],
                    )
                    st.plotly_chart(background_fig, use_container_width=True)
                    st.caption(
                        "6 students did not disclose background signals in their interview. 0 students explicitly identified as domestic."
                    )

                with right_col:
                    sentiment_counts = profiles_df["overall_sentiment"].value_counts().sort_values(ascending=False)
                    sentiment_labels = sentiment_counts.index.tolist()
                    sentiment_values = sentiment_counts.values.tolist()
                    sentiment_colors = [COLORS.get(label, "#636e72") for label in sentiment_labels]

                    sentiment_fig = go.Figure(
                        data=[
                            go.Bar(
                                x=sentiment_values,
                                y=sentiment_labels,
                                orientation="h",
                                marker={"color": sentiment_colors},
                                text=sentiment_values,
                                textposition="outside",
                                showlegend=False,
                            )
                        ]
                    )
                    sentiment_fig.update_layout(
                        title="Overall Sentiment Distribution",
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font={"color": "white"},
                        height=350,
                        showlegend=False,
                        xaxis={"title": "Number of Students"},
                        yaxis={"autorange": "reversed"},
                    )
                    st.plotly_chart(sentiment_fig, use_container_width=True)

                prior_context_counts = profiles_df["prior_ai_context"].value_counts(dropna=False)
                prior_context_label_map = {
                    "personal_only": "Personal Use Only",
                    "professional_only": "Professional Use Only",
                    "both": "Both Personal & Professional",
                    "none": "No Prior Experience",
                }
                prior_context_labels = [
                    prior_context_label_map.get(label, label)
                    for label in prior_context_counts.index.tolist()
                ]
                prior_context_values = prior_context_counts.values.tolist()
                prior_context_color_map = {
                    "No Prior Experience": "#b2bec3",
                    "Personal Use Only": "#fd79a8",
                    "Professional Use Only": "#fdcb6e",
                    "Both Personal & Professional": "#55efc4",
                }
                prior_context_colors = [
                    prior_context_color_map.get(label, "#636e72")
                    for label in prior_context_labels
                ]

                prior_context_fig = go.Figure(
                    data=[
                        go.Bar(
                            x=prior_context_values,
                            y=prior_context_labels,
                            orientation="h",
                            marker={"color": prior_context_colors},
                            text=prior_context_values,
                            textposition="outside",
                        )
                    ]
                )
                prior_context_fig.update_layout(
                    title="Prior AI Experience Before the Course",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font={"color": "white"},
                    height=300,
                    yaxis={"autorange": "reversed"},
                )
                st.plotly_chart(prior_context_fig, use_container_width=True)

                st.subheader("Key Behavioural Indicators")

                total_filtered = len(profiles_df)
                flag_counts = {
                    "Credited Tutor for Learning": int((profiles_df["tutor_role"] == "positively_credited").sum()),
                    "Mentioned Human in the Loop": int((profiles_df["human_in_loop_mentioned"] == True).sum()),
                    "Mentioned Prompt Engineering": int((profiles_df["prompt_engineering_mentioned"] == True).sum()),
                    "Found Template Helpful": int((profiles_df["template_helpful"] == "yes").sum()),
                    "Noticed Cultural Shift": int((profiles_df["cultural_shift_mentioned"] == True).sum()),
                    "Deliberately Avoided AI": int((profiles_df["avoided_ai_in_course"] == True).sum()),
                    "Verified Across Multiple Tools": int((profiles_df["cross_tool_verification"] == True).sum()),
                    "Concerned AI Replaces Thinking": int((profiles_df["ai_replaces_thinking_concern"] == True).sum()),
                    "Used AI for Language Support": int((profiles_df["language_support_user"] == True).sum()),
                }

                behaviour_df = (
                    pd.DataFrame(
                        {
                            "label": list(flag_counts.keys()),
                            "count": list(flag_counts.values()),
                        }
                    )
                    .sort_values("count", ascending=False)
                    .reset_index(drop=True)
                )
                behaviour_df["text"] = behaviour_df["count"].apply(
                    lambda count: f"{count} ({round((count / total_filtered) * 100) if total_filtered else 0}%)"
                )

                behaviour_fig = go.Figure(
                    data=[
                        go.Bar(
                            x=behaviour_df["count"],
                            y=behaviour_df["label"],
                            orientation="h",
                            marker={"color": "#0984e3"},
                            text=behaviour_df["text"],
                            textposition="auto",
                        )
                    ]
                )
                behaviour_fig.update_layout(
                    title="How Many Students Mentioned Each Behaviour",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font={"color": "white"},
                    height=450,
                    margin=dict(l=200, r=120, t=60, b=40),
                    yaxis={"autorange": "reversed"},
                )
                st.plotly_chart(behaviour_fig, use_container_width=True)

                total_students = len(profiles_df)
                level_map = {"none": 0, "basic": 1, "intermediate": 2, "advanced": 3, "no_change": None}
                metrics_df = profiles_df.copy()
                metrics_df["start_num"] = metrics_df["literacy_start"].map(level_map)
                metrics_df["end_num"] = metrics_df["literacy_end"].map(level_map)
                metrics_df.loc[metrics_df["literacy_end"] == "no_change", "end_num"] = metrics_df.loc[
                    metrics_df["literacy_end"] == "no_change", "start_num"
                ]

                improved_ai_literacy = int(
                    (
                        (metrics_df["literacy_end"] != metrics_df["literacy_start"])
                        & (metrics_df["literacy_end"] != "no_change")
                    ).sum()
                )
                reached_advanced = int((metrics_df["literacy_end"] == "advanced").sum())
                human_in_loop_mentioned = int((metrics_df["human_in_loop_mentioned"] == True).sum())
                cultural_shift_mentioned = int((metrics_df["cultural_shift_mentioned"] == True).sum())

                st.subheader("Key Research Metrics")

                st.subheader("Impact")
                impact_cols = st.columns(4)
                impact_cols[0].metric(
                    "Students Who Improved",
                    improved_ai_literacy,
                    help=f"Out of {total_students} students",
                )
                impact_cols[1].metric(
                    "Reached Advanced Level",
                    reached_advanced,
                    help=f"Out of {total_students} students",
                )
                impact_cols[2].metric(
                    "Human in Loop Mentioned",
                    human_in_loop_mentioned,
                    help=f"Out of {total_students} students",
                )
                impact_cols[3].metric(
                    "Noticed Cultural Shift",
                    cultural_shift_mentioned,
                    help=f"Out of {total_students} students",
                )

                st.subheader("Engagement & Support")
                support_cols = st.columns(4)
                support_cols[0].metric(
                    "Credited Tutor",
                    int((metrics_df["tutor_role"] == "positively_credited").sum()),
                    help=f"Out of {total_students} students",
                )
                support_cols[1].metric(
                    "Found Template Helpful",
                    int((metrics_df["template_helpful"] == "yes").sum()),
                    help=f"Out of {total_students} students",
                )
                support_cols[2].metric(
                    "Mentioned Prompt Engineering",
                    int((metrics_df["prompt_engineering_mentioned"] == True).sum()),
                    help=f"Out of {total_students} students",
                )
                support_cols[3].metric(
                    "Deliberately Avoided AI",
                    int((metrics_df["avoided_ai_in_course"] == True).sum()),
                    help=f"Out of {total_students} students",
                )

                st.subheader("Student Context")
                context_cols = st.columns(4)
                context_cols[0].metric(
                    "International Students",
                    int((metrics_df["student_background"] == "international").sum()),
                    help=f"Out of {total_students} students",
                )
                context_cols[1].metric(
                    "Prior Personal AI Use",
                    int(metrics_df["prior_ai_context"].isin(["personal_only", "both"]).sum()),
                    help=f"Out of {total_students} students",
                )
                context_cols[2].metric(
                    "Used AI for Language Support",
                    int((metrics_df["language_support_user"] == True).sum()),
                    help=f"Out of {total_students} students",
                )
                context_cols[3].metric(
                    "Concerned AI Replaces Thinking",
                    int((metrics_df["ai_replaces_thinking_concern"] == True).sum()),
                    help=f"Out of {total_students} students",
                )
        elif label == "Tool & Task Map":
            tt_tab_df = filtered_df.copy()

            import os as _os
            _tt_path = _os.path.join(
                _os.path.dirname(_os.path.abspath(__file__)),
                "data", "extracted", "tool_tasks.json"
            )
            print(f"Looking for tool_tasks at: {_tt_path}")
            print(f"File exists: {_os.path.exists(_tt_path)}")
            if _os.path.exists(_tt_path):
                with open(_tt_path) as _f:
                    tool_tasks: dict = json.load(_f)
                print(f"Loaded tool_tasks for {len(tool_tasks)} students")
            else:
                tool_tasks: dict = {}
                print("tool_tasks.json NOT FOUND")

            TOOL_COLORS = {
                "Copilot": "#a29bfe",
                "ChatGPT": "#74b9ff",
                "ChatGPT (Free)": "#74b9ff",
                "ChatGPT (Plus)": "#0984e3",
                "Perplexity": "#fd79a8",
                "GitHub Copilot": "#fdcb6e",
            }

            TOOL_NAME_MAP = {
                "ChatGPT_free": "ChatGPT (Free)",
                "ChatGPT_plus": "ChatGPT (Plus)",
                "Copilot": "Copilot",
                "Perplexity": "Perplexity",
                "GitHub_Copilot": "GitHub Copilot",
            }

            filtered_sids = set(tt_tab_df["student_id"].astype(str).str.strip().unique())

            # ── Section 1: Which Tools Did Students Use ───────────────────────
            st.subheader("Which AI Tools Did Students Use?")

            tt_tab_df["tools_used"] = tt_tab_df["tools_used"].apply(
                lambda v: v if isinstance(v, list) else []
            )
            exploded = tt_tab_df[["student_id", "tools_used"]].explode("tools_used").copy()
            exploded["tools_used"] = exploded["tools_used"].fillna("").astype(str).str.strip()
            exploded = exploded[~exploded["tools_used"].isin(["", "Other", "Grammarly"])]
            exploded["tools_used"] = exploded["tools_used"].map(lambda t: TOOL_NAME_MAP.get(t, t))

            if not exploded.empty:
                tool_counts = (
                    exploded.groupby("tools_used")["student_id"]
                    .nunique()
                    .sort_values(ascending=False)
                )
                s1_labels = tool_counts.index.tolist()
                s1_values = tool_counts.values.tolist()
                s1_colors = [TOOL_COLORS.get(t, "#636e72") for t in s1_labels]
                s1_fig = go.Figure(go.Bar(
                    x=s1_labels, y=s1_values,
                    marker={"color": s1_colors},
                    text=s1_values, textposition="outside",
                    showlegend=False,
                ))
                s1_fig.update_layout(
                    title="AI Tools Used Across All Students",
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font={"color": "white"}, height=350,
                    margin=dict(t=60, b=40),
                    yaxis=dict(range=[0, max(s1_values) + 2], showgrid=False),
                    xaxis=dict(showgrid=False),
                )
                st.plotly_chart(s1_fig, use_container_width=True)
            st.caption(
                "Copilot was most widely used (14/15 students) likely due to institutional "
                "Microsoft 365 access. ChatGPT was used by 13/15 students indicating parallel "
                "adoption of both tools."
            )

            # ── Section 2: Copilot vs ChatGPT by Task ────────────────────────
            st.subheader("How Did Students Use Copilot vs ChatGPT Differently?")

            from collections import defaultdict as _defaultdict
            task_tool_students: dict = _defaultdict(lambda: _defaultdict(set))

            for sid, mappings in tool_tasks.items():
                if sid not in filtered_sids or not isinstance(mappings, list):
                    continue
                for m in mappings:
                    if str(m.get("confidence", "")).lower() not in ("high", "medium"):
                        continue
                    raw_tool = str(m.get("tool", ""))
                    if raw_tool in ("ChatGPT_free", "ChatGPT_plus"):
                        tool_label = "ChatGPT"
                    elif raw_tool == "Copilot":
                        tool_label = "Copilot"
                    else:
                        continue
                    task_tool_students[str(m.get("task", ""))][tool_label].add(sid)

            chatgpt_top, copilot_top = "-", "-"
            chatgpt_task_counts: dict[str, int] = {}
            copilot_task_counts: dict[str, int] = {}

            if task_tool_students:
                all_tasks = sorted(task_tool_students.keys())
                for task in all_tasks:
                    chatgpt_task_counts[task] = len(task_tool_students[task].get("ChatGPT", set()))
                    copilot_task_counts[task] = len(task_tool_students[task].get("Copilot", set()))

                all_tasks_sorted = sorted(
                    all_tasks,
                    key=lambda t: chatgpt_task_counts[t] + copilot_task_counts[t],
                    reverse=True,
                )
                task_display = [t.replace("_", " ").title() for t in all_tasks_sorted]
                cg_vals = [chatgpt_task_counts[t] for t in all_tasks_sorted]
                cp_vals = [copilot_task_counts[t] for t in all_tasks_sorted]

                s2_fig = go.Figure([
                    go.Bar(name="ChatGPT", x=task_display, y=cg_vals, marker_color="#74b9ff"),
                    go.Bar(name="Copilot",  x=task_display, y=cp_vals, marker_color="#a29bfe"),
                ])
                s2_fig.update_layout(
                    title="Which Tool Did Students Use for Each Task?",
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font={"color": "white"}, height=420,
                    barmode="group", showlegend=True,
                    xaxis={"tickangle": -35, "showgrid": False},
                    yaxis={"title": "Number of Students", "showgrid": False},
                )
                st.plotly_chart(s2_fig, use_container_width=True)

                if chatgpt_task_counts:
                    chatgpt_top = max(chatgpt_task_counts, key=lambda k: chatgpt_task_counts[k]).replace("_", " ").title()
                if copilot_task_counts:
                    copilot_top = max(copilot_task_counts, key=lambda k: copilot_task_counts[k]).replace("_", " ").title()

                st.info(
                    f"Students predominantly used Copilot for {copilot_top} and ChatGPT for "
                    f"{chatgpt_top} — revealing a natural division of labour between the two tools."
                )

                trans_cg = chatgpt_task_counts.get("translation", 0)
                trans_cp = copilot_task_counts.get("translation", 0)
                if trans_cg > 0 and trans_cp == 0:
                    st.info(
                        f"Notable Finding: All {trans_cg} students who used AI for translation used "
                        "ChatGPT exclusively — Copilot was never used for translation. This is "
                        "significant given the high proportion of international students in this cohort."
                    )
            else:
                st.info("No tool-task data available for the current filter.")

            # ── Section 3: Division of Labour ────────────────────────────────
            st.subheader("The Division of Labour")

            all_task_keys = set(chatgpt_task_counts) | set(copilot_task_counts)

            cg_differentiators = sorted(
                [t for t in all_task_keys if chatgpt_task_counts.get(t, 0) >= 2 * max(copilot_task_counts.get(t, 0), 1)],
                key=lambda t: chatgpt_task_counts.get(t, 0), reverse=True,
            )
            if len(cg_differentiators) < 3:
                cg_differentiators = sorted(chatgpt_task_counts, key=lambda k: chatgpt_task_counts[k], reverse=True)[:3]

            cp_differentiators = sorted(
                [t for t in all_task_keys if copilot_task_counts.get(t, 0) >= chatgpt_task_counts.get(t, 0) and copilot_task_counts.get(t, 0) > 0],
                key=lambda t: copilot_task_counts.get(t, 0), reverse=True,
            )
            if len(cp_differentiators) < 3:
                cp_differentiators = sorted(copilot_task_counts, key=lambda k: copilot_task_counts[k], reverse=True)[:3]

            cg_top3_display = [t.replace("_", " ").title() for t in cg_differentiators[:3]]
            cp_top3_display = [t.replace("_", " ").title() for t in cp_differentiators[:3]]

            while len(cg_top3_display) < 3:
                cg_top3_display.append("—")
            while len(cp_top3_display) < 3:
                cp_top3_display.append("—")

            def _get_reasons(df: pd.DataFrame, tool_values: list[str]) -> list[str]:
                reasons = []
                for _, row in df.iterrows():
                    if str(row.get("preferred_tool", "")).strip() not in tool_values:
                        continue
                    r = str(row.get("preferred_tool_reasoning", "")).strip()
                    if r and r.lower() not in ("", "nan", "none", "not_mentioned"):
                        reasons.append((r[:80] + "…") if len(r) > 80 else r)
                return reasons[:3]

            cg_reasons = _get_reasons(tt_tab_df, ["ChatGPT_free", "ChatGPT_plus"])
            cp_reasons = _get_reasons(tt_tab_df, ["Copilot"])

            def _reason_items(reasons: list[str]) -> str:
                if not reasons:
                    return "<li style='color:#636e72'>No reasoning captured</li>"
                return "".join(f"<li>{r}</li>" for r in reasons)

            div_col1, div_col2 = st.columns(2)
            with div_col1:
                st.markdown(f"""
<div style="background:rgba(116,185,255,0.1);border-left:4px solid #74b9ff;border-radius:8px;padding:20px">
<h3 style="color:#74b9ff;margin-top:0">ChatGPT</h3>
<p style="color:#b2bec3;margin:4px 0 12px 0">Creative &amp; Generative Tasks</p>
<ul style="color:white;margin:0;padding-left:20px">
<li>{cg_top3_display[0]}</li><li>{cg_top3_display[1]}</li><li>{cg_top3_display[2]}</li>
</ul>
<p style="color:#b2bec3;margin:12px 0 4px 0;font-size:0.85em">Why students chose this:</p>
<ul style="color:#dfe6e9;margin:0;padding-left:20px;font-size:0.85em">{_reason_items(cg_reasons)}</ul>
</div>""", unsafe_allow_html=True)
            with div_col2:
                st.markdown(f"""
<div style="background:rgba(162,155,254,0.1);border-left:4px solid #a29bfe;border-radius:8px;padding:20px">
<h3 style="color:#a29bfe;margin-top:0">Copilot</h3>
<p style="color:#b2bec3;margin:4px 0 12px 0">Research &amp; Verification Tasks</p>
<ul style="color:white;margin:0;padding-left:20px">
<li>{cp_top3_display[0]}</li><li>{cp_top3_display[1]}</li><li>{cp_top3_display[2]}</li>
</ul>
<p style="color:#b2bec3;margin:12px 0 4px 0;font-size:0.85em">Why students chose this:</p>
<ul style="color:#dfe6e9;margin:0;padding-left:20px;font-size:0.85em">{_reason_items(cp_reasons)}</ul>
</div>""", unsafe_allow_html=True)

            # ── Section 4: Why Students Preferred Each Tool ───────────────────
            st.subheader("Why Students Preferred Their Tool")

            for _, _dbg_row in tt_tab_df.head(3).iterrows():
                print(
                    f"{_dbg_row['student_id']}: "
                    f"preferred_tool={_dbg_row.get('preferred_tool')} "
                    f"verbatim={str(_dbg_row.get('preferred_tool_verbatim', ''))[:50]}"
                )

            chatgpt_prefs, copilot_prefs = [], []
            for _, row in tt_tab_df.iterrows():
                pt = str(row.get("preferred_tool", "")).strip()
                raw_verbatim = row.get("preferred_tool_verbatim")
                verbatim = "" if raw_verbatim is None else str(raw_verbatim).strip()
                sid = str(row.get("student_id", "")).strip()
                reasoning = str(row.get("preferred_tool_reasoning", "")).strip()
                if reasoning.lower() in ("nan", "none", "not_mentioned", ""):
                    reasoning = ""
                if pt in ("no_preference", "not_mentioned", ""):
                    continue
                if not verbatim or verbatim.lower() in ("not_mentioned", "nan", "none", ""):
                    continue
                entry = {"student_id": sid, "verbatim": verbatim, "reasoning": reasoning}
                if pt in ("ChatGPT_free", "ChatGPT_plus"):
                    chatgpt_prefs.append(entry)
                elif pt == "Copilot":
                    copilot_prefs.append(entry)

            def _render_pref_card(r: dict) -> None:
                display_verbatim = r["verbatim"].replace("captivity", "ChatGPT").replace("Captivity", "ChatGPT")
                st.markdown(f'> *"{display_verbatim}"*')
                st.caption(f'— {r["student_id"]}')
                if r["reasoning"]:
                    st.markdown(
                        f"<p style='color:#b2bec3;font-size:0.85em;font-style:italic;"
                        f"margin-top:-8px'>{r['reasoning']}</p>",
                        unsafe_allow_html=True,
                    )
                st.divider()

            pref_col1, pref_col2 = st.columns(2)
            with pref_col1:
                st.markdown("**ChatGPT Preferrers**")
                if chatgpt_prefs:
                    for r in chatgpt_prefs:
                        _render_pref_card(r)
                else:
                    st.info("No ChatGPT preferrers in current filter.")
            with pref_col2:
                st.markdown("**Copilot Preferrers**")
                if copilot_prefs:
                    for r in copilot_prefs:
                        _render_pref_card(r)
                else:
                    st.info("No Copilot preferrers in current filter.")

            # ── Section 4b: Hidden Insights from Student Reasoning ────────────
            st.subheader("Hidden Insights from Student Reasoning")
            st.caption(
                "Key observations extracted from how students explained their tool choices — "
                "these nuanced insights go beyond simple preference counts."
            )

            insights_rows = []
            for _, row in tt_tab_df.iterrows():
                pt = str(row.get("preferred_tool", "")).strip()
                if pt in ("no_preference", "not_mentioned", ""):
                    continue
                reasoning = str(row.get("preferred_tool_reasoning", "")).strip()
                if not reasoning or reasoning.lower() in ("nan", "none", "not_mentioned", ""):
                    continue
                if pt in ("ChatGPT_free", "ChatGPT_plus"):
                    display_tool = "ChatGPT"
                else:
                    display_tool = pt
                conf = str(row.get("confidence", "")).strip()
                if conf.lower() in ("nan", "none", ""):
                    conf = ""
                insights_rows.append({
                    "Student": str(row.get("student_id", "")).strip(),
                    "Preferred Tool": display_tool,
                    "Key Insight": reasoning,
                    "Confidence": conf,
                })

            if insights_rows:
                insights_df = pd.DataFrame(insights_rows).set_index("Student")
                st.dataframe(
                    insights_df,
                    column_config={
                        "Key Insight": st.column_config.TextColumn(width="large"),
                        "Preferred Tool": st.column_config.TextColumn(width="medium"),
                        "Confidence": st.column_config.TextColumn(width="small"),
                    },
                    use_container_width=True,
                )
            st.info(
                "These reasoning statements reveal why students developed tool preferences — "
                "conversation memory, source linking, and human-like interaction emerged as "
                "the key differentiators between ChatGPT and Copilot."
            )

            # ── Section 5: Did Preference Affect Outcomes ─────────────────────
            st.subheader("Did Tool Preference Affect Outcomes?")

            level_map = {"none": 0, "basic": 1, "intermediate": 2, "advanced": 3}
            outcome_rows = []
            for _, row in tt_tab_df.iterrows():
                pt = str(row.get("preferred_tool", "")).strip()
                if pt in ("ChatGPT_free", "ChatGPT_plus"):
                    group = "ChatGPT"
                elif pt == "Copilot":
                    group = "Copilot"
                else:
                    continue
                start_raw = str(row.get("literacy_start", "")).strip().lower()
                end_raw   = str(row.get("literacy_end",   "")).strip().lower()
                start_num = level_map.get(start_raw, 0)
                end_num   = start_num if end_raw == "no_change" else level_map.get(end_raw, start_num)
                sentiment = str(row.get("overall_sentiment", "")).strip().lower()
                outcome_rows.append({"group": group, "gain": end_num - start_num, "sentiment": sentiment})

            out_col1, out_col2 = st.columns(2)
            if outcome_rows:
                outcome_df = pd.DataFrame(outcome_rows)
                chatgpt_count = int((outcome_df["group"] == "ChatGPT").sum())
                copilot_count = int((outcome_df["group"] == "Copilot").sum())

                gain_df = outcome_df.groupby("group")["gain"].mean().reset_index()
                with out_col1:
                    gain_fig = go.Figure(go.Bar(
                        x=gain_df["group"],
                        y=gain_df["gain"].round(2),
                        marker_color=[TOOL_COLORS.get(g, "#636e72") for g in gain_df["group"]],
                        text=gain_df["gain"].round(2), textposition="outside",
                        showlegend=False,
                    ))
                    gain_fig.update_layout(
                        title="Average Literacy Gain by Preferred Tool",
                        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                        font={"color": "white"}, height=320,
                        yaxis={"showgrid": False, "range": [0, 3]},
                        xaxis={"showgrid": False},
                    )
                    st.plotly_chart(gain_fig, use_container_width=True)
                    st.caption(
                        f"Based on {chatgpt_count} ChatGPT preferrers and {copilot_count} Copilot "
                        "preferrers. Interpret with caution due to small sample sizes."
                    )

                with out_col2:
                    groups_order = gain_df["group"].tolist()
                    sent_colors = {"positive": "#00b894", "mixed": "#e17055", "negative": "#d63031", "neutral": "#b2bec3"}
                    sent_fig = go.Figure()
                    for s in ["positive", "mixed", "negative", "neutral"]:
                        counts = [int((outcome_df[outcome_df["group"] == g]["sentiment"] == s).sum()) for g in groups_order]
                        sent_fig.add_trace(go.Bar(name=s.title(), x=groups_order, y=counts, marker_color=sent_colors[s]))
                    sent_fig.update_layout(
                        title="Sentiment by Preferred Tool",
                        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                        font={"color": "white"}, height=320,
                        barmode="stack", showlegend=True,
                        xaxis={"showgrid": False}, yaxis={"showgrid": False},
                    )
                    st.plotly_chart(sent_fig, use_container_width=True)
                    if copilot_count < 3:
                        st.caption(
                            f"Note: Based on {chatgpt_count} ChatGPT preferrers and {copilot_count} "
                            "Copilot preferrers. Copilot sample is very small — interpret sentiment "
                            "comparison with caution."
                        )
                    else:
                        st.caption(
                            f"Based on {chatgpt_count} ChatGPT preferrers and {copilot_count} Copilot "
                            "preferrers. Sentiment reflects overall attitude toward AI in education."
                        )
            else:
                with out_col1:
                    st.info("No outcome data available for current filter.")
                with out_col2:
                    st.info("No sentiment data available for current filter.")

            # ── Section 6: What Each Student Used AI For (dot plot) ───────────
            st.subheader("What Each Student Used AI For")

            tt_tab_df["academic_use_cases"] = tt_tab_df["academic_use_cases"].apply(
                lambda value: value if isinstance(value, list) else []
            )
            use_case_rows = []
            for _, row in tt_tab_df.iterrows():
                sid = str(row.get("student_id", "")).strip()
                use_cases = [str(item).strip() for item in row["academic_use_cases"] if str(item).strip()]
                use_case_rows.append({"student_id": sid, "academic_use_cases": use_cases})
            use_case_df = pd.DataFrame(use_case_rows)

            all_use_cases = sorted({uc for ucs in use_case_df["academic_use_cases"] for uc in ucs})

            if not all_use_cases:
                st.info("No academic use case data available for current filter.")
            else:
                def student_sort_key(sid: str) -> tuple[int, str]:
                    digits = "".join(c for c in sid if c.isdigit())
                    return (int(digits), sid) if digits else (999, sid)

                use_case_df = use_case_df.sort_values(
                    by="student_id",
                    key=lambda s: s.map(lambda v: student_sort_key(str(v))),
                ).reset_index(drop=True)

                use_case_columns = [col.replace("_", " ").title() for col in all_use_cases]
                dot_traces = []
                for col_idx, use_case_label in enumerate(use_case_columns):
                    raw_col = all_use_cases[col_idx]
                    x_used, y_used, x_unused, y_unused = [], [], [], []
                    for _, row in use_case_df.iterrows():
                        if raw_col in set(row["academic_use_cases"]):
                            x_used.append(use_case_label)
                            y_used.append(row["student_id"])
                        else:
                            x_unused.append(use_case_label)
                            y_unused.append(row["student_id"])
                    dot_traces.append(go.Scatter(
                        x=x_used, y=y_used, mode="markers",
                        marker={"symbol": "circle", "size": 18, "color": "#0984e3", "opacity": 0.9},
                        showlegend=False,
                    ))
                    dot_traces.append(go.Scatter(
                        x=x_unused, y=y_unused, mode="markers",
                        marker={"symbol": "circle", "size": 8, "color": "#2d3436", "opacity": 0.3},
                        showlegend=False,
                    ))
                sorted_students = sorted(
                    use_case_df["student_id"].unique(),
                    key=lambda x: int(x.replace("S", "")) if x.replace("S", "").isdigit() else 999,
                )
                dot_fig = go.Figure(data=dot_traces)
                dot_fig.update_layout(
                    title="What Each Student Used AI For",
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font={"color": "white", "size": 12},
                    height=550, showlegend=False,
                    xaxis={"tickangle": -35, "showgrid": False},
                    yaxis={"showgrid": False, "categoryorder": "array", "categoryarray": sorted_students},
                )
                st.plotly_chart(dot_fig, use_container_width=True)
                st.caption(
                    "Large blue dot = student used AI for this purpose. Faint dot = not used. "
                    "Columns with mostly blue dots = universally adopted use cases."
                )

            # ── Metrics row ───────────────────────────────────────────────────
            most_used_tool = (
                exploded["tools_used"].mode().iloc[0]
                if not exploded.empty and not exploded["tools_used"].mode().empty
                else "-"
            )

            met_col1, met_col2, met_col3 = st.columns(3)
            met_col1.metric("Most Used Tool", most_used_tool)
            met_col2.metric("ChatGPT Top Task", chatgpt_top)
            met_col3.metric("Copilot Top Task", copilot_top)
        elif label == "Themes & Insights":
            themes_df = filtered_df.copy()

            if themes_df.empty or "themes" not in themes_df.columns:
                st.info("Visualisations coming soon")
            else:
                chart_config = [
                    ("q3_strengths",       "Q3: What Strengths Did Students Find?",   "#00b894"),
                    ("q4_limitations",     "Q4: What Limitations Did Students Hit?",   "#e17055"),
                    ("q6_ethics",          "Q6: What Ethical Considerations Arose?",   "#a29bfe"),
                    ("q7_recommendations", "Q7: What Did Students Recommend?",         "#74b9ff"),
                ]

                chart_captions = {
                    "q3_strengths":       "Q3 asked: What strengths did you find when using AI tools in your coursework?",
                    "q4_limitations":     "Q4 asked: What limitations or challenges did you encounter?",
                    "q6_ethics":          "Q6 asked: What ethical considerations arose when using AI tools in an academic context?",
                    "q7_recommendations": "Q7 asked: What recommendations do you have for improving AI integration in the curriculum?",
                }

                # ── Pre-compute all counts ────────────────────────────────────
                all_student_counts: dict[str, dict[str, int]] = {}
                all_chart_data: dict[str, tuple] = {}

                for theme_key, chart_title, color in chart_config:
                    group_counts: dict[str, int] = {}
                    for _, student_row in themes_df.iterrows():
                        themes_data = student_row.get("themes", {})
                        if not isinstance(themes_data, dict):
                            continue
                        items = themes_data.get(theme_key, [])
                        if not isinstance(items, list):
                            continue
                        groups_this_student: set[str] = set()
                        for item in items:
                            if not isinstance(item, dict):
                                continue
                            coded = str(item.get("coded", "")).strip()
                            if not coded:
                                continue
                            groups_this_student.add(get_group(theme_key, coded))
                        for group in groups_this_student:
                            group_counts[group] = group_counts.get(group, 0) + 1

                    all_student_counts[theme_key] = group_counts

                    sorted_pairs = sorted(group_counts.items(), key=lambda x: x[1], reverse=True)
                    bar_labels = [g for g, _ in sorted_pairs]
                    bar_counts = [c for _, c in sorted_pairs]

                    group_details = get_group_details(theme_key)
                    hover_text = []
                    for group in bar_labels:
                        details = group_details.get(group, [])
                        hover = f"<b>{group}</b><br><br>"
                        for ex in details[:3]:
                            obs = ex.get("coded", "").replace("_", " ").title()
                            reasoning = ex.get("reasoning", "")
                            hover += f"• <b>{obs}</b><br>"
                            hover += f"  <i>{reasoning}</i><br><br>"
                        if len(details) > 3:
                            hover += f"<i>+{len(details) - 3} more — see full breakdown below ↓</i>"
                        hover_text.append(hover)

                    all_chart_data[theme_key] = (bar_labels, bar_counts, hover_text, chart_title, color)

                def _top_group(theme_key: str) -> str:
                    counts = all_student_counts.get(theme_key, {})
                    return max(counts, key=lambda k: counts[k]) if counts else "-"

                def _top_count(theme_key: str) -> int:
                    counts = all_student_counts.get(theme_key, {})
                    top = _top_group(theme_key)
                    return counts.get(top, 0)

                top_strength = _top_group("q3_strengths").title()
                top_limitation = _top_group("q4_limitations").title()
                top_ethics = _top_group("q6_ethics").title()
                top_recommendation = _top_group("q7_recommendations").title()

                def find_quote(keywords: list[str]):
                    for _, qrow in quotes_df.iterrows():
                        theme_val = str(qrow.get("theme", "")).lower()
                        if any(kw in theme_val for kw in keywords):
                            return qrow
                    return None

                def show_quote(qrow) -> None:
                    if qrow is not None:
                        st.markdown(f'> *"{qrow.get("quote", "")}"*')
                        st.caption(f'— {qrow.get("student_id", "")}, {qrow.get("question", "")}')

                def render_chart(theme_key: str) -> None:
                    if theme_key not in all_chart_data:
                        return
                    bar_labels, bar_counts, hover_text, chart_title, color = all_chart_data[theme_key]
                    if not bar_counts:
                        return
                    fig = go.Figure(
                        go.Bar(
                            x=bar_counts,
                            y=bar_labels,
                            orientation="h",
                            marker_color=color,
                            text=bar_counts,
                            textposition="outside",
                            showlegend=False,
                            customdata=hover_text,
                            hovertemplate="%{customdata}<extra></extra>",
                        )
                    )
                    fig.update_layout(
                        title=chart_title,
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font={"color": "white", "size": 12},
                        height=350,
                        showlegend=False,
                        xaxis={"title": "Number of Students", "showgrid": False, "range": [0, len(themes_df) + 1]},
                        yaxis={"showgrid": False},
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    st.caption(chart_captions.get(theme_key, ""))

                # ── Section 1: Charts with inline callouts ────────────────────
                st.subheader("What Students Said Across Key Questions")

                # Q3
                render_chart("q3_strengths")
                st.info(
                    f"Key Finding: Students most valued AI for {top_strength}. "
                    "This suggests students primarily see AI as a learning companion "
                    "rather than a shortcut."
                )
                show_quote(find_quote(["learning", "support", "tutor"]))

                st.divider()
                st.info(
                    f"Research Tension: Students most valued AI for {top_strength} but most cited "
                    f"{top_limitation} as their biggest concern. "
                    "This tension between benefit and risk is a central finding of this study."
                )

                # Q4
                render_chart("q4_limitations")
                if "creativity" in top_limitation.lower() or "voice" in top_limitation.lower():
                    st.warning(
                        f"Surprising Finding: The most cited limitation was {top_limitation}. "
                        "Students were more concerned about losing their original voice than about "
                        "accuracy issues. This directly contradicts common assumptions about "
                        "student AI concerns and is a significant finding for curriculum design."
                    )
                else:
                    st.warning(
                        f"Key Finding: The most cited limitation was {top_limitation} — "
                        "raised as a significant barrier to effective AI use."
                    )
                q4_quote_candidates = [
                    row for _, row in quotes_df.iterrows()
                    if str(row.get("question", "")).upper() == "Q4"
                    and any(
                        kw in str(row.get("quote", "")).lower()
                        for kw in ["creativity", "voice", "original"]
                    )
                ]
                q4_best_quote = max(q4_quote_candidates, key=lambda r: len(str(r.get("quote", ""))), default=None)
                show_quote(q4_best_quote)

                # Q6
                render_chart("q6_ethics")
                ethics_count = _top_count("q6_ethics")
                st.warning(
                    f"Notable Finding: {ethics_count} out of {len(themes_df)} students raised "
                    f"{top_ethics} as an ethical concern — making it near-unanimous that students "
                    "see AI as a support tool not a replacement for human judgment."
                )
                show_quote(find_quote(["human", "role", "judgment"]))

                # Q7
                render_chart("q7_recommendations")
                rec_count = _top_count("q7_recommendations")
                st.success(
                    f"Actionable Finding: {rec_count} out of {len(themes_df)} students recommended "
                    f"{top_recommendation}. This is the clearest actionable finding from the study "
                    "and directly informs curriculum redesign priorities."
                )
                show_quote(find_quote(["training", "workshop", "skills"]))

                # ── Section 2: Group detail expanders ────────────────────────
                st.divider()
                st.subheader("What Each Theme Group Contains")
                st.caption(
                    "Expand each question to see exactly what coded observations make up "
                    "each group and why they were grouped together."
                )

                expander_labels = [
                    ("q3_strengths",       "Q3: AI Strengths — group breakdown"),
                    ("q4_limitations",     "Q4: Limitations — group breakdown"),
                    ("q6_ethics",          "Q6: Ethics — group breakdown"),
                    ("q7_recommendations", "Q7: Recommendations — group breakdown"),
                ]

                for theme_key, expander_title in expander_labels:
                    with st.expander(expander_title):
                        group_details = get_group_details(theme_key)
                        breakdown_rows = []
                        for group, entries in sorted(group_details.items()):
                            for entry in entries:
                                breakdown_rows.append({
                                    "Group": group,
                                    "Observation": entry["coded"].replace("_", " ").title(),
                                    "Reasoning": entry["reasoning"],
                                })
                        if breakdown_rows:
                            st.dataframe(
                                pd.DataFrame(breakdown_rows),
                                column_config={
                                    "Reasoning": st.column_config.TextColumn(width="large"),
                                    "Group": st.column_config.TextColumn(width="medium"),
                                    "Observation": st.column_config.TextColumn(width="medium"),
                                },
                                use_container_width=True,
                                hide_index=True,
                            )
                        else:
                            st.info("No grouping data available.")

                # ── Section 3: Key Insight Summary ────────────────────────────
                st.divider()
                st.subheader("Key Insight Summary")

                tooltip = f"Out of {len(themes_df)} students"
                row1_cols = st.columns(2)
                row2_cols = st.columns(2)
                row1_cols[0].metric("Top Strength", top_strength, help=tooltip)
                row1_cols[1].metric("Top Limitation", top_limitation, help=tooltip)
                row2_cols[0].metric("Top Ethical Theme", top_ethics, help=tooltip)
                row2_cols[1].metric("Top Recommendation", top_recommendation, help=tooltip)

                st.info(
                    f"Students most valued AI for {top_strength}. "
                    f"The most cited limitation was {top_limitation}. "
                    f"Key ethical concern was {top_ethics}. "
                    f"Students most recommended {top_recommendation} to improve AI integration in the curriculum."
                )

        elif label == "Quote Explorer":
            q = quotes_df.copy()
            q["theme_display"] = q["theme"].str.replace("_", " ").str.title()
            q["theme_group"] = q["theme"].apply(
                lambda t: quote_theme_groups.get(str(t), str(t).replace("_", " ").title())
            )

            st.subheader("Filter Quotes")
            fc1, fc2, fc3, fc4 = st.columns(4)

            with fc1:
                all_students = sorted(
                    q["student_id"].unique(),
                    key=lambda x: int(x.replace("S", "")) if x.replace("S", "").isdigit() else 999,
                )
                selected_students = st.multiselect(
                    "Student", options=all_students, default=[], placeholder="All students"
                )

            with fc2:
                all_questions = sorted(q["question"].unique())
                selected_questions = st.multiselect(
                    "Question", options=all_questions, default=[], placeholder="All questions"
                )

            with fc3:
                all_theme_groups = sorted(q["theme_group"].unique())
                selected_theme_groups = st.multiselect(
                    "Theme Group", options=all_theme_groups, default=[], placeholder="All theme groups"
                )

            with fc4:
                search_text = st.text_input("Search in quotes", placeholder="Type to search...")

            student_filter = selected_students if selected_students else all_students
            question_filter = selected_questions if selected_questions else all_questions
            theme_filter = selected_theme_groups if selected_theme_groups else all_theme_groups

            filtered_q = q[
                q["student_id"].isin(student_filter) &
                q["question"].isin(question_filter) &
                q["theme_group"].isin(theme_filter)
            ]
            if search_text:
                filtered_q = filtered_q[
                    filtered_q["quote"].str.contains(search_text, case=False, na=False)
                ]

            if not selected_students and not selected_questions and not selected_theme_groups and not search_text:
                st.caption("Use filters above to narrow down quotes, or search by keyword below.")

            st.divider()
            col_left, col_right = st.columns([5, 1])
            with col_left:
                st.markdown(f"**{len(filtered_q)} quotes** matching current filters")
            with col_right:
                sort_by = st.selectbox(
                    "Sort by",
                    options=["Student", "Question", "Theme Group"],
                    label_visibility="visible",
                )

            if sort_by == "Student":
                filtered_q = filtered_q.sort_values(
                    "student_id",
                    key=lambda x: x.str.replace("S", "").astype(int),
                )
            elif sort_by == "Question":
                filtered_q = filtered_q.sort_values("question")
            elif sort_by == "Theme Group":
                filtered_q = filtered_q.sort_values("theme_group")

            if len(filtered_q) == 0:
                st.info("No quotes match the current filters. Try adjusting your selection.")
            else:
                for _, row in filtered_q.iterrows():
                    st.markdown(f"""
<div style="background:rgba(255,255,255,0.03);border-left:3px solid #0984e3;border-radius:6px;padding:16px 20px;margin-bottom:12px">
<p style="color:#dfe6e9;font-size:1em;font-style:italic;margin:0 0 10px 0;line-height:1.6">"{row['quote']}"</p>
<div style="display:flex;gap:12px;flex-wrap:wrap">
<span style="background:rgba(9,132,227,0.2);color:#74b9ff;padding:2px 10px;border-radius:12px;font-size:0.8em">{row['student_id']}</span>
<span style="background:rgba(108,92,231,0.2);color:#a29bfe;padding:2px 10px;border-radius:12px;font-size:0.8em">{row['question']}</span>
<span style="background:rgba(0,184,148,0.2);color:#55efc4;padding:2px 10px;border-radius:12px;font-size:0.8em">{row['theme_group']}</span>
</div>
<span style="color:#636e72;font-size:0.75em;margin-top:6px;display:block">Theme: {row['theme_display']}</span>
</div>""", unsafe_allow_html=True)

                if len(filtered_q) > 50:
                    st.caption(f"Showing all {len(filtered_q)} quotes. Use filters to narrow down.")

        else:
            st.info("Visualisations coming soon")
