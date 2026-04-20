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
        return group or coded
    except Exception:
        return coded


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

df = load_json_as_df(data_path, "Student data")
quotes_df = load_json_as_df(quotes_path, "Quotes data")
theme_groups = load_json_as_dict(theme_groups_path, "Theme groups")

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
            st.info("Visualisation coming soon")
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
            tools_df = filtered_df.copy()

            if tools_df.empty:
                st.info("Visualisations coming soon")
            else:
                tool_name_map = {
                    "ChatGPT_free": "ChatGPT (Free)",
                    "ChatGPT_plus": "ChatGPT (Plus)",
                    "Copilot": "Copilot",
                    "Perplexity": "Perplexity",
                    "GitHub_Copilot": "GitHub Copilot",
                    "Other": "Other",
                }
                tool_color_map = {
                    "ChatGPT (Free)": "#74b9ff",
                    "ChatGPT (Plus)": "#0984e3",
                    "Copilot": "#a29bfe",
                    "Perplexity": "#fd79a8",
                    "GitHub Copilot": "#fdcb6e",
                    "Other": "#636e72",
                }

                st.subheader("AI Tools Used by Students")

                tools_df["tools_used"] = tools_df["tools_used"].apply(
                    lambda value: value if isinstance(value, list) else []
                )
                exploded_tools = tools_df[["student_id", "tools_used"]].explode("tools_used").copy()
                exploded_tools["tools_used"] = exploded_tools["tools_used"].fillna("").astype(str).str.strip()
                exploded_tools = exploded_tools[exploded_tools["tools_used"] != ""]
                exploded_tools["tools_used"] = exploded_tools["tools_used"].map(
                    lambda t: tool_name_map.get(t, t)
                )

                if exploded_tools.empty:
                    st.info("Visualisations coming soon")
                else:
                    tool_counts = (
                        exploded_tools.groupby("tools_used")["student_id"]
                        .nunique()
                        .sort_values(ascending=False)
                    )
                    tool_labels = tool_counts.index.tolist()
                    tool_values = tool_counts.values.tolist()
                    tool_colors = [tool_color_map.get(tool, "#636e72") for tool in tool_labels]

                    tools_fig = go.Figure(
                        data=[
                            go.Bar(
                                x=tool_labels,
                                y=tool_values,
                                marker={"color": tool_colors},
                                text=tool_values,
                                textposition="outside",
                                showlegend=False,
                            )
                        ]
                    )
                    tools_fig.update_layout(
                        title="Which AI Tools Did Students Use?",
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font={"color": "white"},
                        height=350,
                        margin=dict(t=80, b=40),
                        yaxis=dict(range=[0, max(tool_values) + 3 if tool_values else 3]),
                    )
                    st.plotly_chart(tools_fig, use_container_width=True)
                    st.caption(
                        "Copilot was the most widely used tool (14/15 students) likely due to institutional access via Microsoft 365. "
                        "ChatGPT was used by 13/15 students indicating parallel adoption of both tools."
                    )

                st.subheader("What Students Used AI For")

                tools_df["academic_use_cases"] = tools_df["academic_use_cases"].apply(
                    lambda value: value if isinstance(value, list) else []
                )
                use_case_rows = []
                for _, row in tools_df.iterrows():
                    student_id = str(row.get("student_id", "")).strip()
                    use_cases = [str(item).strip() for item in row["academic_use_cases"] if str(item).strip()]
                    use_case_rows.append(
                        {
                            "student_id": student_id,
                            "academic_use_cases": use_cases,
                        }
                    )
                use_case_df = pd.DataFrame(use_case_rows)

                all_use_cases = sorted(
                    {
                        use_case
                        for use_cases in use_case_df["academic_use_cases"]
                        for use_case in use_cases
                    }
                )

                if not all_use_cases:
                    st.info("Visualisations coming soon")
                else:
                    def student_sort_key(student_id: str) -> tuple[int, str]:
                        digits = "".join(character for character in student_id if character.isdigit())
                        return (int(digits), student_id) if digits else (999, student_id)

                    use_case_df = use_case_df.sort_values(
                        by="student_id",
                        key=lambda series: series.map(lambda value: student_sort_key(str(value))),
                    ).reset_index(drop=True)
                    student_ids = use_case_df["student_id"].tolist()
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
                        dot_traces.append(
                            go.Scatter(
                                x=x_used,
                                y=y_used,
                                mode="markers",
                                marker={"symbol": "circle", "size": 18, "color": "#0984e3", "opacity": 0.9},
                                showlegend=False,
                            )
                        )
                        dot_traces.append(
                            go.Scatter(
                                x=x_unused,
                                y=y_unused,
                                mode="markers",
                                marker={"symbol": "circle", "size": 8, "color": "#2d3436", "opacity": 0.3},
                                showlegend=False,
                            )
                        )
                    sorted_students = sorted(
                        use_case_df["student_id"].unique(),
                        key=lambda x: int(x.replace("S", ""))
                    )
                    dot_fig = go.Figure(data=dot_traces)
                    dot_fig.update_layout(
                        title="What Each Student Used AI For",
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font={"color": "white", "size": 12},
                        height=550,
                        showlegend=False,
                        xaxis={"tickangle": -35, "showgrid": False},
                        yaxis={"showgrid": False, "categoryorder": "array", "categoryarray": sorted_students},
                    )
                    st.plotly_chart(dot_fig, use_container_width=True)
                    st.caption(
                        "Large blue dot = student used AI for this purpose. Faint dot = not used. "
                        "Columns with mostly blue dots = universally adopted use cases."
                    )

                most_used_tool = (
                    exploded_tools["tools_used"].mode().iloc[0]
                    if not exploded_tools.empty and not exploded_tools["tools_used"].mode().empty
                    else "-"
                )
                exploded_use_cases = tools_df[["student_id", "academic_use_cases"]].explode("academic_use_cases").copy()
                exploded_use_cases["academic_use_cases"] = exploded_use_cases["academic_use_cases"].fillna("").astype(str).str.strip()
                exploded_use_cases = exploded_use_cases[exploded_use_cases["academic_use_cases"] != ""]
                most_common_use_case = (
                    exploded_use_cases["academic_use_cases"].mode().iloc[0]
                    if not exploded_use_cases.empty and not exploded_use_cases["academic_use_cases"].mode().empty
                    else "-"
                )
                avg_use_cases_per_student = round(
                    tools_df["academic_use_cases"].apply(len).mean(),
                    1,
                ) if not tools_df.empty else 0.0

                metric_cols = st.columns(3)
                metric_cols[0].metric("Most Used Tool", most_used_tool)
                metric_cols[1].metric("Most Common Use Case", most_common_use_case)
                metric_cols[2].metric("Avg Use Cases Per Student", avg_use_cases_per_student)
        elif label == "Themes & Insights":
            # themes_df = filtered_df.copy()

            # if themes_df.empty or "themes" not in themes_df.columns:
            #     st.info("Visualisations coming soon")
            # else:
            #     # ── Section 1: Theme frequency subplots ──────────────────────
            #     st.subheader("What Students Said Across Key Questions")

            #     subplot_config = [
            #         ("q3_strengths",      "Q3: AI Strengths Identified",     "#00b894", 1, 1),
            #         ("q4_limitations",    "Q4: Limitations Encountered",      "#e17055", 1, 2),
            #         ("q6_ethics",         "Q6: Ethical Considerations",       "#a29bfe", 2, 1),
            #         ("q7_recommendations","Q7: Curriculum Recommendations",   "#74b9ff", 2, 2),
            #     ]

            #     freq_fig = make_subplots(
            #         rows=2, cols=2,
            #         subplot_titles=[cfg[1] for cfg in subplot_config],
            #         horizontal_spacing=0.15,
            #         vertical_spacing=0.12,
            #     )

            #     all_student_counts: dict[str, dict[str, int]] = {}

            #     for theme_key, _, color, row, col in subplot_config:
            #         group_counts: dict[str, int] = {}
            #         for _, student_row in themes_df.iterrows():
            #             themes_data = student_row.get("themes", {})
            #             if not isinstance(themes_data, dict):
            #                 continue
            #             items = themes_data.get(theme_key, [])
            #             if not isinstance(items, list):
            #                 continue
            #             groups_this_student: set[str] = set()
            #             for item in items:
            #                 if not isinstance(item, dict):
            #                     continue
            #                 coded = str(item.get("coded", "")).strip()
            #                 if not coded:
            #                     continue
            #                 group = get_group(theme_key, coded)
            #                 groups_this_student.add(group)
            #             for group in groups_this_student:
            #                 group_counts[group] = group_counts.get(group, 0) + 1

            #         all_student_counts[theme_key] = group_counts

            #         if not group_counts:
            #             continue

            #         sorted_groups = sorted(group_counts.items(), key=lambda x: x[1], reverse=True)
            #         labels = [g for g, _ in sorted_groups]
            #         counts = [c for _, c in sorted_groups]

            #         freq_fig.add_trace(
            #             go.Bar(
            #                 x=counts,
            #                 y=labels,
            #                 orientation="h",
            #                 marker_color=color,
            #                 text=counts,
            #                 textposition="outside",
            #                 showlegend=False,
            #             ),
            #             row=row, col=col,
            #         )

            #     freq_fig.update_layout(
            #         paper_bgcolor="rgba(0,0,0,0)",
            #         plot_bgcolor="rgba(0,0,0,0)",
            #         font={"color": "white", "size": 11},
            #         height=800,
            #         showlegend=False,
            #     )
            #     freq_fig.update_xaxes(showgrid=False, title_text="Number of Students")
            #     freq_fig.update_yaxes(showgrid=False)
            #     st.plotly_chart(freq_fig, use_container_width=True)
            #     st.caption(
            #         "Counts show number of students who mentioned each theme. "
            #         "Maximum possible = total students selected."
            #     )
            #     st.divider()

            #     # ── Section 2: Key Insight Summary ───────────────────────────
            #     st.subheader("Key Insight Summary")

            #     def _top_group(theme_key: str) -> str:
            #         counts = all_student_counts.get(theme_key, {})
            #         if not counts:
            #             return "-"
            #         return max(counts, key=lambda k: counts[k])

            #     top_strength = _top_group("q3_strengths")
            #     top_limitation = _top_group("q4_limitations")
            #     top_recommendation = _top_group("q7_recommendations")

            #     insight_cols = st.columns(3)
            #     insight_cols[0].metric("Most Cited Strength", top_strength)
            #     insight_cols[1].metric("Most Cited Limitation", top_limitation)
            #     insight_cols[2].metric("Most Cited Recommendation", top_recommendation)

            #     st.info(
            #         f"Students most valued AI for {top_strength}. "
            #         f"The most frequently encountered limitation was {top_limitation}. "
            #         f"Students most commonly recommended {top_recommendation} to improve AI integration in the curriculum."
            #     )
            st.info("Visualisation coming soon")

        else:
            st.info("Visualisations coming soon")
