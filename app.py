"""Streamlit dashboard for Resume Skill Analyzer."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.analyzer import AnalysisResult, analyze_skills
from src.extractor import SkillExtractor
from src.parser import ResumeParseError, parse_resume_bytes
from src.recommender import (
    RecommendationResult,
    load_role_profiles,
    recommend_skills,
)
from src.report import generate_pdf_report

SAMPLES_DIR = Path(__file__).resolve().parent / "samples"

st.set_page_config(
    page_title="Resume Skill Analyzer",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_extractor() -> SkillExtractor:
    """Cache the spaCy PhraseMatcher and skills taxonomy across Streamlit reruns."""
    return SkillExtractor()


@st.cache_data
def get_role_profiles() -> dict[str, dict]:
    return load_role_profiles()


def _load_sample_files() -> tuple[bytes, str, str]:
    pdf_path = SAMPLES_DIR / "sample_resume.pdf"
    jd_path = SAMPLES_DIR / "sample_jd.txt"
    resume_bytes = pdf_path.read_bytes() if pdf_path.exists() else b""
    jd_text = jd_path.read_text(encoding="utf-8") if jd_path.exists() else ""
    return resume_bytes, "sample_resume.pdf", jd_text


def _build_radar_chart(category_strengths: dict[str, float]) -> go.Figure:
    categories = list(category_strengths.keys())
    values = list(category_strengths.values())
    # Close the polygon cleanly.
    categories_closed = categories + [categories[0]]
    values_closed = values + [values[0]]

    fig = go.Figure(
        data=go.Scatterpolar(
            r=values_closed,
            theta=categories_closed,
            fill="toself",
            fillcolor="rgba(46, 117, 182, 0.22)",
            line=dict(color="#2E75B6", width=2.5),
            marker=dict(size=6, color="#18365E"),
            hovertemplate="%{theta}: %{r:.1f}/100<extra></extra>",
        )
    )
    fig.update_layout(
        title="Category Strength Profile",
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100], tickfont=dict(size=10)),
            angularaxis=dict(tickfont=dict(size=11)),
        ),
        showlegend=False,
        margin=dict(l=50, r=50, t=50, b=40),
        height=390,
    )
    return fig


def _build_top_skills_chart(analysis: AnalysisResult) -> go.Figure:
    top_skills = analysis.skills[:12]
    if not top_skills:
        return go.Figure()

    # Reverse so highest-scoring skill renders at the top of horizontal bars.
    ordered = list(reversed(top_skills))
    color_map = {
        "Advanced": "#1B6CA8",
        "Intermediate": "#4BA3C3",
        "Beginner": "#95B8D1",
    }
    colors = [color_map.get(s.proficiency, "#4BA3C3") for s in ordered]

    fig = go.Figure(
        data=go.Bar(
            x=[s.weighted_score for s in ordered],
            y=[s.name for s in ordered],
            orientation="h",
            marker=dict(color=colors),
            customdata=[
                [s.proficiency, s.evidence_level, s.frequency] for s in ordered
            ],
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Weighted Score: %{x:.1f}<br>"
                "Proficiency: %{customdata[0]}<br>"
                "Evidence: %{customdata[1]}<br>"
                "Mentions: %{customdata[2]}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title="Top Detected Skills (Section-Weighted Score)",
        xaxis_title="Weighted Score",
        yaxis_title="",
        margin=dict(l=20, r=20, t=50, b=40),
        height=390,
    )
    return fig


def _render_detected_skills_tab(analysis: AnalysisResult) -> None:
    if not analysis.skills:
        st.info("No skills from the taxonomy were detected in this resume.")
        return

    for category, cat_skills in analysis.skills_by_category.items():
        strength = analysis.category_strengths.get(category, 0.0)
        label = f"{category} — {len(cat_skills)} skill(s) | Strength: {strength:.1f}/100"
        with st.expander(label, expanded=bool(cat_skills)):
            if not cat_skills:
                st.caption("No skills detected in this category.")
                continue
            rows = [
                {
                    "Skill": s.name,
                    "Proficiency": s.proficiency,
                    "Evidence Level": s.evidence_level,
                    "Mentions": s.frequency,
                    "Weighted Score": s.weighted_score,
                    "Years": f"{s.years_experience:g} yrs"
                    if s.years_experience is not None
                    else "-",
                    "Match": ", ".join(s.match_types),
                }
                for s in cat_skills
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def _render_recommendations_tab(recommendation: RecommendationResult) -> None:
    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.subheader("Missing Skills Prioritized")
        if not recommendation.missing_skills:
            st.success(
                "Strong coverage — no key skills are missing for the selected role or job description."
            )
        else:
            priority_filter = st.multiselect(
                "Filter by priority",
                options=["High", "Medium", "Low"],
                default=["High", "Medium", "Low"],
            )
            filtered = [
                m
                for m in recommendation.missing_skills
                if m.priority in priority_filter
            ]
            rows = [
                {
                    "Priority": m.priority,
                    "Skill": m.skill,
                    "Category": m.category,
                    "Source": m.source,
                    "Reason": m.reason,
                    "Learning Resource": m.learning_resource,
                }
                for m in filtered
            ]
            st.dataframe(
                pd.DataFrame(rows),
                use_container_width=True,
                hide_index=True,
            )

    with col_right:
        st.subheader("Co-occurrence Suggestions")
        if not recommendation.co_occurrences:
            st.caption(
                "No additional co-occurrence suggestions triggered for the current skill set."
            )
        else:
            for item in recommendation.co_occurrences:
                st.markdown(
                    f"**{item.suggested_skill}** ({item.category})  \n"
                    f"{item.message}  \n"
                    f"*Resource:* {item.learning_resource}"
                )
                st.divider()

        st.subheader("Improvement Tips")
        if not recommendation.improvement_tips:
            st.caption("Resume structure and evidence look solid.")
        else:
            for tip in recommendation.improvement_tips:
                st.markdown(f"- {tip}")


def main() -> None:
    st.title("Resume Skill Analyzer")
    st.caption(
        "Upload a PDF or DOCX resume to extract categorized skills, evaluate depth, "
        "compare against a target role or job description, and export a PDF report."
    )

    roles = get_role_profiles()
    role_names = list(roles.keys())

    with st.sidebar:
        st.header("Configuration")
        uploaded_file = st.file_uploader(
            "Upload Resume (PDF or DOCX)",
            type=["pdf", "docx"],
            help="Processed in memory only; uploaded files are never saved on the server.",
        )

        use_sample = st.checkbox(
            "Load built-in sample resume & JD",
            value=False,
            help="Quickly test the analyzer using the sample Data Scientist resume and JD.",
        )

        target_role = st.selectbox("Target Job Role", options=role_names, index=1)
        st.caption(roles[target_role]["description"])

        default_jd = ""
        if use_sample:
            _, _, default_jd = _load_sample_files()

        jd_text = st.text_area(
            "Optional Job Description",
            value=default_jd,
            height=180,
            placeholder="Paste a job description here to compare required skills directly...",
        )

        use_fuzzy = st.checkbox(
            "Enable fuzzy matching (rapidfuzz)",
            value=True,
            help="Catches minor typos or spacing differences alongside exact PhraseMatcher matches.",
        )

        st.divider()
        st.caption(
            "Privacy: Your resume is parsed strictly in memory and discarded after the session."
        )

    file_bytes: bytes | None = None
    filename = ""

    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        filename = uploaded_file.name
    elif use_sample:
        sample_bytes, sample_name, _ = _load_sample_files()
        if sample_bytes:
            file_bytes = sample_bytes
            filename = sample_name

    if not file_bytes:
        st.info(
            "Upload a PDF or DOCX resume in the sidebar, or check **Load built-in sample resume & JD** to see a live walkthrough."
        )
        return

    try:
        parsed = parse_resume_bytes(file_bytes, filename)
    except ResumeParseError as err:
        st.error(str(err))
        return

    extractor = get_extractor()
    extracted = extractor.extract(parsed, use_fuzzy=use_fuzzy)
    analysis = analyze_skills(extracted)
    recommendation = recommend_skills(
        analysis=analysis,
        target_role=target_role,
        extractor=extractor,
        job_description=jd_text,
    )

    # Executive metrics + PDF download button
    m1, m2, m3, m4, m5 = st.columns([1, 1, 1, 1, 1.1])
    m1.metric("Role Match", f"{recommendation.role_match_score:.1f}%")
    m2.metric("Overall Skill Score", f"{analysis.overall_score:.1f}/100")
    m3.metric(
        "Detected Skills",
        f"{analysis.total_unique_skills}",
        delta=f"{analysis.total_mentions} mentions",
        delta_color="off",
    )
    jd_display = (
        f"{recommendation.jd_match_score:.1f}%"
        if recommendation.jd_match_score is not None
        else "N/A"
    )
    m4.metric("JD Match", jd_display)

    pdf_bytes = generate_pdf_report(filename, analysis, recommendation)
    with m5:
        st.write("")
        st.download_button(
            label="Download PDF Report",
            data=pdf_bytes,
            file_name=f"skill_report_{Path(filename).stem}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

    st.divider()

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.plotly_chart(
            _build_radar_chart(analysis.category_strengths),
            use_container_width=True,
        )
    with chart_col2:
        if analysis.skills:
            st.plotly_chart(
                _build_top_skills_chart(analysis),
                use_container_width=True,
            )
        else:
            st.info("Top skills bar chart will appear once skills are detected.")

    tab1, tab2, tab3 = st.tabs(
        [
            "Detected Skills by Category",
            "Missing Skills & Recommendations",
            "Parsed Resume Sections",
        ]
    )
    with tab1:
        _render_detected_skills_tab(analysis)
    with tab2:
        _render_recommendations_tab(recommendation)
    with tab3:
        st.caption(
            f"Parsed {parsed.page_count} page(s) ({parsed.file_type.upper()}). "
            "Section weights: Experience (2.0x), Projects (1.5x), Skills/Education (1.0x)."
        )
        for sec_name in ("skills", "projects", "experience", "education", "other"):
            content = parsed.sections.get(sec_name, "")
            with st.expander(sec_name.title(), expanded=(sec_name == "skills")):
                if content:
                    st.text(content)
                else:
                    st.caption("No content detected under this section.")


if __name__ == "__main__":
    main()
