# Resume Skill Analyzer

A Python NLP application that parses PDF and DOCX resumes in memory, extracts and categorizes technical and soft skills, scores proficiency and category depth, compares the candidate against target roles or pasted job descriptions, and exports a downloadable PDF report.

## Features

- **In-Memory Resume Parsing (`src/parser.py`)**: Extracts text from PDFs (`PyMuPDF`) and Word documents (`python-docx`, including table layouts) without writing uploaded files to disk. Segments content into `Skills`, `Projects`, `Experience`, `Education`, and `Other`, with explicit errors for corrupt files, empty documents, and scanned/image-only PDFs.
- **Hybrid Skill Extraction (`src/extractor.py`)**: Uses a 547-skill taxonomy (`data/skills.json`) across 7 categories with aliases (e.g., `JS` -> `JavaScript`, `ReactJS` -> `React`). Combines `spaCy` `PhraseMatcher` (with longest-span overlap resolution and short-token ambiguity guards) and `rapidfuzz` fuzzy matching, weighted by section (`Experience` 2.0x, `Projects` 1.5x, `Skills`/`Education` 1.0x).
- **Skill Analysis (`src/analyzer.py`)**: Computes per-skill frequency, evidence tier (`listed only`, `used in project`, `used in experience`), explicit years of experience when stated nearby, estimated proficiency (`Beginner`, `Intermediate`, `Advanced`), category strength scores (0–100), and an overall score.
- **Gap Analysis & Recommendations (`src/recommender.py`)**: Compares detected skills against 6 weighted role profiles (`data/role_profiles.json`) and/or a pasted job description via set difference, surfaces co-occurrence suggestions (e.g., `Python + Pandas + SQL -> Power BI`), and assigns `High`/`Medium`/`Low` priority with learning resources.
- **Interactive Dashboard & PDF Export (`app.py`, `src/report.py`)**: Streamlit UI with Plotly radar and bar charts, categorized skill tables, filterable missing-skill roadmaps, and one-click PDF report download.
- **Evaluation Harness (`evaluate.py`)**: Benchmarks precision, recall, and F1 against manually labeled resumes (`data/labels.json`), comparing dictionary-only matching against dictionary + fuzzy matching.

## Project Structure

```text
resume-skill-analyzer/
├── app.py                   # Streamlit dashboard
├── evaluate.py              # Precision / Recall / F1 evaluation script
├── requirements.txt
├── README.md
├── data/
│   ├── skills.json          # 547 skills with categories, aliases, and resources
│   ├── role_profiles.json   # 6 target role profiles with demand weights (0-1)
│   └── labels.json          # Labeled resumes for evaluation
├── samples/
│   ├── sample_resume.pdf    # Sample PDF resume for testing
│   ├── sample_resume.docx   # Sample DOCX resume for testing
│   └── sample_jd.txt        # Sample Data Scientist job description
├── src/
│   ├── __init__.py
│   ├── parser.py            # PDF/DOCX extraction and section splitting
│   ├── extractor.py         # spaCy PhraseMatcher + rapidfuzz skill detector
│   ├── analyzer.py          # Evidence, proficiency, and category scoring
│   ├── recommender.py       # Role/JD gap analysis and co-occurrence rules
│   └── report.py            # In-memory PDF report builder (fpdf2)
└── tests/
    ├── test_parser.py
    ├── test_extractor.py
    ├── test_analyzer.py
    ├── test_recommender.py
    └── test_report.py
```

## Architecture

```text
  Uploaded Resume (PDF / DOCX bytes in memory)
                      |
                      v
             [ src/parser.py ]
     PyMuPDF / python-docx + Section Splitter
      (Skills, Projects, Experience, Education)
                      |
                      v
            [ src/extractor.py ]
    spaCy PhraseMatcher + rapidfuzz + Section Weights
                      |
         +------------+------------+
         |                         |
         v                         v
  [ src/analyzer.py ]     [ Optional JD Text ]
  Proficiency, Evidence,           |
  Years, Category Scores           |
         |                         |
         +------------+------------+
                      |
                      v
           [ src/recommender.py ]
   Role Profiles + JD Diff + Co-occurrence Rules
                      |
         +------------+------------+
         |                         |
         v                         v
     [ app.py ]            [ src/report.py ]
  Streamlit + Plotly     Downloadable PDF Report
```

## Setup

```bash
cd resume-skill-analyzer
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

### Run the Streamlit App

```bash
streamlit run app.py
```

Then either upload your own `.pdf`/`.docx` resume (or `samples/sample_resume.pdf`), pick a target role, optionally paste `samples/sample_jd.txt`, and download the generated PDF report. You can also tick **Load built-in sample resume & JD** in the sidebar for an instant walkthrough.

### Run the Evaluation Script

```bash
python evaluate.py
```

This runs both `Dictionary-Only` and `Dictionary + Fuzzy` modes over `data/labels.json` and prints per-resume and micro/macro Precision, Recall, and F1.

### Run Unit Tests

```bash
pytest -v
```

## Live Deployment

### Option 1: Streamlit Community Cloud (Recommended, Free)

1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, select your repository, branch `main`, and main file path `app.py`.
4. Click **Deploy**. Streamlit Cloud reads `requirements.txt` and `.streamlit/config.toml` automatically.

### Option 2: Render

1. Push this repository to GitHub.
2. On [render.com](https://render.com), choose **New -> Blueprint** (uses `render.yaml`) or **New -> Web Service** with:
   - Build command: `pip install -r requirements.txt`
   - Start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`

### Option 3: Docker

```bash
docker build -t resume-skill-analyzer .
docker run -p 8501:8501 resume-skill-analyzer
```

## Screenshots

> Add screenshots from a local run of `streamlit run app.py` here for project documentation/report submission:

- `docs/screenshots/dashboard_overview.png` — KPI metrics, Category Strength Radar Chart, and Top Skills Bar Chart.
- `docs/screenshots/missing_skills_table.png` — Prioritized Missing Skills table, Co-occurrence suggestions, and Improvement tips.
- `docs/screenshots/detected_skills_categories.png` — Categorized skill tables with proficiency and evidence levels.

## Future Extensions

1. **Custom NER Model**: Train a spaCy NER model on annotated resume spans to capture emerging tools and frameworks not yet listed in `skills.json`.
2. **LLM-Generated Feedback**: Optionally pass the structured `AnalysisResult` and `RecommendationResult` to an LLM to rewrite weak bullet points with stronger action verbs and quantified impact.
3. **Multi-Resume Ranking**: Accept a batch of resumes against a single job description and rank candidates in a recruiter comparison table by weighted skill match and evidence depth.
