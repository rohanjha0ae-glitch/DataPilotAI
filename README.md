# DataPilot AI

**AI-Powered Data Quality, SQL Exploration & Verified Training Data Assistant**

DataPilot AI is a Python and Streamlit application that profiles uploaded CSV datasets, enables read-only SQL exploration via DuckDB, generates grounded natural-language insights and data-quality recommendations using Google Gemini, validates synthetic training examples with Pydantic, and fact-checks numeric claims against real dataset statistics.

---

## Features

- **One-Click Sample & CSV Upload:** Upload any CSV file or load the bundled `sample_data/sales.csv` dataset with resilient parsing and empty/malformed CSV handling.
- **Automated Dataset Profiling:** Computes row/column counts, memory usage, duplicate rows, missing cell counts/percentages, data types, and unique counts (with safe fallbacks for unhashable columns).
- **Interactive Visualizations (Altair):** Missing-values bar chart, numeric distribution histograms with summary metrics (`Mean`, `Median`, `Min`, `Max`), categorical top-15 value counts, numeric correlation heatmap, and training-verification breakdown.
- **Read-Only DuckDB SQL Explorer:** Runs single-statement `SELECT` queries in an isolated in-memory DuckDB connection (`enable_external_access = false`, 1,000-row result cap) with preset queries and CSV export.
- **Grounded AI Analysis & Recommendations:** Uses Google Gemini (`google-genai`) with verified dataset statistics, retry/backoff for `429`/`503` errors, natural-language Q&A, prioritized data-quality recommendations, and statistical fact-checking.
- **Verified Training Data Generator:** Produces Pydantic-validated (`TrainingDataset` / `TrainingExample`) synthetic Q&A pairs, strips markdown fences, filters invalid items and near-duplicates, verifies answers against actual DataFrame statistics, and exports JSON/CSV.
- **Downloadable Reports:** Export column quality tables (CSV) or full session reports (Markdown and JSON) including quality flags and AI outputs.

---

## Architecture

```mermaid
flowchart TD
    User["User (Streamlit UI — app.py)"] -->|"Upload CSV or Load Sample"| Loader["src/profiler.py<br/>load_csv_dataframe & profile_dataset"]
    Loader -->|"DataFrame & Verified Profile"| UI["Dashboard Tabs<br/>Overview, Visualizations, Preview"]
    Loader -->|"In-Memory Table: dataset"| SQL["src/sql_engine.py<br/>Read-Only DuckDB (SELECT, <=1000 rows)"]
    Loader -->|"Profile + 5 Sample Rows"| AI["src/ai_engine.py<br/>Gemini Q&A & Quality Recommendations"]
    Loader -->|"Verified Stats + 5 Sample Rows"| Gen["src/data_generator.py<br/>Synthetic Training Data Generator"]
    Gen -->|"JSON Parse & Deduplication"| Schema["src/schemas.py<br/>Pydantic Validation"]
    AI -->|"Answer Fact-Check"| Verifier["src/answer_verifier.py<br/>Verified / Unsupported / Needs Review"]
    Schema --> Verifier
    Loader --> Reports["src/report_builder.py<br/>Markdown, JSON & CSV Exports"]
    AI --> Reports
```

---

## Tech Stack

| Technology | Purpose |
|---|---|
| Python 3.13 | Core application & testing |
| Streamlit | Interactive multi-tab dashboard |
| Altair | Histograms, bar charts & correlation heatmap |
| Pandas | Dataset loading & statistical profiling |
| DuckDB | Isolated in-memory SQL querying |
| Google Gemini API (`google-genai`) | AI analysis, recommendations & training-data generation |
| Pydantic | Strict schema validation (`extra="forbid"`) |
| Pytest | Automated unit & edge-case test suite |

---

## Project Structure

```text
DataPilotAI/
├── app.py
├── pytest.ini
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── .streamlit/
│   └── config.toml
├── sample_data/
│   └── sales.csv
├── scripts/
│   ├── manual_ai_analysis.py
│   └── manual_gemini_check.py
├── src/
│   ├── __init__.py
│   ├── profiler.py
│   ├── sql_engine.py
│   ├── ai_engine.py
│   ├── answer_verifier.py
│   ├── data_generator.py
│   ├── schemas.py
│   └── report_builder.py
└── tests/
    ├── test_ai_engine.py
    ├── test_answer_verifier.py
    ├── test_data_generator.py
    ├── test_profiler.py
    ├── test_report_builder.py
    ├── test_schemas.py
    └── test_sql_engine.py
```

---

## Local Installation & Usage

### 1. Clone the repository

```bash
git clone https://github.com/rohanjha0ae-glitch/DataPilotAI.git
cd DataPilotAI
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Copy `.env.example` to `.env` and add your Gemini API key:

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

> Never commit `.env` or `.streamlit/secrets.toml` to GitHub. Both are excluded in `.gitignore`.

### 5. Run the dashboard

```bash
streamlit run app.py
```

---

## Running Tests

Run the automated test suite (`51` unit and edge-case tests):

```bash
pytest -v
```

---

## Deploying to Streamlit Community Cloud

1. Push your latest `main` branch to GitHub (verify `.env` is untracked).
2. Go to [share.streamlit.io](https://share.streamlit.io) and connect `rohanjha0ae-glitch/DataPilotAI` with main file `app.py`.
3. Under **App settings -> Secrets**, add:

```toml
GEMINI_API_KEY = "your_gemini_api_key_here"
GEMINI_MODEL = "gemini-3.5-flash-lite"
```

4. Deploy — `src/ai_engine.py` automatically falls back to `st.secrets` when `.env` is not present.

---

## Answer Verification & Limitations

Every generated training example (and natural-language AI query in the dashboard) is assigned one of three conservative verification statuses by `src/answer_verifier.py`:

- **Verified:** Checked numeric claims match independently calculated DataFrame statistics.
- **Unsupported:** Checked numeric claims conflict with actual DataFrame statistics.
- **Needs Review:** Qualitative recommendations or multi-part claims outside rule-based numeric checks.

**Current Limitations:**
- AI analysis and training-data generation require a valid Gemini API key and available quota.
- Only the first 5 sample rows plus verified summary statistics are sent to Gemini to keep prompts bounded.
- Rule-based verification covers numeric dataset statistics and is not a full semantic fact-checker.

---

## Screenshots & Demo

> Add screenshots (`docs/screenshots/`) and a short demo GIF/video link here after deploying your live Streamlit app.

---

## Author

**Rohan Kumar Jha**  
B.Tech – Artificial Intelligence and Robotics  
Madhav Institute of Technology & Science (MITS)

- GitHub: https://github.com/rohanjha0ae-glitch
- LinkedIn: https://www.linkedin.com/in/rohan-kumar-jha-in20/
