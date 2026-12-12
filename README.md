\# DataPilot AI



\*\*AI-Powered Data Quality \& Training Data Assistant\*\*



DataPilot AI is a Python-based application that helps users inspect datasets, explore data using SQL, generate AI-powered insights, and create structured training examples with automated validation.



\## Features



\- \*\*Dataset Profiling:\*\* Analyze rows, columns, missing values, duplicate rows, data types, and unique values.

\- \*\*SQL Explorer:\*\* Query uploaded datasets using DuckDB.

\- \*\*AI-Powered Analysis:\*\* Ask questions about datasets using Google Gemini.

\- \*\*Training Data Generation:\*\* Generate structured question-answer examples from dataset information.

\- \*\*Schema Validation:\*\* Validate generated examples using Pydantic.

\- \*\*Answer Verification:\*\* Check generated answers against actual dataset statistics and flag unsupported or uncertain claims.

\- \*\*Export:\*\* Download generated training examples in JSON and CSV formats.



\## Tech Stack



| Technology | Purpose |

|---|---|

| Python | Core development |

| Streamlit | Interactive dashboard |

| Pandas | Data processing |

| DuckDB | SQL querying |

| Google Gemini API | AI-powered analysis and generation |

| Pydantic | Structured output validation |

| Pytest | Automated testing |



\## Project Structure



```text

DataPilotAI/

├── app.py

├── requirements.txt

├── .env.example

├── .gitignore

├── README.md

├── src/

│   ├── profiler.py

│   ├── sql\_engine.py

│   ├── ai\_engine.py

│   ├── answer\_verifier.py

│   ├── data\_generator.py

│   └── schemas.py

├── tests/

│   ├── test\_sql\_engine.py

│   ├── test\_answer\_verifier.py

│   ├── test\_data\_generator.py

│   └── test\_schemas.py

└── scripts/

```



\*The structure above is representative; update it if your actual repository differs.\*



\## Installation



\### 1. Clone the repository



```bash

git clone https://github.com/rohanjha0ae-glitch/DataPilotAI.git

cd DataPilotAI

```



\### 2. Create a virtual environment



```bash

python -m venv .venv

```



Activate it on Windows PowerShell:



```powershell

.\\.venv\\Scripts\\Activate.ps1

```



\### 3. Install dependencies



```bash

pip install -r requirements.txt

```



\### 4. Configure the Gemini API



Create a `.env` file in the project root:



```env

GEMINI\_API\_KEY=your\_gemini\_api\_key

GEMINI\_MODEL=gemini-3.5-flash-lite

```



Never commit your `.env` file or expose your API key.



\### 5. Run the application



```bash

streamlit run app.py

```



\## Running Tests



Run the automated test suite:



```bash

python -m pytest -v

```



\## Answer Verification



Generated answers are assigned one of three statuses:



\- \*\*Verified:\*\* The checked claim matches the available dataset evidence.

\- \*\*Unsupported:\*\* The checked claim conflicts with the dataset evidence.

\- \*\*Needs Review:\*\* The claim cannot be reliably verified using the current checks.



Verification is rule-based and currently supports selected dataset statistics. It is not a complete semantic fact-checker.



\## Current Limitations



\- AI features require a valid Gemini API key and available API quota.

\- Answer verification covers selected statistics and does not guarantee the correctness of every natural-language claim.

\- Dataset context supplied to the AI is limited; sample rows should not be treated as the complete dataset.

\- SQL execution is intended for controlled dataset exploration, not as a complete security boundary for arbitrary untrusted queries.



\## Future Improvements



\- Expand semantic answer verification.

\- Add more advanced data-quality checks.

\- Improve dataset visualizations.

\- Add downloadable data-quality reports.

\- Deploy a public demo.

\- Add support for additional AI providers.



\## Author



\*\*Rohan Kumar Jha\*\*



B.Tech – Artificial Intelligence and Robotics



Madhav Institute of Technology \& Science (MITS)



\- GitHub: https://github.com/rohanjha0ae-glitch

\- LinkedIn: https://www.linkedin.com/in/rohan-kumar-jha-in20/



\---



\*Built as a practical project exploring AI-assisted data analysis, data quality, and structured training data generation.\*
