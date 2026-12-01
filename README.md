# Verity AI - Document Contradiction Detector

A Streamlit application that extracts claims from PDFs, retrieves related statements across documents, classifies potential conflicts, verifies the findings, and exports reports.

## Requirements
- Python 3.11 recommended
- Ollama installed and running
- The configured Ollama model available locally (default in this project: `qwen2.5:3b`)

## Windows setup
Open PowerShell in this folder and run:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, run this in the same terminal and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

Check Ollama and the configured model:

```powershell
ollama list
```

If `qwen2.5:3b` is missing:

```powershell
ollama pull qwen2.5:3b
```

Start the app:

```powershell
python -m streamlit run app.py
```

Open `http://localhost:8501` if the browser does not open automatically.

## Run tests

```powershell
python -m unittest discover -s tests -v
```

See `FIXES_AND_TEST_STATUS.txt` for the exact validation results and known evaluation-suite limitations.
