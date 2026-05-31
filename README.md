# Research-Briefing-Agent
Give it a topic, it autonomously searches, reads, and synthesizes a structured briefing with sources (like a personal analyst)

## Run locally with Ollama

This project currently contains a basic Ollama connection test in `main.py`.

### Prerequisites

- Python 3 installed
- Ollama installed
- The `gemma3:4b` model pulled locally

### Start Ollama

Make sure the Ollama app or local server is running on `http://localhost:11434`.

If needed, pull the model:

```powershell
ollama pull gemma3:4b
```

You can confirm it is available with:

```powershell
ollama list
```

### Run the script

From the project folder, run:

```powershell
python .\main.py "What are the risks and benefits of AI tutors in higher education?"
```

Or with the Python launcher on Windows:

```powershell
py .\main.py "What are the risks and benefits of AI tutors in higher education?"
```

The script sends your question to the local Ollama API and prints the raw model response.
