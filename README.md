# Research-Briefing-Agent
Give it a topic, it autonomously searches, reads, and synthesizes a structured briefing with sources (like a personal analyst)

## Video Demo
https://youtu.be/G6N1-lv1K6s

## Run locally with Ollama

This project currently contains a basic Ollama connection test in `main.py`.

The codebase is now split into focused modules:

- `main.py` handles CLI parsing and pipeline orchestration
- `planner.py` generates sub-questions
- `searcher.py` runs Tavily retrieval
- `synthesizer.py` turns retrieved evidence into a briefing report
- `critic.py` scores confidence and identifies gaps
- `memory.py` loads `.env` and persists `sessions.json`

For demo-ready terminal output, the CLI now uses the `rich` library by default. Use `--json` if you want raw machine-readable output.

### Prerequisites

- Python 3 installed
- Ollama installed
- The `gemma3:4b` model pulled locally
- A Tavily API key in `.env` or exported as `TAVILY_API_KEY`

Create or edit `.env` in the project root:

```dotenv
TAVILY_API_KEY=tvly-your-key
```

Or set it in PowerShell:

```powershell
$env:TAVILY_API_KEY = "tvly-your-key"
```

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

The CLI uses `argparse`, so `python main.py "your question here"` remains the standard interface.

Example:

```powershell
py .\main.py "What are the risks and benefits of AI pedagogical tools in CS1 computing education courses?"
py .\main.py --json "What are the risks and benefits of AI pedagogical tools in CS1 computing education courses?"
```

The script now performs five stages in sequence:

- first it decomposes the research question into 3-4 focused sub-questions
- then it searches each sub-question with Tavily and stores the retrieved results
- then it synthesizes a structured briefing report from those retrieved results
- then it runs a critic step that scores confidence and highlights evidence gaps
- then it returns the full pipeline output as JSON

Each successful run is also saved to `sessions.json` with a timestamp, the original question, and the full JSON output. When the same question is asked again, the script reuses the saved session instead of repeating the planning, search, and synthesis steps.

All external API calls now use retry-aware error handling. Tavily failures degrade gracefully into limited-evidence placeholders so the pipeline can still produce a report.

The final critic step adds a trustworthiness review with a `confidence` score from 1 to 10, plus lists of `gaps` and `unverified_claims`.

Expected output shape:

```json
{
	"research_question": "What are the risks and benefits of AI tutors in higher education?",
	"plan": {
		"sub_questions": [
			"...",
			"...",
			"..."
		]
	},
	"research": {
		"search_results": [
			{
				"sub_question": "...",
				"query": "...",
				"answer": "...",
				"results": [
					{
						"title": "...",
						"url": "https://...",
						"content": "...",
						"score": 0.0
					}
				]
			}
		]
	},
	"briefing": {
		"title": "...",
		"summary": "...",
		"sections": [
			{
				"sub_question": "...",
				"insight": "..."
			}
		],
		"key_points": [
			"...",
			"...",
			"..."
		],
		"open_questions": [
			"...",
			"..."
		]
	},
	"critic": {
		"confidence": 7,
		"gaps": [
			"..."
		],
		"unverified_claims": [
			"..."
		]
	}
}
```
