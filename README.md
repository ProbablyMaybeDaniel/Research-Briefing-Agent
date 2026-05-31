# Research-Briefing-Agent
Give it a topic, it autonomously searches, reads, and synthesizes a structured briefing with sources (like a personal analyst)

## Run locally with Ollama

This project currently contains a basic Ollama connection test in `main.py`.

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

The script now performs four stages in sequence:

- first it decomposes the research question into 3-4 focused sub-questions
- then it searches each sub-question with Tavily and stores the retrieved results
- then it synthesizes a structured briefing report from those retrieved results
- then it returns the full pipeline output as JSON

Both LLM steps use strict JSON prompt templates, validate the response, and retry automatically if the model returns malformed output.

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
	}
}
```
