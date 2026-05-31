import json
import sys
import urllib.error
import urllib.request


OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "gemma3:4b"
# RESEARCH_QUESTION = "What are the main policy challenges and opportunities of using AI tutors in higher education over the next three years?"


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python main.py \"your research question\"", file=sys.stderr)
        return 1

    research_question = " ".join(sys.argv[1:]).strip()
    if not research_question:
        print("Research question cannot be empty.", file=sys.stderr)
        return 1

    payload = {
        "model": MODEL_NAME,
        "prompt": research_question,
        "stream": False,
    }
    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        print(f"Ollama returned HTTP {exc.code}: {detail}", file=sys.stderr)
        return 1
    except urllib.error.URLError as exc:
        print(f"Failed to reach Ollama at {OLLAMA_URL}: {exc}", file=sys.stderr)
        return 1

    print(body.get("response", ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())