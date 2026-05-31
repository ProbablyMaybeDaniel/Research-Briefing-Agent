import json
import urllib.error
import urllib.request


OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "gemma3:4b"
MAX_JSON_RETRIES = 3
MAX_HTTP_RETRIES = 3


def is_retryable_http_error(exc: urllib.error.HTTPError) -> bool:
    return exc.code == 429 or 500 <= exc.code < 600


def post_json(
    url: str,
    payload: dict,
    *,
    headers: dict[str, str] | None = None,
    timeout: int = 120,
    service_name: str,
    max_retries: int = MAX_HTTP_RETRIES,
) -> dict:
    request_headers = {"Content-Type": "application/json"}
    if headers:
        request_headers.update(headers)

    last_error: str | None = None
    body = ""

    for attempt in range(1, max_retries + 1):
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=request_headers,
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = response.read().decode("utf-8")
            break
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            last_error = f"{service_name} returned HTTP {exc.code}: {detail}"
            if attempt == max_retries or not is_retryable_http_error(exc):
                raise RuntimeError(last_error) from exc
        except urllib.error.URLError as exc:
            last_error = f"Failed to reach {service_name}: {exc}"
            if attempt == max_retries:
                raise RuntimeError(last_error) from exc

    if not body:
        raise RuntimeError(last_error or f"{service_name} did not return a response body")

    try:
        parsed_body = json.loads(body)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"{service_name} returned invalid JSON: {exc.msg}") from exc

    if not isinstance(parsed_body, dict):
        raise RuntimeError(f"{service_name} returned a non-object JSON payload")

    return parsed_body


def extract_json_text(response_text: str) -> str:
    candidate = response_text.strip()
    if candidate.startswith("```"):
        lines = candidate.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        candidate = "\n".join(lines).strip()

    start = candidate.find("{")
    end = candidate.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("response did not contain a JSON object")

    return candidate[start : end + 1]


def validate_string_list(value: object, field_name: str, min_items: int, max_items: int) -> list[str]:
    if not isinstance(value, list) or not min_items <= len(value) <= max_items:
        raise ValueError(f"{field_name} must contain {min_items} to {max_items} items")
    if not all(isinstance(item, str) and item.strip() for item in value):
        raise ValueError(f"{field_name} items must be non-empty strings")
    return value


def validate_question_field(payload: dict, research_question: str) -> None:
    question = payload.get("research_question")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("research_question must be a non-empty string")
    if question != research_question:
        raise ValueError("research_question must exactly match the user's question")


def parse_model_json(response_text: str, research_question: str, validator) -> dict:
    json_text = extract_json_text(response_text)
    try:
        payload = json.loads(json_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc.msg}") from exc

    return validator(payload, research_question)


def call_model_with_retries(prompt_builder, research_question: str, validator) -> dict:
    retry_feedback = None
    previous_response = None

    for _ in range(MAX_JSON_RETRIES):
        request_payload = {
            "model": MODEL_NAME,
            "prompt": prompt_builder(research_question, retry_feedback, previous_response),
            "stream": False,
        }
        body = post_json(
            OLLAMA_URL,
            request_payload,
            timeout=120,
            service_name=f"Ollama at {OLLAMA_URL}",
            max_retries=MAX_HTTP_RETRIES,
        )

        raw_response = body.get("response", "")

        try:
            return parse_model_json(raw_response, research_question, validator)
        except ValueError as exc:
            retry_feedback = str(exc)
            previous_response = raw_response

    raise RuntimeError(
        "Model did not return valid JSON after "
        f"{MAX_JSON_RETRIES} attempts. Last validation error: {retry_feedback}"
    )
