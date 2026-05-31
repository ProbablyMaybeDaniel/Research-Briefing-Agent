import os

from llm_client import post_json


TAVILY_SEARCH_URL = "https://api.tavily.com/search"
TAVILY_API_KEY_ENV_VAR = "TAVILY_API_KEY"
TAVILY_MAX_RESULTS = 3
TAVILY_HTTP_RETRIES = 3


def get_tavily_api_key() -> str:
    api_key = os.environ.get(TAVILY_API_KEY_ENV_VAR, "").strip()
    if not api_key:
        raise RuntimeError(
            f"Set the {TAVILY_API_KEY_ENV_VAR} environment variable before running Tavily search."
        )
    return api_key


def validate_search_results(search_results: object, expected_sub_questions: list[str]) -> list[dict]:
    if not isinstance(search_results, list) or len(search_results) != len(expected_sub_questions):
        raise ValueError("research.search_results must contain one entry for each generated sub-question")

    normalized_results: list[dict] = []
    for expected_sub_question, search_result in zip(expected_sub_questions, search_results):
        if not isinstance(search_result, dict):
            raise ValueError("each research.search_results entry must be an object")

        sub_question = search_result.get("sub_question")
        if sub_question != expected_sub_question:
            raise ValueError("research.search_results sub_question values must exactly match the generated plan")

        query = search_result.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("research.search_results query must be a non-empty string")

        results = search_result.get("results")
        if not isinstance(results, list):
            raise ValueError("research.search_results results must be an array")

        normalized_source_results = []
        for source in results:
            if not isinstance(source, dict):
                raise ValueError("each Tavily result must be an object")

            title = source.get("title")
            url = source.get("url")
            content = source.get("content")

            if not isinstance(title, str) or not title.strip():
                raise ValueError("each Tavily result title must be a non-empty string")
            if not isinstance(url, str) or not url.strip():
                raise ValueError("each Tavily result url must be a non-empty string")
            if not isinstance(content, str):
                raise ValueError("each Tavily result content must be a string")

            normalized_source: dict[str, object] = {
                "title": title,
                "url": url,
                "content": content,
            }

            score = source.get("score")
            if score is not None:
                if not isinstance(score, (int, float)):
                    raise ValueError("each Tavily result score must be numeric when present")
                normalized_source["score"] = float(score)

            normalized_source_results.append(normalized_source)

        normalized_search_result = {
            "sub_question": sub_question,
            "query": query,
            "results": normalized_source_results,
        }

        answer = search_result.get("answer")
        if answer is not None:
            if not isinstance(answer, str):
                raise ValueError("research.search_results answer must be a string when present")
            normalized_search_result["answer"] = answer

        normalized_results.append(normalized_search_result)

    return normalized_results


def normalize_tavily_search_response(sub_question: str, response_body: dict) -> dict:
    query = response_body.get("query")
    normalized_query = query if isinstance(query, str) and query.strip() else sub_question

    raw_results = response_body.get("results")
    if not isinstance(raw_results, list):
        raise RuntimeError("Tavily returned an invalid results payload")

    normalized_results = []
    for raw_result in raw_results[:TAVILY_MAX_RESULTS]:
        if not isinstance(raw_result, dict):
            continue

        title = raw_result.get("title")
        url = raw_result.get("url")
        content = raw_result.get("content")
        if not isinstance(title, str) or not title.strip():
            continue
        if not isinstance(url, str) or not url.strip():
            continue
        if not isinstance(content, str):
            content = ""

        normalized_result: dict[str, object] = {
            "title": title.strip(),
            "url": url.strip(),
            "content": content.strip(),
        }

        score = raw_result.get("score")
        if isinstance(score, (int, float)):
            normalized_result["score"] = round(float(score), 4)

        normalized_results.append(normalized_result)

    normalized_search_result = {
        "sub_question": sub_question,
        "query": normalized_query,
        "results": normalized_results,
    }

    answer = response_body.get("answer")
    if isinstance(answer, str) and answer.strip():
        normalized_search_result["answer"] = answer.strip()

    return normalized_search_result


def search_sub_question(sub_question: str, tavily_api_key: str) -> dict:
    payload = {
        "query": sub_question,
        "topic": "general",
        "search_depth": "basic",
        "max_results": TAVILY_MAX_RESULTS,
        "include_answer": "basic",
        "include_usage": True,
    }
    response_body = post_json(
        TAVILY_SEARCH_URL,
        payload,
        headers={"Authorization": f"Bearer {tavily_api_key}"},
        timeout=60,
        service_name="Tavily",
        max_retries=TAVILY_HTTP_RETRIES,
    )
    return normalize_tavily_search_response(sub_question, response_body)


def build_tavily_fallback_result(sub_question: str, error_message: str) -> dict:
    return {
        "sub_question": sub_question,
        "query": sub_question,
        "answer": (
            "Tavily search failed for this sub-question. "
            f"Proceeding with limited evidence. Error: {error_message}"
        ),
        "results": [],
    }


def search_sub_questions(sub_questions: list[str]) -> list[dict]:
    tavily_api_key = get_tavily_api_key()
    search_results = []
    for sub_question in sub_questions:
        try:
            search_results.append(search_sub_question(sub_question, tavily_api_key))
        except RuntimeError as exc:
            search_results.append(build_tavily_fallback_result(sub_question, str(exc)))
    return validate_search_results(search_results, sub_questions)
