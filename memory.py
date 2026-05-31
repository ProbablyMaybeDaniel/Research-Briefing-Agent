import json
import os
from datetime import datetime, timezone


DOTENV_PATH = ".env"
SESSIONS_PATH = "sessions.json"


def load_dotenv_file(file_path: str = DOTENV_PATH) -> None:
    if not os.path.exists(file_path):
        return

    with open(file_path, "r", encoding="utf-8") as dotenv_file:
        for raw_line in dotenv_file:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue

            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


def normalize_question(text: str) -> str:
    return " ".join(text.strip().lower().split())


def load_sessions(file_path: str = SESSIONS_PATH) -> list[dict]:
    if not os.path.exists(file_path):
        return []

    with open(file_path, "r", encoding="utf-8") as sessions_file:
        try:
            sessions = json.load(sessions_file)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"{file_path} contains invalid JSON: {exc.msg}") from exc

    if not isinstance(sessions, list):
        raise RuntimeError(f"{file_path} must contain a JSON array of saved sessions")

    normalized_sessions = []
    for session in sessions:
        if isinstance(session, dict):
            normalized_sessions.append(session)

    return normalized_sessions


def save_sessions(sessions: list[dict], file_path: str = SESSIONS_PATH) -> None:
    with open(file_path, "w", encoding="utf-8") as sessions_file:
        json.dump(sessions, sessions_file, indent=2)
        sessions_file.write("\n")


def find_saved_session(sessions: list[dict], research_question: str) -> dict | None:
    normalized_question = normalize_question(research_question)
    for session in reversed(sessions):
        session_question = session.get("question")
        session_output = session.get("output")
        if not isinstance(session_question, str) or not isinstance(session_output, dict):
            continue
        if normalize_question(session_question) == normalized_question:
            return session_output

    return None


def save_session_output(sessions: list[dict], research_question: str, output: dict) -> None:
    sessions.append(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "question": research_question,
            "output": output,
        }
    )
    save_sessions(sessions)
