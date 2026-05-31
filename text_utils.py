def dedupe_strings(values: list[str]) -> list[str]:
    unique_values: list[str] = []
    seen_values: set[str] = set()
    for value in values:
        normalized_value = value.strip()
        if not normalized_value:
            continue
        lowercase_value = normalized_value.lower()
        if lowercase_value in seen_values:
            continue
        seen_values.add(lowercase_value)
        unique_values.append(normalized_value)
    return unique_values


def first_sentence(text: str) -> str:
    normalized_text = " ".join(text.strip().split())
    if not normalized_text:
        return ""

    for separator in (". ", "? ", "! "):
        if separator in normalized_text:
            return normalized_text.split(separator, 1)[0].strip().rstrip(".?!")

    return normalized_text.rstrip(".?!")
