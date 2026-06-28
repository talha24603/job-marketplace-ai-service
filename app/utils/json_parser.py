import json
import re


def safe_parse(content: str):
    try:
        return json.loads(content)

    except json.JSONDecodeError:

        content = content.replace("```json", "")
        content = content.replace("```", "")

        match = re.search(r"\{.*\}", content, re.DOTALL)

        if not match:
            raise ValueError("No JSON found")

        return json.loads(match.group())