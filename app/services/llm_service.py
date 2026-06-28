from groq import Groq
import json
from app.utils.json_parser import safe_parse
from app.core.config import settings

client = Groq(
    api_key=settings.GROQ_API_KEY
)

class GroqLLMService:

    @staticmethod
    def parse_resume(resume_text: str):

        prompt = f"""
You are a strict resume parsing engine.

Return ONLY valid JSON.
Do NOT include explanations, markdown, or extra text.

Follow this schema exactly:

{{
  "name": "",
  "email": "",
  "phone": "",
  "summary": "",
  "skills": [
    {{ "name": "" }}
  ],
  "education": [
    {{
      "degree": "",
      "field_of_study": "",
      "institution": "",
      "start_date": "",
      "end_date": ""
    }}
  ],
  "experience": [
    {{
      "company": "",
      "job_title": "",
      "start_date": "",
      "end_date": "",
      "description": ""
    }}
  ],
  "projects": [
    {{
      "name": "",
      "description": "",
      "technologies": []
    }}
  ]
}}

Rules:
Return ONLY valid JSON.

Do not wrap in markdown.
Do not include extra keys.
Do not hallucinate missing fields.
Use null for missing values.
Keep skills normalized.

Output must strictly follow schema.


Resume:
{resume_text}
"""

        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                 {"role": "system", "content": "You extract structured resume data."},
                {"role": "user", "content": prompt}
            ],
            temperature=0
        )

        content = response.choices[0].message.content

        if not content:
            raise ValueError("Empty response from LLM")

        return safe_parse(content)


#  @staticmethod
#     def fix_json(broken_prompt: str):

#         return client.chat.completions.create(
#             model="llama-3.1-70b-versatile",
#             messages=[
#                 {"role": "system", "content": "Fix JSON only."},
#                 {"role": "user", "content": broken_prompt}
#             ],
#             temperature=0
#         ).choices[0].message.content