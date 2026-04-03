from __future__ import annotations

from google import genai
from google.genai import types

from app.settings import Settings


class LLMClient:
    def __init__(self, *, settings: Settings):
        self.settings = settings
        self._client = None
        if settings.gemini_api_key:
            self._client = genai.Client(api_key=settings.gemini_api_key)

    def generate_answer(self, *, system_prompt: str, user_prompt: str) -> str:
        if self._client is None:
            raise RuntimeError("GEMINI_API_KEY is not set.")

        response = self._client.models.generate_content(
            model=self.settings.gemini_model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=self.settings.gemini_temperature,
            ),
        )
        return response.text or ""