"""Adaptadores concretos de proveedores de LLM (Groq, Gemini, OpenRouter)."""

from src.llm.base import LLMProvider, LLMProviderError


class GroqProvider(LLMProvider):
    """Adapter para Groq Cloud (modelos open-source, tier gratuito)."""

    @classmethod
    def get_default_model(cls) -> str:
        return "openai/gpt-oss-120b"

    @property
    def provider_name(self) -> str:
        return "groq"

    def _call_api(self, system_prompt: str, user_prompt: str, json_mode: bool):
        try:
            from groq import Groq
        except ImportError as e:
            raise LLMProviderError("La librería 'groq' no está instalada. Ejecutá: pip install groq") from e

        client = Groq(api_key=self.api_key, timeout=self.timeout, max_retries=0)
        kwargs = {}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            max_tokens=1200,
            **kwargs,
        )
        content = response.choices[0].message.content or ""
        p_tokens = response.usage.prompt_tokens if response.usage else 0
        c_tokens = response.usage.completion_tokens if response.usage else 0
        return content, p_tokens, c_tokens


class GeminiProvider(LLMProvider):
    """Adapter para Google AI Studio (Gemini) usando el SDK oficial google-genai."""

    _legacy_to_current = {
        "gemini-1.5-flash": "gemini-3.8-flash",
        "gemini-2.0-flash": "gemini-3.8-flash",
    }

    @classmethod
    def get_default_model(cls) -> str:
        return "gemini-3.8-flash"

    @property
    def provider_name(self) -> str:
        return "gemini"

    def _call_api(self, system_prompt: str, user_prompt: str, json_mode: bool):
        model = self._legacy_to_current.get(self.model, self.model)
        try:
            from google import genai
            from google.genai import types
        except ImportError as e:
            raise LLMProviderError("No se encontró el SDK de Gemini. Instalá: pip install google-genai") from e

        client = genai.Client(
            api_key=self.api_key,
            http_options=types.HttpOptions(
                timeout=int(self.timeout * 1000),
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        config_kwargs = {"system_instruction": system_prompt, "temperature": 0.0}
        if json_mode:
            config_kwargs["response_mime_type"] = "application/json"

        response = client.models.generate_content(
            model=model,
            contents=user_prompt,
            config=types.GenerateContentConfig(**config_kwargs),
        )
        content = response.text or ""
        p_tokens = response.usage_metadata.prompt_token_count if response.usage_metadata else 0
        c_tokens = response.usage_metadata.candidates_token_count if response.usage_metadata else 0
        return content, p_tokens or 0, c_tokens or 0


class OpenRouterProvider(LLMProvider):
    """Adapter para OpenRouter (API compatible con OpenAI)."""

    @classmethod
    def get_default_model(cls) -> str:
        return "openrouter/free"

    @property
    def provider_name(self) -> str:
        return "openrouter"

    def _call_api(self, system_prompt: str, user_prompt: str, json_mode: bool):
        try:
            from openai import OpenAI
        except ImportError as e:
            raise LLMProviderError("La librería 'openai' no está instalada. Ejecutá: pip install openai") from e

        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=self.api_key,
            timeout=self.timeout,
            max_retries=0,
            default_headers={"HTTP-Referer": "https://nubbix.ai", "X-Title": "Nubbix Assist"},
        )
        kwargs = {}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            max_tokens=1200,
            **kwargs,
        )
        content = response.choices[0].message.content or ""
        p_tokens = response.usage.prompt_tokens if response.usage else 0
        c_tokens = response.usage.completion_tokens if response.usage else 0
        return content, p_tokens, c_tokens
