"""Carga de prompts versionados en YAML (reutilizado de M1, generalizado a M2)."""

from typing import List, Optional

import yaml
from pydantic import BaseModel, Field

from src.config import settings


class PromptTemplate(BaseModel):
    """Template de prompt cargado desde `prompts/<nombre>.yaml`."""

    version: str
    description: str = ""
    system_prompt: str
    user_template: str

    def render_user_prompt(self, **variables: object) -> str:
        """Reemplaza los marcadores `{clave}` del template por los valores recibidos."""
        text = self.user_template
        for key, value in variables.items():
            text = text.replace("{" + key + "}", str(value))
        return text


class PromptLoader:
    """Carga prompts desde el directorio `prompts/`."""

    @classmethod
    def list_available_prompts(cls) -> List[str]:
        if not settings.PROMPTS_DIR.exists():
            return []
        return sorted(f.stem for f in settings.PROMPTS_DIR.glob("*.yaml"))

    @classmethod
    def load(cls, name: Optional[str] = None) -> PromptTemplate:
        """Carga el prompt indicado (o el default de settings) y valida sus campos."""
        chosen = (name or settings.GENERATION_PROMPT).strip()
        yaml_path = settings.PROMPTS_DIR / f"{chosen}.yaml"
        if not yaml_path.exists():
            raise FileNotFoundError(
                f"No se encontró el prompt '{chosen}.yaml' en {settings.PROMPTS_DIR}. "
                f"Disponibles: {cls.list_available_prompts()}"
            )

        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        if not isinstance(data, dict) or "system_prompt" not in data:
            raise ValueError(f"El archivo '{yaml_path}' no es un prompt YAML válido.")

        return PromptTemplate(
            version=str(data.get("version", chosen)),
            description=str(data.get("description", "")).strip(),
            system_prompt=str(data["system_prompt"]).strip(),
            user_template=str(data.get("user_template", "{query}")).strip(),
        )
