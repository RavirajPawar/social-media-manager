from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    openai_api_base: str = Field(default="", validation_alias="OPENAI_API_BASE")
    openai_api_key: str = Field(default="", validation_alias="OPENAI_API_KEY")
    openai_model_name: str = Field(default="", validation_alias="OPENAI_MODEL_NAME")

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


def get_settings() -> Settings:
    return Settings()


settings = get_settings()


if __name__ == "__main__":
    print(settings.model_dump())
