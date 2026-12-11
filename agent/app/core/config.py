"""集中配置：在应用启动前加载环境变量，避免模块导入顺序导致的配置丢失。"""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/
BACKEND_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """从环境变量或 backend/.env 读取配置。

    本地启动器使用 uvicorn --env-file .env.local，环境变量优先于 .env。
    """

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # LLM
    openai_api_key: str = ""
    openai_api_base: str = ""
    openai_model: str = "deepseek-v4.1-flash"
    openai_enable_thinking: str = ""
    llm_timeout_seconds: float = 60.0
    llm_max_retries: int = 2
    llm_max_tokens: int | None = None
    llm_trust_env: bool = True
    planning_enabled: bool = False
    planning_allow_submission: bool = False
    planning_model: str = ""
    planning_business_model: str = ""
    planning_goal_model: str = ""
    semantic_enabled: bool = False
    semantic_model: str = ""
    planning_private_data_host: str = ""

    # MySQL
    mysql_host: str = "localhost"
    mysql_port: int = 3306
    mysql_user: str = "root"
    mysql_password: str = ""
    mysql_database: str = "xiaodi_smart_oa"

    # Redis
    redis_url: str = "redis://localhost:6379/0"
    session_ttl_days: int = 30

    # Auth
    secret_key: str = "xiaodi-oa-default-secret-key"

    # HTTP
    allowed_origins: str = "http://localhost:3000"

    # Knowledge base
    kb_top_k: int = 6
    kb_min_score: float = 9.0
    rag_tool_calls: bool = False

    # Chat rate limit
    chat_rate_limit: int = 60
    chat_rate_window_seconds: int = 300

    # Observability
    langsmith_tracing: str = "false"
    langsmith_api_key: str = ""
    langsmith_project: str = "lantu-agent-platform"

    @property
    def allowed_origins_list(self) -> list[str]:
        return [item.strip() for item in self.allowed_origins.split(",") if item.strip()]

    @property
    def tracing_enabled(self) -> bool:
        return self.langsmith_tracing.strip().lower() == "true"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def thinking_extra_body(model: str | None = None, *, value: str | None = None) -> dict | None:
    """Translate the configured switch into the selected model's API parameter."""
    if model is None or value is None:
        settings = get_settings()
        model = model or settings.openai_model
        value = settings.openai_enable_thinking if value is None else value
    value = value.strip().lower()
    if model.lower().startswith("glm-5.3"):
        # GLM-5.3 requires reasoning; keep its budget small for business routing.
        return {"thinking": {"type": "enabled"}, "reasoning_effort": "low"}
    if value in {"true", "false"}:
        if model.lower().startswith("deepseek"):
            return {"thinking": {"type": "enabled" if value == "true" else "disabled"}}
        return {"enable_thinking": value == "true"}
    return None


def completion_token_budget(model: str, requested: int) -> int:
    """Reasoning and visible output share the provider's completion budget."""
    return max(requested, 2048) if model.lower().startswith("glm-5.3") else requested


@lru_cache(maxsize=2)
def _direct_http_client(asynchronous: bool):
    import httpx
    factory = httpx.AsyncClient if asynchronous else httpx.Client
    return factory(trust_env=False)


def llm_client_options(*, include_async: bool = False) -> dict:
    """Allow an explicit direct connection while retaining TLS verification."""
    if getattr(get_settings(), "llm_trust_env", True):
        return {}
    options = {"http_client": _direct_http_client(False)}
    if include_async:
        options["http_async_client"] = _direct_http_client(True)
    return options
