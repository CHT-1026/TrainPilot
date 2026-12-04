"""A localhost-only operation page mounted on the original FastAPI application."""
import os
import pathlib
import sys
from html import escape

from dotenv import dotenv_values
from fastapi.responses import HTMLResponse
from agent.app.core.config import get_settings

from agent.local_runtime.check_model import REPORT, fingerprint, MODEL_ENV_NAMES
from agent.local_runtime.demo_config import load_config
from agent.main import app

ROOT = pathlib.Path(__file__).resolve().parents[1]


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def local_operation_page():
    # 操作台是单文件热更新页面；禁止浏览器缓存，避免重启后仍显示旧 UI。
    return HTMLResponse(
        (ROOT / "local_runtime" / "operation.html").read_text(encoding="utf-8").replace(
            "{{MODEL_VERSION}}", escape(load_config()["model_version"])),
        headers={"Cache-Control": "no-store, max-age=0"},
    )


@app.get("/local/status", include_in_schema=False)
def local_status():
    import json
    values = dotenv_values(ROOT / ".env.local")
    report = json.loads(REPORT.read_text(encoding="utf-8")) if REPORT.exists() else {}
    current = report.get("fingerprint") == fingerprint(values)
    loaded = {name: os.getenv(name, "") for name in MODEL_ENV_NAMES}
    restart = fingerprint(loaded) != fingerprint(values)
    return {"service": "lantu-agent-platform", "python": sys.version.split()[0],
            "project_root": str(ROOT.parent), "model_version": load_config()["model_version"],
            "model_backend": load_config().get("model_backend", "local"), "tool_mode": get_settings().rag_tool_calls,
            "model": os.getenv("OPENAI_MODEL", ""), "model_check_current": current,
            "model_ready": bool(current and report.get("ok") and not restart),
            "restart_required": restart,
            "model_message": "配置已修改，请重启本地服务。" if restart else report.get("message", "模型尚未验证。"),
            "checked_at": report.get("checked_at", "")}
