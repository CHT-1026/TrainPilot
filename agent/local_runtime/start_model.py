"""Load the configured pinned adapter; never replace an unrelated model server."""
import json
import subprocess
import time
import urllib.error
import urllib.request

from agent.local_runtime.demo_config import AGENT_ROOT, PROJECT_ROOT, load_config, project_path

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def model_info():
    config = load_config()
    try:
        with OPENER.open(f"http://127.0.0.1:{config['model_port']}/local/model-info", timeout=2) as response:
            data = json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError("模型端口已被其他接口占用，未覆盖该进程。") from error
    except (urllib.error.URLError, TimeoutError):
        return None
    if (data.get("adapter_sha256") != config["adapter_sha256"]
            or bool(data.get("tool_calls")) != bool(config.get("tool_calls", True))
            or (config.get("strict_tool_protocol") and data.get("tool_protocol") != "qwen3-hermes")
            or ("inference_autocast" in config and data.get("autocast") != config["inference_autocast"])
            or (config.get("max_context_tokens") and data.get("context_limit") != config["max_context_tokens"])
            or ("inference_cache_token_rows" in config and data.get("cache_token_rows") != config["inference_cache_token_rows"])
            or (config.get("min_generation_budget") and data.get("max_new_tokens", 0) < config["min_generation_budget"])):
        raise RuntimeError(f"模型端口上的权重或工具协议与固定 {config['model_version']} 不一致，未切换其他模型。")
    if config.get("planner_adapter_sha256") and data.get("planner_adapter_sha256") != config["planner_adapter_sha256"]:
        raise RuntimeError("规划适配器与固定配置不一致，请停止本项目服务后重新启动。")
    if config.get("planner_business_adapter_sha256") and data.get("planner_business_adapter_sha256") != config["planner_business_adapter_sha256"]:
        raise RuntimeError("业务规划适配器与固定配置不一致，请停止本项目服务后重新启动。")
    if config.get("goal_adapter_sha256") and data.get("goal_adapter_sha256")!=config["goal_adapter_sha256"]:
        raise RuntimeError("目标解释适配器与固定配置不一致，请停止本项目服务后重新启动。")
    return data


def ensure_model():
    config = load_config()
    if config.get("model_backend", "local") == "external":
        print("使用外部模型 API，跳过本地 GPU 权重加载。", flush=True)
        return None
    version = config["model_version"]
    if model_info():
        print(f"固定 {version} 模型接口已就绪。", flush=True)
        return None
    log_path = AGENT_ROOT / "local_runtime/logs/model.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    module = "model.serving.tools_api" if config.get("tool_calls", True) else "model.serving.api"
    command = [str(project_path(config["model_python"])), "-u", "-m", module,
        "--checkpoint", str(project_path(config["checkpoint"])),
        "--config-dir", str(project_path(config["config_dir"])),
        "--adapter-dir", str(project_path(config["adapter_dir"])),
        "--expected-adapter-sha256", config["adapter_sha256"],
        "--port", str(config["model_port"]), "--max-new-tokens", str(config["max_new_tokens"]),
        "--output-dir", str(PROJECT_ROOT / f"runs/local-agent-{version.lower()}")]
    if config.get("tool_calls", True):
        if config.get("planner_adapter_dir"):
            command.extend(["--planner-adapter-dir", str(project_path(config["planner_adapter_dir"])),
                            "--planner-adapter-sha256", config["planner_adapter_sha256"]])
        if config.get("planner_business_adapter_dir"):
            command.extend(["--planner-business-adapter-dir", str(project_path(config["planner_business_adapter_dir"])),
                            "--planner-business-adapter-sha256", config["planner_business_adapter_sha256"]])
        if config.get("goal_adapter_dir"):
            command.extend(["--goal-adapter-dir",str(project_path(config["goal_adapter_dir"])),
                            "--goal-adapter-sha256",config["goal_adapter_sha256"]])
        if config.get("max_context_tokens"):
            command.extend(["--max-context-tokens", str(config["max_context_tokens"])])
        if config.get("strict_tool_protocol"):
            command.append("--strict-tool-protocol")
        if config.get("inference_autocast") is False:
            command.append("--no-autocast")
        if config.get("inference_cache_token_rows"):
            command.append("--cache-token-rows")
    with log_path.open("ab") as log:
        process = subprocess.Popen(command, cwd=PROJECT_ROOT, stdout=log, stderr=log,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    print(f"正在加载固定 {version}，日志：" + str(log_path), flush=True)
    try:
        for _ in range(180):
            if process.poll() is not None:
                raise RuntimeError(f"{version} 加载失败，请查看模型日志。")
            if model_info():
                print(f"固定 {version} 模型接口已就绪。", flush=True)
                return process
            time.sleep(1)
        raise RuntimeError(f"{version} 加载超时，请查看模型日志。")
    except BaseException:
        if process.poll() is None:
            process.terminate()
        raise
