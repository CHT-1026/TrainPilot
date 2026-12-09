"""冻结适配器的工具接口；与原文本API兼容，不训练、不切换权重。"""
import argparse
from contextlib import nullcontext
from http.server import HTTPServer
import json
from pathlib import Path

from model.serving.api import ROOT, load_pair, make_handler
from model.serving.tool_protocol import template_messages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "runs/qwen-fullsft/checkpoint.pt")
    parser.add_argument("--config-dir", type=Path, default=ROOT / "runs/qwen-base-reference")
    parser.add_argument("--adapter-dir", type=Path, default=ROOT / "runs/tool_v7_eval_20261105/snapshot/runs/trainpilot_tool_lora_v7/adapter")
    parser.add_argument("--planner-adapter-dir", type=Path, help="Optional independently trained planning adapter on the same base")
    parser.add_argument("--planner-adapter-sha256", help="Required exact SHA256 for the optional planning adapter")
    parser.add_argument("--planner-business-adapter-dir", type=Path)
    parser.add_argument("--planner-business-adapter-sha256")
    parser.add_argument("--goal-adapter-dir",type=Path)
    parser.add_argument("--goal-adapter-sha256")
    parser.add_argument("--cache-token-rows", action="store_true", help="Materialize four selected token rows once per request to avoid per-token full-vocabulary copies")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/local-agent-v7")
    parser.add_argument("--port", type=int, default=8011)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-context-tokens", type=int, help="包含生成预算的本地上下文上限")
    parser.add_argument("--strict-tool-protocol", action="store_true", help="仅接受原生工具标记")
    parser.add_argument("--no-autocast", action="store_true", help="保持 BF16 底座与 FP32 adapter 的评测精度")
    parser.add_argument("--expected-adapter-sha256", help="启动前核对固定适配器")
    args = parser.parse_args()
    if args.expected_adapter_sha256:
        import hashlib
        actual = hashlib.sha256((args.adapter_dir / "adapter_model.safetensors").read_bytes()).hexdigest()
        if actual != args.expected_adapter_sha256:
            raise ValueError("适配器 SHA256 与固定部署配置不符")
    import torch
    from model.serving.weights import generate
    torch.set_num_threads(2)
    model, tokenizer, metadata = load_pair(args.checkpoint, args.config_dir, args.adapter_dir)
    if args.planner_adapter_dir:
        from model.serving.weights import sha256
        from transformers import AutoTokenizer
        if not args.planner_adapter_sha256 or sha256(args.planner_adapter_dir / "adapter_model.safetensors") != args.planner_adapter_sha256:
            raise ValueError("Planning adapter SHA256 mismatch")
        other_tokenizer = AutoTokenizer.from_pretrained(args.planner_adapter_dir, local_files_only=True)
        if other_tokenizer.get_vocab() != tokenizer.get_vocab() or other_tokenizer.chat_template != tokenizer.chat_template:
            raise ValueError("Planning adapter tokenizer/template mismatch")
        model.load_adapter(str(args.planner_adapter_dir), adapter_name="planning", is_trainable=False)
        model.set_adapter("default"); model.eval()
        metadata.update(planner_adapter_sha256=args.planner_adapter_sha256,
                        planner_adapter=str(args.planner_adapter_dir.resolve()))
    if args.planner_business_adapter_dir:
        if not args.planner_adapter_dir:
            raise ValueError("Business planning adapter requires the general planning adapter")
        if not args.planner_business_adapter_sha256 or sha256(args.planner_business_adapter_dir / "adapter_model.safetensors") != args.planner_business_adapter_sha256:
            raise ValueError("Business planning adapter SHA256 mismatch")
        other_tokenizer = AutoTokenizer.from_pretrained(args.planner_business_adapter_dir, local_files_only=True)
        if other_tokenizer.get_vocab() != tokenizer.get_vocab() or other_tokenizer.chat_template != tokenizer.chat_template:
            raise ValueError("Business planning adapter tokenizer/template mismatch")
        model.load_adapter(str(args.planner_business_adapter_dir), adapter_name="planning_business", is_trainable=False)
        model.set_adapter("default"); model.eval()
        metadata.update(planner_business_adapter_sha256=args.planner_business_adapter_sha256,
                        planner_business_adapter=str(args.planner_business_adapter_dir.resolve()))
    if args.goal_adapter_dir:
        from model.serving.weights import sha256
        from transformers import AutoTokenizer
        if not args.goal_adapter_sha256 or sha256(args.goal_adapter_dir/"adapter_model.safetensors")!=args.goal_adapter_sha256:
            raise ValueError("Goal adapter SHA256 mismatch")
        other_tokenizer=AutoTokenizer.from_pretrained(args.goal_adapter_dir,local_files_only=True)
        if other_tokenizer.get_vocab()!=tokenizer.get_vocab() or other_tokenizer.chat_template!=tokenizer.chat_template:
            raise ValueError("Goal adapter tokenizer/template mismatch")
        model.load_adapter(str(args.goal_adapter_dir),adapter_name="goal",is_trainable=False)
        model.set_adapter("default");model.eval()
        metadata.update(goal_adapter_sha256=args.goal_adapter_sha256,goal_adapter=str(args.goal_adapter_dir.resolve()),goal_model="trainpilot-goal")
    if "tools" not in tokenizer.chat_template or "<tool_call>" not in tokenizer.chat_template:
        raise ValueError("当前tokenizer模板不支持Qwen工具调用")
    context_limit = min(args.max_context_tokens or model.config.max_position_embeddings,
                        model.config.max_position_embeddings)
    if context_limit <= args.max_new_tokens:
        raise ValueError("上下文上限必须大于生成预算")
    metadata.update(max_new_tokens=args.max_new_tokens, context_limit=context_limit, tool_calls=True,
                    autocast=not args.no_autocast,
                    cache_token_rows=args.cache_token_rows,
                    tool_protocol="qwen3-hermes" if args.strict_tool_protocol else "qwen3-hermes+bare-json-v1")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "model_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    def infer(messages, max_tokens, tools=None, enabled=True, adapter_name="default"):
        ids = tokenizer.apply_chat_template(template_messages(messages), tools=tools,
            tokenize=True, add_generation_prompt=True, enable_thinking=False)
        limit = min(max_tokens, args.max_new_tokens)
        if len(ids) + limit > context_limit:
            raise ValueError("工具对话超过模型上下文上限")
        context = nullcontext() if enabled else model.disable_adapter()
        previous = model.active_adapter
        try:
            model.set_adapter(adapter_name)
            from model.serving.token_rows import materialized_token_rows
            tokens_context = materialized_token_rows(model, adapter_name) if args.cache_token_rows and enabled else nullcontext()
            with context, tokens_context, torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=not args.no_autocast):
                if args.cache_token_rows:
                    torch.cuda.empty_cache()
                result = generate(model, tokenizer, ids, "cuda", limit)
        finally:
            model.set_adapter(previous)
            if args.cache_token_rows:
                torch.cuda.empty_cache()
        with (args.output_dir / "model_requests.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"variant": adapter_name if enabled else "sft", "messages": messages,
                                     "tools": tools, **result}, ensure_ascii=False) + "\n")
        print(f"input={len(ids)} output={result['generated_tokens']} tools={bool(tools)} stop={result['stop_reason']}", flush=True)
        return result

    normal = {"trainpilot-lora": lambda messages, limit: infer(messages, limit)}
    tool = {"trainpilot-lora": lambda messages, limit, tools: infer(messages, limit, tools)}
    if args.planner_adapter_dir:
        normal["trainpilot-planner"] = lambda messages, limit: infer(messages, limit, adapter_name="planning")
        tool["trainpilot-planner"] = lambda messages, limit, tools: infer(messages, limit, tools, adapter_name="planning")
    if args.planner_business_adapter_dir:
        normal["trainpilot-planner-business"] = lambda messages, limit: infer(messages, limit, adapter_name="planning_business")
        tool["trainpilot-planner-business"] = lambda messages, limit, tools: infer(messages, limit, tools, adapter_name="planning_business")
    if args.goal_adapter_dir:
        normal["trainpilot-goal"]=lambda messages,limit:infer(messages,limit,adapter_name="goal")
    print(f"READY http://127.0.0.1:{args.port}/v1 adapter={metadata['adapter_sha256']}", flush=True)
    with HTTPServer(("127.0.0.1", args.port), make_handler(
            normal["trainpilot-lora"], "trainpilot-lora", alternatives={k: v for k, v in normal.items() if k != "trainpilot-lora"}, metadata=metadata, tool_inference=tool,
            bare_json_compat=not args.strict_tool_protocol)) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
