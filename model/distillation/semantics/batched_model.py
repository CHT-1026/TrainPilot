"""Offline multi-episode GPU broker. All model/adapter operations run on one worker.

Independent controllers keep their own databases, budgets and receipts. This is
evaluation batching, not multi-agent cooperation or concurrent adapter mutation.
"""
import concurrent.futures
import hashlib
import json
import queue
import threading
import time
from pathlib import Path

from agent.app.planning.compact import PLAN_SYSTEM, compact_context
from agent.app.planning.planner import PlannerFailure, PlannerReply


class BatchBroker:
    def __init__(self, adapters, *, batch_size=8):
        self.adapters = adapters
        self.batch_size = batch_size
        self.jobs = queue.Queue()
        self.hashes = {k: hashlib.sha256((Path(v) / "adapter_model.safetensors").read_bytes()).hexdigest() for k, v in adapters.items()}
        self.ready = concurrent.futures.Future()
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()
        self.ready.result(timeout=120)

    def _run(self):
        try:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from model.serving.token_rows import materialized_token_rows
            torch.set_num_threads(4)
            tokenizer = AutoTokenizer.from_pretrained("runs/distill_fullsft_base", local_files_only=True)
            tokenizer.padding_side = "left"
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token
            lm = AutoModelForCausalLM.from_pretrained("runs/distill_fullsft_base", local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
            first = next(iter(self.adapters))
            model = PeftModel.from_pretrained(lm, self.adapters[first], adapter_name=first)
            for role, path in self.adapters.items():
                if role != first:
                    model.load_adapter(path, adapter_name=role)
            model.eval()
            eos = list({tokenizer.eos_token_id, model.config.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")} - {None})
            self.ready.set_result(True)
            pending = []
            while True:
                if not pending:
                    item = self.jobs.get()
                    if item is None:
                        return
                    pending.append(item)
                end = time.monotonic() + .03
                while len(pending) < self.batch_size * 3 and time.monotonic() < end:
                    try:
                        item = self.jobs.get(timeout=max(.001, end - time.monotonic()))
                        if item is None:
                            self.jobs.put(None)
                            break
                        pending.append(item)
                    except queue.Empty:
                        break
                role, _, max_new, _ = pending[0]
                batch = [j for j in pending if j[0] == role and j[2] == max_new][:self.batch_size]
                taken = {id(j) for j in batch}
                pending = [j for j in pending if id(j) not in taken]
                try:
                    prompts = [tokenizer.apply_chat_template(j[1], tokenize=False, add_generation_prompt=True, enable_thinking=False) for j in batch]
                    encoded = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
                    if encoded.input_ids.shape[1] + max_new > 4096:
                        raise PlannerFailure("PLANNER_CONTEXT_BUDGET", retryable=False)
                    model.set_adapter(role)
                    with torch.inference_mode(), materialized_token_rows(model, role):
                        generated = model.generate(**encoded, do_sample=False, max_new_tokens=max_new,
                            eos_token_id=eos, pad_token_id=tokenizer.pad_token_id, use_cache=True)
                    for i, job in enumerate(batch):
                        ids = generated[i, encoded.input_ids.shape[1]:].tolist()
                        stop = next((p for p, v in enumerate(ids) if v in eos), None)
                        used = int(encoded.attention_mask[i].sum()) + (stop + 1 if stop is not None else len(ids))
                        try:
                            if stop is None:
                                raise PlannerFailure("PLANNER_TRUNCATED", reported_tokens=used)
                            proposal = json.loads(tokenizer.decode(ids[:stop], skip_special_tokens=True))
                            if not isinstance(proposal, dict):
                                raise ValueError("not_object")
                            job[3].set_result(PlannerReply(proposal, used))
                        except ValueError:
                            job[3].set_exception(PlannerFailure("PLANNER_INVALID_JSON", reported_tokens=used))
                        except PlannerFailure as exc:
                            job[3].set_exception(exc)
                except Exception as exc:
                    for job in batch:
                        if not job[3].done():
                            job[3].set_exception(exc)
        except Exception as exc:
            if not self.ready.done():
                self.ready.set_exception(exc)
            else:
                while not self.jobs.empty():
                    job = self.jobs.get_nowait()
                    if job is not None and not job[3].done():
                        job[3].set_exception(exc)

    def request(self, role, system, context, max_new):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(context, ensure_ascii=False, separators=(",", ":"))}]
        return self.request_messages(role,messages,max_new)

    def request_messages(self,role,messages,max_new):
        future = concurrent.futures.Future()
        self.jobs.put((role, messages, max_new, future))
        return future.result(timeout=600)

    def close(self):
        self.jobs.put(None)
        self.worker.join(timeout=30)


class BatchPolicy:
    request_metering_protocol = "before_request_v1"

    def __init__(self, broker):
        self.broker, self.calls, self.tokens = broker, 0, 0

    @property
    def identity(self):
        return {"mode": "local_student_batched", "adapters": self.broker.hashes, "batch_size": self.broker.batch_size, "decode": "greedy"}

    def request_json(self, system, context, *, timeout, max_tokens=768):
        guard = getattr(self, "before_request", None)
        if guard:
            guard()
        self.calls += 1
        reply = self.broker.request("semantic", system, context, max_tokens)
        self.tokens += reply.reported_tokens
        return reply

    def propose(self, state, catalog, *, timeout):
        role = "business" if state.goal.kind == "leave_preparation" else "general"
        self.calls += 1
        reply = self.broker.request(role, PLAN_SYSTEM, compact_context(state, catalog), 1024)
        self.tokens += reply.reported_tokens
        return reply
