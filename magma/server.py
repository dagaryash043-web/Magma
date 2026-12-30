"""
Magma — OpenAI-compatible local HTTP server

Zero-dependency ThreadingHTTPServer exposing:
  GET  /health
  GET  /stats
  GET  /v1/models
  POST /v1/completions
  POST /v1/chat/completions  (streaming SSE + non-streaming, full sampling,
                              reasoning_content, and native OpenAI tool_calls)
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from magma.engine import MagmaEngine
from magma.sampler import SamplingParams
from magma.tools import extract_reasoning_and_content, parse_tool_calls


def _parse_sampling(body: dict[str, Any]) -> SamplingParams:
    bias_raw = body.get("logit_bias") or {}
    logit_bias: dict[int, float] = {}
    if isinstance(bias_raw, dict):
        for k, v in bias_raw.items():
            try:
                logit_bias[int(k)] = float(v)
            except (TypeError, ValueError):
                pass
    seed_raw = body.get("seed")
    return SamplingParams(
        temperature=float(body.get("temperature", 0.0) or 0.0),
        top_p=float(body.get("top_p", 1.0) if body.get("top_p") is not None else 1.0),
        top_k=int(body.get("top_k", 0) or 0),
        min_p=float(body.get("min_p", 0.0) or 0.0),
        repeat_penalty=float(body.get("repeat_penalty", 1.0) if body.get("repeat_penalty") is not None else 1.0),
        repeat_last_n=int(body.get("repeat_last_n", 64) if body.get("repeat_last_n") is not None else 64),
        presence_penalty=float(body.get("presence_penalty", 0.0) or 0.0),
        frequency_penalty=float(body.get("frequency_penalty", 0.0) or 0.0),
        seed=int(seed_raw) if seed_raw is not None else None,
        logit_bias=logit_bias,
    )


def _parse_stops(body: dict[str, Any]) -> list[str]:
    s = body.get("stop")
    if isinstance(s, str) and s:
        return [s]
    if isinstance(s, list):
        return [str(x) for x in s if x]
    return []


def _trim_at_stop(text: str, stops: list[str]) -> tuple[str, bool]:
    earliest = -1
    for st in stops:
        idx = text.find(st)
        if idx != -1 and (earliest == -1 or idx < earliest):
            earliest = idx
    if earliest != -1:
        return text[:earliest], True
    return text, False


def _strip_muse_trailing_special(text: str) -> str:
    for tok in ("<|eot|>", "<|eom|>", "<|end_of_text|>"):
        text = text.replace(tok, "")
    return text


def make_handler(engine: MagmaEngine, lock: threading.Lock):
    model_id = engine.cfg.name
    is_muse = "muse" in engine.cfg.arch

    class MagmaHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            return

        def _send_json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict:
            if self.headers.get("Transfer-Encoding") or len(self.headers.get_all("Content-Length", [])) != 1:
                raise ValueError("Expected a single Content-Length")
            length = int(self.headers["Content-Length"])
            if not 0 < length <= 16 * 1024 * 1024:
                raise ValueError("Expected a nonempty JSON body up to 16 MiB")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(body, dict):
                raise ValueError("Expected a JSON object")
            return body

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/health":
                free_b, total_b = engine.rt.vram_info()
                self._send_json(200, {
                    "status": "ok",
                    "engine": "magma",
                    "gpu": engine.rt.device_name,
                    "arch": engine.rt.arch,
                    "model_arch": engine.cfg.arch,
                    "model": model_id,
                    "model_file": engine.model_path.name,
                    "muse_local_rope_only": engine.cfg.arch == "muse-glimmer",
                    "q4k_kernel": engine._q4k_kernel_name,
                    "lm_head_kernel": engine._lm_head_kernel_name,
                    "hip_graph": engine.use_hip_graph,
                    "rocblas_wmma": engine.use_blas,
                    "vram_free_mib": round(free_b / (1024 * 1024), 1),
                    "vram_total_mib": round(total_b / (1024 * 1024), 1),
                })
                return
            if path == "/stats":
                self._send_json(200, engine.last_stats)
                return
            if path in ("/v1/models", "/models"):
                self._send_json(200, {
                    "object": "list",
                    "data": [{
                        "id": model_id,
                        "object": "model",
                        "owned_by": "magma-amd",
                        "context_length": engine.max_ctx,
                    }],
                })
                return
            self._send_json(404, {"error": {"message": f"Unknown path: {path}"}})

        def do_POST(self) -> None:
            if self.headers.get("Origin") or self.headers.get_content_type() != "application/json":
                self.close_connection = True
                self._send_json(403, {"error": {"message": "Use a local JSON API client."}})
                return
            path = self.path.split("?", 1)[0]
            try:
                body = self._read_json()
                self._dispatch(path, body)
            except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
                self.close_connection = True
                self._send_json(400, {"error": {"message": "Invalid completion request. Check JSON types and token limits."}})
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                self.close_connection = True

        def _dispatch(self, path, body):
            if path == "/v1/chat/completions":
                messages = body.get("messages")
                tools = body.get("tools") or []
                if (not isinstance(messages, list) or not messages or
                        not all(isinstance(m, dict) and isinstance(m.get("role"), str) for m in messages) or
                        not isinstance(tools, list) or not all(isinstance(t, dict) for t in tools)):
                    raise ValueError("Invalid messages or tools")
            if path == "/v1/completions" and not isinstance(body.get("prompt"), str):
                self._send_json(400, {"error": {"message": "Expected a text prompt."}})
                return

            if path == "/v1/chat/completions":
                messages = body.get("messages") or []
                tools = body.get("tools") or None
                tool_choice = body.get("tool_choice")
                if tool_choice == "none":
                    tools = None
                reasoning_effort = str(body.get("reasoning_effort") or "medium")
                enable_thinking = body.get("enable_thinking", True)
                if "chat_template_kwargs" in body and isinstance(body["chat_template_kwargs"], dict):
                    enable_thinking = body["chat_template_kwargs"].get("enable_thinking", enable_thinking)
                    reasoning_effort = str(body["chat_template_kwargs"].get("reasoning_effort", reasoning_effort))
                prompt = engine.tokenizer.format_chat(
                    messages,
                    add_generation_prompt=True,
                    tools=tools,
                    reasoning_effort=reasoning_effort,
                    enable_thinking=bool(enable_thinking),
                )
                self._serve_completion(body, prompt, chat=True, tools_active=bool(tools), enable_thinking=bool(enable_thinking))
                return
            if path == "/v1/completions":
                prompt = str(body.get("prompt", ""))
                self._serve_completion(body, prompt, chat=False, tools_active=False, enable_thinking=False)
                return
            self._send_json(404, {"error": {"message": f"Unknown path: {path}"}})

        def _finalize_chat_output(self, raw_text: str, hit_length: bool, tools_active: bool, enable_thinking: bool) -> tuple[dict[str, Any], str]:
            text_in = raw_text
            if engine.cfg.arch == "qwen35" and enable_thinking and "<think>" not in text_in and "</think>" in text_in:
                text_in = "<think>\n" + text_in
            reasoning, content = extract_reasoning_and_content(text_in, arch=engine.cfg.arch)
            tool_calls: list[dict[str, Any]] = []
            if tools_active or "<atem:function_calls>" in content or "<tool_call>" in content:
                content, tool_calls = parse_tool_calls(content)
            content = _strip_muse_trailing_special(content).strip()
            msg: dict[str, Any] = {"role": "assistant", "content": content if (content or not tool_calls) else None}
            if reasoning:
                msg["reasoning_content"] = reasoning
            if tool_calls:
                msg["tool_calls"] = tool_calls
                finish_reason = "tool_calls"
            elif hit_length:
                finish_reason = "length"
            else:
                finish_reason = "stop"
            return msg, finish_reason

        def _serve_completion(self, body: dict, prompt: str, chat: bool, tools_active: bool, enable_thinking: bool) -> None:
            max_tokens = body.get("max_tokens", body.get("max_completion_tokens", 256))
            if type(max_tokens) is not int:
                raise ValueError("Invalid token count")
            stream = bool(body.get("stream", False))
            use_cache = bool(body.get("cache_prompt", True))
            sampling = _parse_sampling(body)
            stops = _parse_stops(body)
            cid = f"magma-{uuid.uuid4().hex[:12]}"
            created = int(time.time())
            prompt_ids = engine.tokenizer.encode(prompt)
            if not prompt_ids or max_tokens < 1 or len(prompt_ids) + max_tokens > engine.max_ctx:
                self._send_json(400, {"error": {"message":
                    f"Invalid token budget ({len(prompt_ids)} input, {max_tokens} output, {engine.max_ctx} context)."}})
                return
            decode_skip_special = not is_muse

            with lock:
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    generated: list[int] = []
                    prev_text = ""
                    hit_stop = False
                    # Buffer when tools/muse structured tags need post-parse before emitting tool_calls/reasoning
                    buffer_structured = chat and (tools_active or is_muse)
                    try:
                        for tid in engine.generate_tokens(prompt_ids, max_new_tokens=max_tokens, sampling=sampling, use_cache=use_cache):
                            generated.append(tid)
                            # Muse and tool replies are parsed as a whole. Decode once
                            # unless user-specified stops need incremental checks.
                            if buffer_structured and not stops:
                                continue
                            full_text = engine.tokenizer.decode(generated, skip_special=decode_skip_special)
                            if stops:
                                trimmed, stopped = _trim_at_stop(full_text, stops)
                                if stopped:
                                    full_text = trimmed
                                    hit_stop = True
                            if not buffer_structured:
                                delta = full_text[len(prev_text):]
                                prev_text = full_text
                                if delta:
                                    if chat:
                                        chunk = {
                                            "id": cid,
                                            "object": "chat.completion.chunk",
                                            "created": created,
                                            "model": model_id,
                                            "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                                        }
                                    else:
                                        chunk = {
                                            "id": cid,
                                            "object": "text_completion",
                                            "created": created,
                                            "model": model_id,
                                            "choices": [{"index": 0, "text": delta, "finish_reason": None}],
                                        }
                                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                                    self.wfile.flush()
                            else:
                                prev_text = full_text
                            if hit_stop:
                                break

                        hit_length = (not hit_stop) and (len(generated) >= max_tokens)
                        finish_reason = "length" if hit_length else "stop"

                        if buffer_structured:
                            if not stops:
                                prev_text = engine.tokenizer.decode(generated, skip_special=decode_skip_special)
                            msg, finish_reason = self._finalize_chat_output(prev_text, hit_length, tools_active, enable_thinking)
                            delta_obj: dict[str, Any] = {"role": "assistant"}
                            if msg.get("reasoning_content"):
                                delta_obj["reasoning_content"] = msg["reasoning_content"]
                            if msg.get("content") is not None:
                                delta_obj["content"] = msg["content"]
                            if msg.get("tool_calls"):
                                delta_obj["tool_calls"] = [
                                    {"index": idx, **tc} for idx, tc in enumerate(msg["tool_calls"])
                                ]
                            emit_chunk = {
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [{"index": 0, "delta": delta_obj, "finish_reason": None}],
                            }
                            self.wfile.write(f"data: {json.dumps(emit_chunk)}\n\n".encode("utf-8"))
                            self.wfile.flush()

                        done_chunk = {
                            "id": cid,
                            "object": "chat.completion.chunk" if chat else "text_completion",
                            "created": created,
                            "model": model_id,
                            "choices": [{
                                "index": 0,
                                "delta": {} if chat else None,
                                "text": "" if not chat else None,
                                "finish_reason": finish_reason,
                            }],
                            "usage": {
                                "prompt_tokens": len(prompt_ids),
                                "completion_tokens": len(generated),
                                "total_tokens": len(prompt_ids) + len(generated),
                            },
                            "timings": engine.last_stats,
                        }
                        self.wfile.write(f"data: {json.dumps(done_chunk)}\n\n".encode("utf-8"))
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        return
                else:
                    gen_ids = list(engine.generate_tokens(prompt_ids, max_new_tokens=max_tokens, sampling=sampling, use_cache=use_cache))
                    raw_text = engine.tokenizer.decode(gen_ids, skip_special=decode_skip_special)
                    hit_stop = False
                    if stops:
                        raw_text, hit_stop = _trim_at_stop(raw_text, stops)
                    hit_length = (not hit_stop) and (len(gen_ids) >= max_tokens)
                    if chat:
                        msg, finish_reason = self._finalize_chat_output(raw_text, hit_length, tools_active, enable_thinking)
                        payload = {
                            "id": cid,
                            "object": "chat.completion",
                            "created": created,
                            "model": model_id,
                            "choices": [{
                                "index": 0,
                                "message": msg,
                                "finish_reason": finish_reason,
                            }],
                        }
                    else:
                        payload = {
                            "id": cid,
                            "object": "text_completion",
                            "created": created,
                            "model": model_id,
                            "choices": [{
                                "index": 0,
                                "text": _strip_muse_trailing_special(raw_text) if is_muse else raw_text,
                                "finish_reason": "length" if hit_length else "stop",
                            }],
                        }
                    payload["usage"] = {
                        "prompt_tokens": len(prompt_ids),
                        "completion_tokens": len(gen_ids),
                        "total_tokens": len(prompt_ids) + len(gen_ids),
                    }
                    payload["timings"] = engine.last_stats
                    self._send_json(200, payload)

    return MagmaHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Magma local inference server for Windows AMD GPUs")
    parser.add_argument("--model", required=True, help="Path to GGUF v3 model (qwen2 / llama / muse-glimmer / qwen35)")
    parser.add_argument("--host", choices=("127.0.0.1", "localhost"), default="127.0.0.1")
    parser.add_argument("--port", type=int, default=3218)
    parser.add_argument("--ctx", type=int, default=4096)
    parser.add_argument("--prefill-chunk", type=int, default=512)
    parser.add_argument("--no-hip-graph", action="store_true")
    parser.add_argument("--disable-blas", action="store_true")
    parser.add_argument("--gdn-head-mode", type=int, default=0)
    parser.add_argument("--gemv-mode", default="auto")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.ctx < 1 or args.prefill_chunk < 1:
        parser.error("Check port, context size and prefill chunk size")
    if not Path(args.model).is_file():
        parser.error("Provide an existing GGUF file with --model")

    engine = MagmaEngine(
        args.model,
        max_ctx=args.ctx,
        prefill_chunk=args.prefill_chunk,
        gemv_mode=args.gemv_mode,
        use_hip_graph=not args.no_hip_graph,
        use_blas=not args.disable_blas,
        gdn_head_mode=args.gdn_head_mode,
    )
    print(
        f"Magma on http://{args.host}:{args.port}/v1\n"
        f"  GPU: {engine.rt.device_name} ({engine.rt.arch}, wave{engine.rt.wave_size})\n"
        f"  Model: {engine.cfg.name} [{engine.cfg.arch}] ({engine.vram_used_bytes/1024**2:.1f} MiB VRAM)\n"
        f"  Kernels: q4k={engine._q4k_kernel_name} lm={engine._lm_head_kernel_name} | HIP Graph: {engine.use_hip_graph} | rocBLAS WMMA: {engine.use_blas}\n"
        f"  Compile: {engine.compile_seconds:.2f}s | Load: {engine.load_seconds:.2f}s",
        flush=True,
    )

    try:
        with ThreadingHTTPServer((args.host, args.port), make_handler(engine, threading.Lock())) as server:
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine.close()


if __name__ == "__main__":
    main()
