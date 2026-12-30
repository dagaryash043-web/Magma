"""
Magma — OpenAI Tool-Calling Formatter & Parser

Supports native tool formats for:
  - Muse-Glimmer: <atem:function_calls><atem:invoke name="..."><atem:parameter name="...">...
  - Qwen3.5 / Qwen3.8: <tool_call><function=...><parameter=...>...</parameter></function></tool_call>
  - Qwen2 / Llama-3 JSON: <tool_call>{"name": "...", "arguments": {...}}</tool_call>
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any, Optional

# ---- Parsers ----
_ATEM_BLOCK_RE = re.compile(r"<atem:function_calls>([\s\S]*?)</atem:function_calls>", re.I)
_ATEM_INVOKE_RE = re.compile(r'<atem:invoke\s+name="([^"]+)"\s*>([\s\S]*?)</atem:invoke>', re.I)
_ATEM_PARAM_RE = re.compile(r'<atem:parameter\s+name="([^"]+)"\s*>([\s\S]*?)</atem:parameter>', re.I)

_XML_TC_RE = re.compile(r"<tool_call>([\s\S]*?)</tool_call>", re.I)
_XML_FN_RE = re.compile(r"<function=([^>\s]+)>([\s\S]*?)</function>", re.I)
_XML_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\s*([\s\S]*?)\s*</parameter>", re.I)

_THINK_RE = re.compile(r"<think>([\s\S]*?)</think>", re.I)


def _coerce_param(raw: str) -> Any:
    s = raw.strip()
    if s == "true":
        return True
    if s == "false":
        return False
    if s == "null":
        return None
    if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
        try:
            return json.loads(s)
        except Exception:
            return raw
    try:
        if "." in s or "e" in s.lower():
            return float(s)
        return int(s)
    except ValueError:
        return raw


def _make_call(name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": f"call_{uuid.uuid4().hex[:12]}",
        "type": "function",
        "function": {
            "name": name.strip(),
            "arguments": json.dumps(args, ensure_ascii=False),
        },
    }


def extract_reasoning_and_content(text: str, arch: str = "") -> tuple[str, str]:
    """Separate <think>...</think> or Muse self-thought blocks from assistant content."""
    reasoning_parts: list[str] = []

    def _strip_think(m: re.Match[str]) -> str:
        reasoning_parts.append(m.group(1).strip())
        return ""

    cleaned = _THINK_RE.sub(_strip_think, text)
    # Muse-Glimmer emits: to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>...
    if "muse" in arch and "<|message|>" in cleaned:
        segments = cleaned.split("<|start|>assistant")
        kept: list[str] = []
        for seg in segments:
            s = seg.strip()
            if not s:
                continue
            if s.startswith("to=self"):
                body = s.split("<|message|>", 1)[-1].replace("<|eom|>", "").replace("<|eot|>", "").strip()
                if body:
                    reasoning_parts.append(body)
            elif "<|message|>" in s:
                body = s.split("<|message|>", 1)[-1].replace("<|eom|>", "").replace("<|eot|>", "").strip()
                kept.append(body)
            else:
                kept.append(s)
        cleaned = "\n".join(p for p in kept if p)
    return "\n\n".join(p for p in reasoning_parts if p), cleaned.strip()


def parse_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Extract ATEM, XML, or JSON tool calls from model output. Returns (clean_text, tool_calls)."""
    calls: list[dict[str, Any]] = []
    cleaned = text

    # 1. Muse-Glimmer ATEM format
    if "<atem:function_calls>" in cleaned:
        def _repl_atem(m: re.Match[str]) -> str:
            inner = m.group(1)
            for im in _ATEM_INVOKE_RE.finditer(inner):
                name = im.group(1)
                args: dict[str, Any] = {}
                for pm in _ATEM_PARAM_RE.finditer(im.group(2)):
                    args[pm.group(1)] = _coerce_param(pm.group(2))
                calls.append(_make_call(name, args))
            return ""
        cleaned = _ATEM_BLOCK_RE.sub(_repl_atem, cleaned)

    # 2. Qwen3.5 / Qwen3.8 XML or Qwen2 JSON <tool_call> blocks
    if "<tool_call>" in cleaned:
        def _repl_xml(m: re.Match[str]) -> str:
            inner = m.group(1).strip()
            fm = _XML_FN_RE.search(inner)
            if fm:
                name = fm.group(1)
                args = {}
                for pm in _XML_PARAM_RE.finditer(fm.group(2)):
                    args[pm.group(1)] = _coerce_param(pm.group(2))
                calls.append(_make_call(name, args))
                return ""
            try:
                obj = json.loads(inner)
                if isinstance(obj, dict) and "name" in obj:
                    a = obj.get("arguments") or {}
                    if isinstance(a, str):
                        try:
                            a = json.loads(a)
                        except Exception:
                            a = {}
                    calls.append(_make_call(str(obj["name"]), a if isinstance(a, dict) else {}))
                    return ""
            except Exception:
                pass
            return m.group(0)
        cleaned = _XML_TC_RE.sub(_repl_xml, cleaned)

    # Strip any trailing Muse control tokens
    cleaned = cleaned.replace("<|eom|>", "").replace("<|eot|>", "").strip()
    return cleaned, calls


def format_tools_system_block(tools: Optional[list[dict[str, Any]]], arch: str) -> str:
    """Render OpenAI tool specs into the architecture's native tool-calling prompt block."""
    if not tools:
        return ""
    fn_specs: list[dict[str, Any]] = []
    for t in tools:
        if t.get("type") == "function" and isinstance(t.get("function"), dict):
            fn_specs.append(t["function"])
        elif "name" in t:
            fn_specs.append(t)
    if not fn_specs:
        return ""

    if "muse" in arch:
        lines = [
            "In this environment you have access to a set of tools you can use to answer the user's question.",
            "",
            'You can invoke a function by writing a "<atem:function_calls>" block like the following:',
            "<atem:function_calls>",
            '<atem:invoke name="$FUNCTION_NAME">',
            '<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>',
            "...",
            "</atem:invoke>",
            "</atem:function_calls>",
            "",
            "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.",
            "Here are the functions available in JSONSchema format:",
            "// Tool metadata",
            '{"name": "", "description": ""}',
            "// Function schemas",
        ]
        for fn in fn_specs:
            p = dict(fn.get("parameters") or {"type": "object", "properties": {}})
            p.setdefault("additionalProperties", False)
            lines.append(json.dumps({
                "name": fn.get("name", ""),
                "description": fn.get("description", ""),
                "parameters": p,
            }, ensure_ascii=False))
        lines.extend([
            "",
            "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:",
            "",
            "to=example_function_name_1",
            "",
            "<atem:function_calls>",
            '<atem:invoke name="example_function_name_1">',
            '<atem:parameter name="example_parameter_1">value_1</atem:parameter>',
            "</atem:invoke>",
            "</atem:function_calls>",
            "",
            "Tool Use Constraints:",
            "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.",
        ])
        return "\n".join(lines)

    if arch == "qwen35":
        lines = [
            "# Tools",
            "",
            "You have access to the following functions:",
            "",
            "<tools>",
        ]
        for fn in fn_specs:
            lines.append(json.dumps({"type": "function", "function": fn}, ensure_ascii=False))
        lines.extend([
            "</tools>",
            "",
            "If you choose to call a function ONLY reply in the following format with NO suffix:",
            "",
            "<tool_call>",
            "<function=example_function_name>",
            "<parameter=example_parameter_1>",
            "value_1",
            "</parameter>",
            "</function>",
            "</tool_call>",
        ])
        return "\n".join(lines)

    # Default ChatML / Llama JSON tool block
    lines = [
        "# Tools",
        "",
        "You may call one or more functions to assist with the user query.",
        "<tools>",
    ]
    for fn in fn_specs:
        lines.append(json.dumps({"type": "function", "function": fn}, ensure_ascii=False))
    lines.extend([
        "</tools>",
        "",
        "For each function call, return a json object within <tool_call></tool_call> tags:",
        '<tool_call>{"name": <function-name>, "arguments": <args-json-object>}</tool_call>',
    ])
    return "\n".join(lines)
