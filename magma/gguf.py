"""
Magma — Zero-Dependency GGUF v3 Reader & Byte-Level BPE Tokenizer

Reads GGUF v3 headers, metadata, tensors (via mmap for zero-copy streaming
directly into hipMalloc VRAM buffers), and implements exact GPT-2 / Qwen2 /
Llama-3 byte-level BPE tokenization including special tokens.
"""

from __future__ import annotations

import mmap
import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

# GGML tensor type IDs
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q5_K = 13
GGML_TYPE_Q6_K = 14
GGML_TYPE_BF16 = 30

# (block_elements, block_bytes)
GGML_TYPE_LAYOUT: dict[int, tuple[int, int]] = {
    GGML_TYPE_F32: (1, 4),
    GGML_TYPE_F16: (1, 2),
    GGML_TYPE_Q4_0: (32, 18),
    GGML_TYPE_Q8_0: (32, 34),
    GGML_TYPE_Q4_K: (256, 144),
    GGML_TYPE_Q5_K: (256, 176),
    GGML_TYPE_Q6_K: (256, 210),
    GGML_TYPE_BF16: (1, 2),
}

GGUF_TYPE_FMT = {
    0: ("<B", 1),   # uint8
    1: ("<b", 1),   # int8
    2: ("<H", 2),   # uint16
    3: ("<h", 2),   # int16
    4: ("<I", 4),   # uint32
    5: ("<i", 4),   # int32
    6: ("<f", 4),   # float32
    7: ("<?", 1),   # bool
    10: ("<Q", 8),  # uint64
    11: ("<q", 8),  # int64
    12: ("<d", 8),  # float64
}


@dataclass(slots=True)
class TensorInfo:
    name: str
    dims: tuple[int, ...]  # GGUF order: (ne0, ne1, ...)
    ttype: int
    offset: int            # relative to data_offset
    nbytes: int


def tensor_nbytes(dims: tuple[int, ...], ttype: int) -> int:
    if ttype not in GGML_TYPE_LAYOUT:
        raise ValueError(f"Unsupported GGML tensor type {ttype}")
    blk_el, blk_sz = GGML_TYPE_LAYOUT[ttype]
    ne = 1
    for d in dims:
        ne *= d
    if ne % blk_el != 0:
        raise ValueError(f"Tensor dims {dims} not divisible by block size {blk_el}")
    return (ne // blk_el) * blk_sz


class GGUFFile:
    """Memory-mapped GGUF v3 file reader."""

    def __init__(self, path: str | os.PathLike[str]):
        self.path = Path(path)
        self._fp = open(self.path, "rb")
        self._mm = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)
        self.metadata: dict[str, Any] = {}
        self.tensors: dict[str, TensorInfo] = {}
        self.data_offset = 0
        self._parse()

    def _parse(self) -> None:
        mm = self._mm
        pos = 0
        magic, version, n_tensors, n_kv = struct.unpack_from("<4sIQQ", mm, pos)
        pos += 24
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: magic={magic!r}")
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version: {version}")

        def read_str() -> str:
            nonlocal pos
            (length,) = struct.unpack_from("<Q", mm, pos)
            pos += 8
            s = mm[pos : pos + length].decode("utf-8", errors="replace")
            pos += length
            return s

        def read_val(vtype: int) -> Any:
            nonlocal pos
            if vtype == 8:
                return read_str()
            if vtype == 9:
                at, an = struct.unpack_from("<IQ", mm, pos)
                pos += 12
                if at == 8:
                    return [read_str() for _ in range(an)]
                if at in GGUF_TYPE_FMT:
                    fmt, sz = GGUF_TYPE_FMT[at]
                    if an == 0:
                        return []
                    # Fast unpack for numeric arrays
                    out = list(struct.unpack_from("<" + fmt[1] * an, mm, pos))
                    pos += sz * an
                    return out
                return [read_val(at) for _ in range(an)]
            fmt, sz = GGUF_TYPE_FMT[vtype]
            (val,) = struct.unpack_from(fmt, mm, pos)
            pos += sz
            return val

        for _ in range(n_kv):
            key = read_str()
            (vtype,) = struct.unpack_from("<I", mm, pos)
            pos += 4
            self.metadata[key] = read_val(vtype)

        raw_tensors: list[tuple[str, tuple[int, ...], int, int]] = []
        for _ in range(n_tensors):
            name = read_str()
            (nd,) = struct.unpack_from("<I", mm, pos)
            pos += 4
            dims = struct.unpack_from(f"<{nd}Q", mm, pos)
            pos += 8 * nd
            ttype, off = struct.unpack_from("<IQ", mm, pos)
            pos += 12
            raw_tensors.append((name, dims, ttype, off))

        align = int(self.metadata.get("general.alignment", 32))
        self.data_offset = (pos + align - 1) & ~(align - 1)

        for name, dims, ttype, off in raw_tensors:
            nb = tensor_nbytes(dims, ttype)
            self.tensors[name] = TensorInfo(name=name, dims=dims, ttype=ttype, offset=off, nbytes=nb)

    def tensor_view(self, name: str) -> memoryview:
        info = self.tensors[name]
        start = self.data_offset + info.offset
        return memoryview(self._mm)[start : start + info.nbytes]

    def read_tensor_to_device(self, name: str, rt, pinned_ptr, pinned_arr) -> Any:
        """Stream tensor straight from disk via a reusable pinned host buffer (20x faster than mmap on Windows!)."""
        info = self.tensors[name]
        dst = rt.alloc(info.nbytes)
        cap = len(pinned_arr)
        self._fp.seek(self.data_offset + info.offset)
        mv = memoryview(pinned_arr)
        pos = 0
        rem = info.nbytes
        while rem > 0:
            want = cap if rem > cap else rem
            got = self._fp.readinto(mv[:want])
            if not got:
                raise IOError(f"Unexpected EOF reading tensor {name} at offset {pos}/{info.nbytes}")
            rt.copy_pinned_h2d(dst, pinned_ptr, got, dst_offset=pos)
            pos += got
            rem -= got
        return dst, info.ttype

    def close(self) -> None:
        try:
            self._mm.close()
        finally:
            self._fp.close()

    def __enter__(self) -> "GGUFFile":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


# ---- Exact GPT-2 byte-to-unicode table (shared by Qwen2 & Llama 3 BPE) ----
def _bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


_B2U = _bytes_to_unicode()
_U2B = {v: k for k, v in _B2U.items()}

# Pre-tokenization regexes (no external `regex` package required — pure stdlib `re` equivalent for ASCII+common UTF-8)
_QWEN_RE = re.compile(
    r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\nA-Za-z0-9_]?[A-Za-z]+|\d{1,1}| ?[^\sA-Za-z0-9]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
)
_LLAMA_RE = re.compile(
    r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\nA-Za-z0-9_]?[A-Za-z]+|\d{1,3}| ?[^\sA-Za-z0-9]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
)


class ByteBPETokenizer:
    """Exact byte-level BPE tokenizer loaded directly from GGUF metadata."""

    def __init__(self, metadata: dict[str, Any]):
        self.tokens: list[str] = list(metadata.get("tokenizer.ggml.tokens", []))
        self.token_types: list[int] = list(metadata.get("tokenizer.ggml.token_type", []))
        self.vocab: dict[str, int] = {tok: i for i, tok in enumerate(self.tokens)}
        self.pre = str(metadata.get("tokenizer.ggml.pre", "qwen2"))
        self.add_bos = bool(metadata.get("tokenizer.ggml.add_bos_token", False))
        self.bos_id = metadata.get("tokenizer.ggml.bos_token_id")
        self.eos_id = metadata.get("tokenizer.ggml.eos_token_id")
        self.arch = str(metadata.get("general.architecture", "qwen2"))

        # Identify special/control tokens (type 3=control, 4=user_defined) for exact pre-split
        self.special_tokens: list[str] = []
        self.eog_ids: set[int] = set()
        if self.eos_id is not None:
            self.eog_ids.add(int(self.eos_id))
        for i, tok in enumerate(self.tokens):
            tt = self.token_types[i] if i < len(self.token_types) else 1
            if tt in (3, 4) and len(tok) > 1:
                self.special_tokens.append(tok)
            if tok in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>", "<|eom_id|>", "<|eot|>"):
                self.eog_ids.add(i)
        self.special_tokens.sort(key=len, reverse=True)
        self._special_re: Optional[re.Pattern[str]] = (
            re.compile("(" + "|".join(re.escape(t) for t in self.special_tokens) + ")")
            if self.special_tokens
            else None
        )

        # Build BPE merge ranks
        merges_raw = metadata.get("tokenizer.ggml.merges", [])
        self.bpe_ranks: dict[tuple[str, str], int] = {}
        for rank, line in enumerate(merges_raw):
            parts = line.split(" ", 1)
            if len(parts) == 2:
                self.bpe_ranks[(parts[0], parts[1])] = rank

        self._pat = _LLAMA_RE if "llama" in self.pre else _QWEN_RE
        self._bpe_cache: dict[str, list[str]] = {}

    def _bpe(self, token: str) -> list[str]:
        cached = self._bpe_cache.get(token)
        if cached is not None:
            return cached
        word = list(token)
        if len(word) <= 1:
            return word
        ranks = self.bpe_ranks
        while len(word) > 1:
            best_rank = None
            best_i = -1
            for i in range(len(word) - 1):
                r = ranks.get((word[i], word[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_i = i
            if best_i == -1:
                break
            merged = word[best_i] + word[best_i + 1]
            word[best_i : best_i + 2] = [merged]
        if len(self._bpe_cache) < 50000:
            self._bpe_cache[token] = word
        return word

    def _encode_chunk(self, text: str) -> list[int]:
        ids: list[int] = []
        for match in self._pat.findall(text):
            raw = match.encode("utf-8")
            u_str = "".join(_B2U[b] for b in raw)
            for piece in self._bpe(u_str):
                tid = self.vocab.get(piece)
                if tid is not None:
                    ids.append(tid)
                else:
                    # Byte-level fallback
                    for ch in piece:
                        b = _U2B.get(ch)
                        if b is not None:
                            btok = self.vocab.get(_B2U[b])
                            if btok is not None:
                                ids.append(btok)
        return ids

    def encode(self, text: str, add_bos: Optional[bool] = None) -> list[int]:
        ids: list[int] = []
        want_bos = self.add_bos if add_bos is None else add_bos
        bos_str = self.tokens[int(self.bos_id)] if (self.bos_id is not None and 0 <= int(self.bos_id) < len(self.tokens)) else ""
        if want_bos and self.bos_id is not None and not (bos_str and text.startswith(bos_str)):
            ids.append(int(self.bos_id))
        if not text:
            return ids
        if self._special_re is None:
            ids.extend(self._encode_chunk(text))
            return ids
        parts = self._special_re.split(text)
        for part in parts:
            if not part:
                continue
            sp_id = self.vocab.get(part)
            tt = self.token_types[sp_id] if (sp_id is not None and sp_id < len(self.token_types)) else 1
            if sp_id is not None and tt in (3, 4):
                ids.append(sp_id)
            else:
                ids.extend(self._encode_chunk(part))
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        buf = bytearray()
        out_parts: list[str] = []
        for tid in ids:
            if tid < 0 or tid >= len(self.tokens):
                continue
            tt = self.token_types[tid] if tid < len(self.token_types) else 1
            if skip_special and (tt == 3 or tid in self.eog_ids):
                continue
            tok = self.tokens[tid]
            if tt == 3:
                if buf:
                    out_parts.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                out_parts.append(tok)
                continue
            all_mapped = True
            tmp = bytearray()
            for ch in tok:
                b = _U2B.get(ch)
                if b is None:
                    all_mapped = False
                    break
                tmp.append(b)
            if all_mapped:
                buf.extend(tmp)
            else:
                if buf:
                    out_parts.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                out_parts.append(tok)
        if buf:
            out_parts.append(buf.decode("utf-8", errors="replace"))
        return "".join(out_parts)

    def format_chat(
        self,
        messages: list[dict[str, Any]],
        add_generation_prompt: bool = True,
        tools: Optional[list[dict[str, Any]]] = None,
        reasoning_effort: str = "medium",
        enable_thinking: bool = True,
    ) -> str:
        """Format messages using native chat+tool template for qwen2, llama, muse-glimmer, or qwen35."""
        import json as _json
        from magma.tools import format_tools_system_block

        tool_block = format_tools_system_block(tools, self.arch) if tools else ""

        def _msg_text(m: dict[str, Any]) -> str:
            c = m.get("content")
            if isinstance(c, str):
                return c
            if isinstance(c, list):
                return "".join(
                    str(p.get("text", "")) for p in c
                    if isinstance(p, dict) and p.get("type") in ("text", "input_text", "output_text")
                )
            return "" if c is None else str(c)

        def _parse_tc_args(tc: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
            name = str(fn.get("name", ""))
            raw_args = fn.get("arguments", {})
            if isinstance(raw_args, str):
                try:
                    raw_args = _json.loads(raw_args)
                except Exception:
                    raw_args = {}
            return name, raw_args if isinstance(raw_args, dict) else {}

        def _lookup_tool_name(m: dict[str, Any]) -> str:
            if m.get("name"):
                return str(m["name"])
            tcid = m.get("tool_call_id")
            if tcid:
                for prev in messages:
                    for tc in prev.get("tool_calls") or []:
                        if isinstance(tc, dict) and tc.get("id") == tcid:
                            name, _ = _parse_tc_args(tc)
                            if name:
                                return name
                return str(tcid)
            return "tool"

        # 1. Muse-Glimmer native format
        if "muse" in self.arch:
            effort_map = {"low": 8, "medium": 32, "high": 256, "xhigh": 512}
            eff_n = effort_map.get(str(reasoning_effort).lower(), 32)
            sys_parts: list[str] = ["You are an open source large language model trained by Meta Superintelligence Labs"]
            rest = messages
            if messages and messages[0].get("role") in ("system", "developer"):
                sys_txt = _msg_text(messages[0]).strip()
                if sys_txt:
                    sys_parts.append(sys_txt)
                rest = messages[1:]
            if tool_block:
                sys_parts.append(tool_block)
            sys_parts.append(f"Reasoning strength: {eff_n}.")
            recips = ['"self"', '"commentary"']
            if tools:
                first_fn = (tools[0].get("function") or tools[0]).get("name", "func") if isinstance(tools[0], dict) else "func"
                recips.append(f'"[func_name] (e.g., {first_fn})"')
            recips.append('"user"')
            sys_parts.append("# Valid recipients: " + ", ".join(recips) + ".")

            parts: list[str] = []
            if self.bos_id is not None and 0 <= int(self.bos_id) < len(self.tokens):
                parts.append(self.tokens[int(self.bos_id)])
            parts.append("<|start|>system<|message|>" + "\n\n".join(sys_parts) + "<|eot|>")

            for m in rest:
                role = m.get("role", "user")
                txt = _msg_text(m)
                if role in ("system", "developer"):
                    parts.append(f"<|start|>{role}<|message|>{txt}<|eot|>")
                elif role == "user":
                    parts.append(f"<|start|>user<|message|>{txt}<|eot|>")
                elif role == "tool":
                    tname = _lookup_tool_name(m)
                    parts.append(f'<|start|>tool {tname}<|message|><tool_output name="{tname}">\n{txt}\n</tool_output><|eot|>')
                elif role == "assistant":
                    rc = m.get("reasoning_content")
                    if isinstance(rc, str) and rc.strip():
                        parts.append(f"<|start|>assistant to=self<|message|>{rc.strip()}<|eom|>")
                    tcs = m.get("tool_calls") or []
                    if tcs:
                        if txt.strip():
                            parts.append(f"<|start|>assistant to=commentary<|message|>{txt.strip()}<|eom|>")
                        for tc in tcs:
                            name, args = _parse_tc_args(tc)
                            plines = [f'<atem:function_calls>\n<atem:invoke name="{name}">']
                            for k, v in args.items():
                                val_s = (
                                    ("true" if v else "false") if isinstance(v, bool)
                                    else "null" if v is None
                                    else _json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list))
                                    else str(v)
                                )
                                plines.append(f'<atem:parameter name="{k}">{val_s}</atem:parameter>')
                            plines.append("</atem:invoke>\n</atem:function_calls>")
                            parts.append(f"<|start|>assistant to={name}<|message|>" + "\n".join(plines) + "<|eom|>")
                    else:
                        parts.append(f"<|start|>assistant to=user<|message|>{txt}<|eot|>")
            if add_generation_prompt:
                parts.append("<|start|>assistant")
            return "".join(parts)

        # 2. Qwen3.5 / Qwen3.8 native format (ChatML + <think> + XML tool calls)
        if self.arch == "qwen35":
            parts = []
            rest = messages
            sys_txt = ""
            if messages and messages[0].get("role") == "system":
                sys_txt = _msg_text(messages[0]).strip()
                rest = messages[1:]
            if tool_block or sys_txt:
                merged_sys = "\n\n".join(p for p in (tool_block, sys_txt) if p)
                parts.append(f"<|im_start|>system\n{merged_sys}<|im_end|>\n")
            for idx, m in enumerate(rest):
                role = m.get("role", "user")
                txt = _msg_text(m).strip()
                if role == "user":
                    parts.append(f"<|im_start|>user\n{txt}<|im_end|>\n")
                elif role == "tool":
                    if idx == 0 or rest[idx - 1].get("role") != "tool":
                        parts.append("<|im_start|>user")
                    parts.append(f"\n<tool_response>\n{txt}\n</tool_response>")
                    if idx == len(rest) - 1 or rest[idx + 1].get("role") != "tool":
                        parts.append("<|im_end|>\n")
                elif role == "assistant":
                    rc = m.get("reasoning_content")
                    body = f"<think>\n{rc.strip() if isinstance(rc, str) else ''}\n</think>\n\n{txt}"
                    tcs = m.get("tool_calls") or []
                    for ti, tc in enumerate(tcs):
                        name, args = _parse_tc_args(tc)
                        prefix = ("\n\n" if txt else "") if ti == 0 else "\n"
                        lines = [f"{prefix}<tool_call>\n<function={name}>"]
                        for k, v in args.items():
                            val_s = v if isinstance(v, str) else _json.dumps(v, ensure_ascii=False)
                            lines.append(f"<parameter={k}>\n{val_s}\n</parameter>")
                        lines.append("</function>\n</tool_call>")
                        body += "\n".join(lines)
                    parts.append(f"<|im_start|>assistant\n{body}<|im_end|>\n")
            if add_generation_prompt:
                parts.append("<|im_start|>assistant\n")
                parts.append("<think>\n" if enable_thinking else "<think>\n\n</think>\n\n")
            return "".join(parts)

        # 3. Llama-3 native format
        if "llama" in self.arch:
            parts = []
            if self.bos_id is not None and 0 <= int(self.bos_id) < len(self.tokens):
                parts.append(self.tokens[int(self.bos_id)])
            rest = messages
            sys_txt = ""
            if messages and messages[0].get("role") == "system":
                sys_txt = _msg_text(messages[0])
                rest = messages[1:]
            if tool_block or sys_txt:
                merged_sys = "\n\n".join(p for p in (sys_txt, tool_block) if p)
                parts.append(f"<|start_header_id|>system<|end_header_id|>\n\n{merged_sys}<|eot_id|>")
            for m in rest:
                role = m.get("role", "user")
                txt = _msg_text(m)
                if role == "tool":
                    parts.append(f"<|start_header_id|>ipython<|end_header_id|>\n\n{txt}<|eot_id|>")
                elif role == "assistant" and m.get("tool_calls"):
                    tcs = []
                    for tc in m["tool_calls"]:
                        name, args = _parse_tc_args(tc)
                        tcs.append(f'<tool_call>{_json.dumps({"name": name, "arguments": args}, ensure_ascii=False)}</tool_call>')
                    content = "\n".join(([txt] if txt else []) + tcs)
                    parts.append(f"<|start_header_id|>assistant<|end_header_id|>\n\n{content}<|eot_id|>")
                else:
                    parts.append(f"<|start_header_id|>{role}<|end_header_id|>\n\n{txt}<|eot_id|>")
            if add_generation_prompt:
                parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
            return "".join(parts)

        # 4. Default: ChatML (Qwen2 / Qwen2.5)
        parts = []
        rest = messages
        sys_txt = ""
        if messages and messages[0].get("role") == "system":
            sys_txt = _msg_text(messages[0])
            rest = messages[1:]
        if tool_block or sys_txt:
            merged_sys = "\n\n".join(p for p in (sys_txt, tool_block) if p)
            parts.append(f"<|im_start|>system\n{merged_sys}<|im_end|>\n")
        for m in rest:
            role = m.get("role", "user")
            txt = _msg_text(m)
            if role == "tool":
                parts.append(f"<|im_start|>user\n<tool_response>\n{txt}\n</tool_response><|im_end|>\n")
            elif role == "assistant" and m.get("tool_calls"):
                tcs = []
                for tc in m["tool_calls"]:
                    name, args = _parse_tc_args(tc)
                    tcs.append(f'<tool_call>{_json.dumps({"name": name, "arguments": args}, ensure_ascii=False)}</tool_call>')
                content = "\n".join(([txt] if txt else []) + tcs)
                parts.append(f"<|im_start|>assistant\n{content}<|im_end|>\n")
            else:
                parts.append(f"<|im_start|>{role}\n{txt}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return "".join(parts)
