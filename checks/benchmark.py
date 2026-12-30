"""Measure an already loaded loopback server with an identical Muse token sequence."""
import argparse
import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("backend", choices=("magma", "llama"))
parser.add_argument("--root", type=Path, required=True, help="Parent directory of the magma package")
parser.add_argument("--model", type=Path, required=True)
parser.add_argument("--port", type=int)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
sys.path.insert(0, str(args.root.resolve()))
from magma.gguf import ByteBPETokenizer, GGUFFile

port = args.port or (3218 if args.backend == "magma" else 3219)
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
with GGUFFile(args.model) as gg:
    tokenizer = ByteBPETokenizer(gg.metadata)


def request(path, body=None):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/{path}",
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json"},
    )
    with opener.open(req, timeout=240) as response:
        return json.load(response)


def run(prompt):
    ids = tokenizer.encode(prompt)
    common = dict(temperature=0, seed=42, cache_prompt=False, stream=False, top_k=0, top_p=1)
    start = time.perf_counter()
    if args.backend == "magma":
        result = request("v1/completions", dict(common, prompt=prompt, max_tokens=256))
        wall = time.perf_counter() - start
        stats = request("stats")
        if stats["prefix_reused"] or result["usage"]["prompt_tokens"] != len(ids):
            raise RuntimeError("Unexpected prompt cache or token count")
        count, output = stats["prompt_tokens"], stats["gen_tokens"]
        pp, tg = stats["prompt_eval_ms"], stats["gen_ms"]
    else:
        result = request("completion", dict(common, prompt=ids, n_predict=256))
        wall = time.perf_counter() - start
        stats = result["timings"]
        count, output = stats["prompt_n"], stats["predicted_n"]
        pp, tg = stats["prompt_ms"], stats["predicted_ms"]
    if count != len(ids) or output != 256:
        raise RuntimeError(f"Expected {len(ids)}/256 tokens, got {count}/{output}")
    # Token one comes from prefill. Normalize both timers to the other 255 steps.
    return dict(prompt_tokens=count, output_tokens=output, prefill_ms=round(pp, 2),
                decode_ms=round(tg, 2), decode_tps=round((output - 1)*1000/tg, 2),
                wall_s=round(wall, 3))


if args.backend == "magma":
    context = request("v1/models")["data"][0]["context_length"]
else:
    context = request("props")["default_generation_settings"]["n_ctx"]
if context != 262144:
    raise RuntimeError(f"Unexpected context {context}")

question = "Write a detailed 650-word explanation of how thunderstorms form and move. Use plain language."
records = "".join(f"Station {n:04d} recorded light wind and variable clouds.\n" for n in range(420))
report = dict(backend=args.backend, context=context, weights=args.model.name, cases={})
for name, text in [("short", question), ("archive", records + "\n" + question)]:
    prompt = tokenizer.format_chat([dict(role="user", content=text)])
    if name == "short":
        run(prompt)  # discard warmup
    rows = []
    for _ in range(3):
        rows.append(run(prompt))
        print(name, rows[-1], flush=True)
    report["cases"][name] = dict(
        samples=rows,
        median={k: statistics.median(r[k] for r in rows) for k in rows[0]},
    )
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
