# Magma

Magma is a local GGUF inference engine for Windows AMD GPUs. It runs custom HIP kernels with rocBLAS prefill, a sliding attention cache and HIP graph decoding. Jarvis can use it through a loopback OpenAI-compatible API. This is a source beta.

## Tested configuration

- Windows x64, Python 3.14, RX 7900 XTX with 24 GiB of VRAM
- Matching AMD HIP, COMGR, rocBLAS and Tensile libraries installed locally
- Muse Glimmer 1.5 30B Q4_K_M with FP16 keys and values at 262,144 positions

The package uses the Python standard library at runtime. Obtain drivers, runtime libraries and model weights separately. The source also has code paths for other architectures. Verify each device and model before relying on it.

## Start the server

From the repository root in PowerShell, set these example paths to trusted files on your machine. Use a full path to the directory containing the matching HIP and COMGR DLLs, rocblas.dll and its rocblas/library folder. Omit MAGMA_ROCM_BIN if automatic discovery finds those files.

```powershell
$env:MAGMA_ROCM_BIN = 'C:\Program Files\AMD\ROCm\7.1\bin'
$model = Join-Path $HOME 'Models\Muse-Glimmer-1.5-30B-Uncensored\Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf'
python -B -m magma.server --model $model --ctx 262144 --port 3218
```

The standalone default is 4,096 positions. The command above explicitly requests the full Muse window. Close other large GPU workloads first. Model loading can take several minutes. Compiled kernels go to the current user's local application data folder under Magma/cache. Set MAGMA_CACHE_DIR to choose another private, writable directory.

In another terminal, check model availability.

```powershell
Invoke-RestMethod http://127.0.0.1:3218/health
Invoke-RestMethod http://127.0.0.1:3218/v1/models
$body = @{ messages = @(@{ role = 'user'; content = 'Reply with OK' }); max_tokens = 256; temperature = 0 } | ConvertTo-Json -Depth 5
Invoke-RestMethod http://127.0.0.1:3218/v1/chat/completions -Method Post -ContentType application/json -Body $body
```

The base URL is `http://127.0.0.1:3218/v1`. The server accepts local JSON API clients. It has no authentication, rejects browser-originated POSTs and binds only to loopback. Keep it on a trusted single-user machine. Use Ctrl+C to stop it. Do not forward the port.

## Pair with Jarvis

Place the Jarvis and Magma repository roots next to one another. From Jarvis, run `npm run magma -- --check` before starting either server. Then run `npm run magma` and select **Muse Glimmer · Magma 262K**. Use one server at a time. The Jarvis launcher checks the original model filename, metadata, port and GPU headroom.

## Verify

```powershell
python -B -m unittest discover -s tests -v
python -IBu checks/cache.py
# Requires the AMD runtime and a compatible GPU
python -IBu checks/cache.py --gpu
# Requires the server above, already loaded
python -IBu checks/benchmark.py magma --root . --model $model --out results.local.json
```

The offline suite uses fake request data. The GPU suite checks sampling, position handling and FP16 attention around ring-buffer boundaries. The benchmark generates 256 tokens per sample. It uses a warmup and three measured runs per input size. Use a fresh cache to compare runs. Prompt processing, output decoding and total wall time are reported separately. Configured capacity alone does not establish accurate recall across a filled 262K window.

## Contributing and licensing

See [contributing](CONTRIBUTING.md), [security](SECURITY.md) and [third-party components](THIRD_PARTY.md). The original project code is available under the [MIT License](LICENSE).
