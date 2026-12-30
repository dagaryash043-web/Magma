"""Offline tests for the Muse sliding KV cache. No model or chat content required."""
import argparse
import math
import random
from types import SimpleNamespace
from ctypes import c_float as F, c_int as I
from array import array
from pathlib import Path
import sys

p = argparse.ArgumentParser()
p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
p.add_argument("--gpu", action="store_true")
args = p.parse_args()
sys.path.insert(0, str(args.root.resolve()))
from magma.engine import MagmaEngine, reusable_prefix, swa_capacity

CTX, WINDOW, CHUNK = 262144, 2048, 512
RING = swa_capacity(CTX, WINDOW, CHUNK)
assert RING == 4096
assert swa_capacity(3000, WINDOW, CHUNK) == 3000
assert swa_capacity(CTX, 0, CHUNK) == CTX
assert swa_capacity(CTX, WINDOW, 1) == WINDOW
assert reusable_prefix(50, RING, RING, WINDOW) == 50
assert reusable_prefix(4000, 10000, RING, WINDOW) == 0
assert reusable_prefix(9999, 10000, RING, WINDOW) == 9999
for end in [4097, 8192, CTX]:
    first = end - RING + WINDOW - 1
    assert reusable_prefix(first, end, RING, WINDOW) == first
    assert reusable_prefix(first-1, end, RING, WINDOW) == 0
print('Cache layout and prefix rewind tests passed')
if not args.gpu:
    sys.exit(0)

from magma.runtime import AmdRuntime
from magma.kernels import KERNEL_SOURCE, KERNEL_NAMES
from magma.sampler import SamplingParams, sample_logits
rt = AmdRuntime()
print("Compiling on", rt.device_name, flush=True)
ks, _ = rt.load_kernels(KERNEL_SOURCE, KERNEL_NAMES)
H, KV, D = 4, 2, 128
def launch(name, grid, threads, *a):
    ks[name].launch((*grid, 1), (threads, 1, 1), list(a), stream=rt.stream)

def floats(n, phase):
    b = rt.alloc(n*4)
    b.copy_from_host(array('f', (math.sin((i+phase)*0.071) for i in range(n))).tobytes())
    return b

# Compare identical absolute positions, rotated keys and values using full and
# circular GPU buffers. Include a batch whose writes cross the ring boundary.
def experiment(cap, end):
    k, v = [rt.alloc(cap * KV * D * 2, zero=True) for _ in range(2)]
    q = floats(CHUNK * H * D, 2)
    keys, vals = floats(CHUNK * KV * D, 5), floats(CHUNK * KV * D, 9)
    norm, pos = floats(D, 13), rt.alloc(4)
    out = rt.alloc(CHUNK * H * D * 4, zero=True)
    scale = F(1/math.sqrt(D))
    # The final batch needs all preceding WINDOW-1 entries.
    for start in range(end-WINDOW-CHUNK, end, CHUNK):
        launch("rope_kv_store_partial_f16_batch", (H, CHUNK), D, q.ptr, keys.ptr, vals.ptr,
               k.ptr, v.ptr, I(start), I(H), I(KV), I(D), I(D), I(cap), F(500000), I(1))
    launch("gqa_attn_prefill_f16", (H, CHUNK), 256, q.ptr, k.ptr, v.ptr, out.ptr,
           I(end-CHUNK), I(H), I(KV), I(D), I(cap), scale, I(WINDOW))
    rt.sync()
    prefill = out.copy_to_host_bytes()
    pos.copy_from_host(I(end))
    launch("qknorm_rope_kv_store_f16_dyn", (H, 1), D, q.ptr, keys.ptr, vals.ptr,
           norm.ptr, norm.ptr, k.ptr, v.ptr, pos.ptr, I(H), I(KV), I(D), I(D),
           I(cap), F(500000), I(1), F(1e-5))
    launch("gqa_attn_decode_f16_dyn", (H, 1), 256, q.ptr, k.ptr, v.ptr, out.ptr,
           pos.ptr, I(H), I(KV), I(D), I(cap), scale, I(WINDOW))
    rt.sync()
    decoded = out.copy_to_host_bytes(H*D*4)
    tiles,peaks = rt.alloc(H*cap*4),rt.alloc(H*16*4)
    for at in ([512,1023,1024,2047,2048,2168,4095,end] if end == 4096 else [end]):
        pos.copy_from_host(I(at))
        for win in ([WINDOW,0] if cap == CTX else [WINDOW]):
            chunks = []
            for name in ('gqa_attn_decode_f16_dyn','gqa_attn_decode_128_f16_dyn'):
                launch(name, (H,1), 256, q.ptr, k.ptr, v.ptr, out.ptr, pos.ptr,
                       I(H), I(KV), I(D), I(cap), scale, I(win))
                rt.sync()
                chunks.append(out.copy_to_host_bytes(H*D*4))
            assert chunks[0] == chunks[1], ('attention specialization changed the result',at,win)
            pitch = min(win or cap,1 << at.bit_length())
            launch("muse_scores",(H,pitch//128),256,q.ptr,k.ptr,tiles.ptr,peaks.ptr,pos.ptr,
                   I(H//KV),I(cap),scale,I(win),I(pitch))
            launch("muse_values",(H,1),256,tiles.ptr,peaks.ptr,v.ptr,out.ptr,pos.ptr,
                   I(H//KV),I(cap),I(win),I(pitch))
            rt.sync()
            assert chunks[0] == out.copy_to_host_bytes(H*D*4), ('tiled attention mismatch',at,win)
    for b in [k,v,q,keys,vals,norm,pos,out,tiles,peaks]:
        b.free()
    for result in (prefill, decoded):
        data = memoryview(result).cast('f')
        assert all(map(math.isfinite, data)) and max(data) > 1e-5
    return prefill, decoded

def global_position(index):
    # Muse's global attention has no RoPE. At two different positions the
    # same input must produce identical query, key and value rows.
    q, k, v = floats(H*D, 41), floats(KV*D, 15), floats(KV*D, 12)
    norm, pos = floats(D, 19), rt.alloc(4)
    kc, vc = (rt.alloc(CTX*KV*D*2) for _ in range(2))
    pos.copy_from_host(I(index))
    def state():
        rt.sync()
        return (q.copy_to_host_bytes(), *(buf.copy_to_host_bytes(D*2, (h*CTX+index)*D*2)
                for buf in (kc,vc) for h in range(KV)))
    initial = q.copy_to_host_bytes()
    launch("rope_kv_store_partial_f16_batch", (H,1), D, q.ptr, k.ptr, v.ptr, kc.ptr, vc.ptr,
           I(index), I(H), I(KV), I(D), I(0), I(CTX), F(500000), I(1))
    prefill = state()
    assert prefill[0] == initial
    launch("qknorm_rope_kv_store_f16_dyn", (H,1), D, q.ptr, k.ptr, v.ptr, norm.ptr, norm.ptr,
           kc.ptr, vc.ptr, pos.ptr, I(H), I(KV), I(D), I(0), I(CTX), F(500000), I(1), F(1e-5))
    decoded = state()
    for b in (q,k,v,norm,pos,kc,vc):
        b.free()
    return prefill,decoded

def sampler_checks():
    n, limit = 8192, 2048
    # Test the production sampling path without loading a model.
    obj = SimpleNamespace(rt=rt,kernels=ks,compact_sampling=True,
                          cfg=SimpleNamespace(vocab_size=n), _candidate_cap=limit,
                          _candidate_buf=rt.alloc(4+8*limit), _h_logits=(F*n)(),
                          d_out_tok=rt.alloc(4),d_logits=rt.alloc(4*n))
    try:
        for spread in (0.0, 0.5, 4, 100):
            values = array('f', [-min(35,spread*(i%411)) for i in range(n)])
            values[0] = values[4001] = values[7902] = 0.
            values[1:4] = array('f',[-12.6,-12.60001,-12.59999])
            obj.d_logits.copy_from_host(values.tobytes())
            obj.d_out_tok.copy_from_host(I(0))
            for extra in ({},dict(top_p=0.9),dict(min_p=0.02),dict(top_k=40),
                          dict(logit_bias={3:13}),dict(presence_penalty=0.5)):
                params = SamplingParams(temperature=.7,**extra)
                for seed in (31,71,103):
                    recent = [4001,4001,7902]
                    expected = sample_logits(list(values),params,recent,random.Random(seed))
                    actual = MagmaEngine._sample_from_gpu(obj,params,recent,random.Random(seed))
                    assert expected == actual, (spread,extra,seed,expected,actual)
        print('72 seeded sampling cases matched including ties, cutoff, penalties and overflow')
    finally:
        for buf in (obj.d_out_tok,obj.d_logits,obj._candidate_buf):
            buf.free()

try:
    sampler_checks()
    assert global_position(0) == global_position(CTX-1)
    print('Global KV and Q do not rotate at the context boundary')
    for end in (4096, 4333, 8193, CTX-1):
        ref = experiment(CTX, end)
        tst = experiment(RING, end)
        assert ref[0] == tst[0], ('prefill mismatch', end)
        assert ref[1] == tst[1], ('decode mismatch', end)
        print('FP16 prefill and decode byte-identical at position', end, flush=True)
finally:
    rt.close()

