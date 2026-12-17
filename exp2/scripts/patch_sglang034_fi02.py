"""Patch SGLang 0.3.4 so that it runs with FlashInfer 0.2.0.post1.
The only API break is the removed private helper
flashinfer.decode._grouped_size_compiled_for_decode_kernels (used to decide whether
decode uses the tensor-core kernel). We re-define it with the 0.1.6 semantics
(group sizes 1,2,4,8 have CUDA-core decode kernels -> no tensor cores).
Everything else (begin_forward/forward/forward_return_lse, data_type kwarg,
3-D tuple KV cache, sampling API) is still accepted by FlashInfer 0.2.0.post1 as
deprecated aliases."""
import sys, pathlib, sglang
p = pathlib.Path(sglang.__file__).parent / "srt/layers/attention/flashinfer_backend.py"
s = p.read_text()
old = "    from flashinfer.decode import _grouped_size_compiled_for_decode_kernels\n"
new = ("    try:\n"
       "        from flashinfer.decode import _grouped_size_compiled_for_decode_kernels\n"
       "    except ImportError:  # removed in flashinfer 0.2 (patched for exp2)\n"
       "        def _grouped_size_compiled_for_decode_kernels(num_qo_heads, num_kv_heads):\n"
       "            return (num_qo_heads // num_kv_heads) in [1, 2, 4, 8]\n")
if new in s:
    print("already patched"); sys.exit(0)
assert old in s, "pattern not found"
p.write_text(s.replace(old, new)); print("patched", p)
