"""Static-batch decode-step latency of SGLang 0.3.4 (same code path as the server: ModelRunner + CUDA graphs),
using sglang.bench_latency's helpers. Prints one JSON line per (batch, input_len).
Usage: python bench_decode_step.py <server args...> --batch-size 1 4 16 --input-len 1024 --output-len 32"""
import argparse, itertools, json, logging, sys
import numpy as np
import sglang.bench_latency as bl
from sglang.srt.server_args import ServerArgs, PortArgs

parser = argparse.ArgumentParser()
ServerArgs.add_cli_args(parser); bl.BenchArgs.add_cli_args(parser)
args = parser.parse_args()
sa = ServerArgs.from_cli_args(args); ba = bl.BenchArgs.from_cli_args(args)
logging.basicConfig(level=logging.WARNING)
bl._set_envs_and_config(sa)
model_runner, _ = bl.load_model(sa, PortArgs.init_new(sa), 0)
quiet = lambda *a, **k: None
reqs = bl.prepare_synthetic_inputs_for_latency_test(ba.batch_size[0], ba.input_len[0])
bl.latency_test_run_once("warmup", model_runner, quiet, reqs, ba.batch_size[0], ba.input_len[0], 8, sa.device)
for bs, il in itertools.product(ba.batch_size, ba.input_len):
    reqs = bl.prepare_synthetic_inputs_for_latency_test(bs, il)
    try:
        r = bl.latency_test_run_once("x", model_runner, quiet, reqs, bs, il, ba.output_len[0], sa.device)
    except Exception as e:  # e.g. OOM of the one-shot prefill for big batches
        print(f"SKIP bs={bs} il={il}: {type(e).__name__}", flush=True)
        import torch; torch.cuda.empty_cache(); continue
    finally:
        model_runner.req_to_token_pool.clear(); model_runner.token_to_kv_pool.clear()
    if r is None: continue
    print("RESULT " + json.dumps(dict(backend=sa.attention_backend, context_length=model_runner.model_config.context_len,
        cuda_graph=not sa.disable_cuda_graph, batch_size=bs, input_len=il, output_len=ba.output_len[0],
        prefill_ms=1e3 * r["prefill_latency"], decode_step_ms=1e3 * r["median_decode_latency"])), flush=True)
