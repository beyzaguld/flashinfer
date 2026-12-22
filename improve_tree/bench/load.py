import argparse
import asyncio
import json
import math
import os
import time

import aiohttp
import numpy as np
from transformers import AutoTokenizer

STREAM_CHARS = 24_000_000
LOCAL_ARGS = {"host", "port", "model", "dataset", "token_cache", "output", "texts"}


def token_stream(args):
    if os.path.exists(args.token_cache):
        return np.load(args.token_cache)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    with open(args.dataset) as f:
        conversations = json.load(f)
    texts, chars = [], 0
    for conversation in conversations:
        for message in conversation["conversations"]:
            texts.append(message["value"])
            chars += len(message["value"])
        if chars > STREAM_CHARS:
            break
    encoded = tokenizer(texts, add_special_tokens=False)["input_ids"]
    ids = np.concatenate([np.array(x, np.int32) for x in encoded])
    partial = f"{args.token_cache}.{os.getpid()}.npy"
    np.save(partial, ids)
    os.replace(partial, args.token_cache)
    return ids


def split_prefixes(ids, args):
    prefixes, start = [[]], 0
    for level in args.levels:
        length, children = map(int, level.split(":"))
        parents, prefixes = prefixes, []
        for parent in parents:
            for _ in range(children):
                prefixes.append(parent + ids[start : start + length].tolist())
                start += length
    return prefixes, start


def draw_requests(args):
    rng = np.random.default_rng(args.seed)
    var = np.log(1 + args.unique_cv**2)
    unique = rng.lognormal(np.log(args.unique) - var / 2, np.sqrt(var), args.num)
    unique = np.clip(unique, 8, 16 * args.unique).astype(int)
    outputs = rng.integers(args.out_min, args.out_max + 1, args.num)
    apps = rng.integers(0, args.apps, args.num)
    ids = token_stream(args)
    prefixes, start = split_prefixes(ids, args)
    total = int(unique.sum())
    offset = start + int(rng.integers(0, max(1, len(ids) - start - total - 1)))
    requests = []
    for app, length, output in zip(apps, unique, outputs):
        prompt = prefixes[app] + ids[offset : offset + length].tolist()
        requests.append((prompt, int(output)))
        offset += int(length)
    return prefixes, requests


def draw_sessions(args):
    rng = np.random.default_rng(args.seed)
    ids = token_stream(args)
    prefixes, start = split_prefixes(ids, args)
    cursor = start + int(rng.integers(0, 500_000))

    def text(length):
        nonlocal cursor
        begin = cursor
        cursor = begin + length if begin + 2 * length < len(ids) else start
        return ids[begin : begin + length].tolist()

    def length(mean):
        var = np.log(2)
        return int(
            np.clip(rng.lognormal(np.log(mean) - var / 2, np.sqrt(var)), 8, 12 * mean)
        )

    sessions = []
    for _ in range(args.sessions):
        app = int(min(rng.zipf(1.5) - 1, args.apps - 1)) if args.apps > 1 else 0
        turns = []
        for _ in range(int(rng.integers(args.turns_min, args.turns_max + 1))):
            forks = rng.random() < args.fork
            branches = int(rng.integers(2, args.branch + 1)) if forks else 1
            turns.append(
                [
                    (
                        text(int(rng.integers(12, 48))),
                        int(rng.integers(args.out_min, args.out_max + 1)),
                        text(length(args.tool)),
                    )
                    for _ in range(branches)
                ]
            )
        sessions.append((app, text(length(args.task)), turns))
    return prefixes, sessions


class Client:
    def __init__(self, session, url):
        self.session = session
        self.url = url
        self.records = []
        self.last_session = None

    async def generate(self, ids, max_new_tokens, samples=1, record=True):
        start = time.perf_counter()
        if samples > 1:
            await self.stream(ids, 1, 0)
        outputs = await asyncio.gather(
            *[self.stream(ids, max_new_tokens, int(samples > 1)) for _ in range(samples)]
        )
        if record:
            for stamps, cached, _ in outputs:
                self.records.append((start, stamps, len(ids), cached))
        return outputs[0][2]

    async def stream(self, ids, max_new_tokens, temperature):
        payload = {
            "input_ids": ids,
            "stream": True,
            "sampling_params": {
                "temperature": temperature,
                "max_new_tokens": max_new_tokens,
                "ignore_eos": True,
            },
        }
        stamps, last = [], None
        async with self.session.post(self.url, json=payload) as response:
            response.raise_for_status()
            async for line in response.content:
                if not line.startswith(b"data:") or b"[DONE]" in line:
                    continue
                now = time.perf_counter()
                last = json.loads(line[5:])
                count = last["meta_info"]["completion_tokens"]
                stamps += [now] * (count - len(stamps))
        return stamps, last["meta_info"].get("cached_tokens") or 0, last["text"]


async def run_requests(client, args, requests):
    if args.rate:
        gaps = np.random.default_rng(args.seed + 1).exponential(
            1 / args.rate, len(requests)
        )
        begin = time.perf_counter()

        async def submit(request, at):
            await asyncio.sleep(max(0, begin + at - time.perf_counter()))
            return await client.generate(*request, args.samples)

        return await asyncio.gather(*map(submit, requests, np.cumsum(gaps)))

    queue = iter(enumerate(requests))
    texts = [None] * len(requests)

    async def worker():
        for i, request in queue:
            texts[i] = await client.generate(*request, args.samples)

    await asyncio.gather(*[worker() for _ in range(args.concurrency)])
    return texts


async def run_agents(client, args, prefixes, sessions, tokenizer):
    queue = iter(sessions)

    async def agent():
        for app, task, turns in queue:
            client.last_session = time.perf_counter()
            context = prefixes[app] + task
            for calls in turns:
                replies = await asyncio.gather(
                    *[client.generate(context + ask, n) for ask, n, _ in calls]
                )
                for (ask, _, tool), reply in zip(calls, replies):
                    answer = tokenizer(reply, add_special_tokens=False)["input_ids"]
                    context = context + ask + answer + tool

    await asyncio.gather(*[agent() for _ in range(args.concurrency)])


def steady_rate(starts, stamps, concurrency, end):
    order = np.argsort(starts)
    begin = max(stamps[i][0] for i in order[:concurrency])
    end = end or max(starts)
    if end <= begin:
        return float("nan")
    tokens = np.concatenate(stamps)
    return ((tokens > begin) & (tokens <= end)).sum() / (end - begin)


def summarize(records, duration, concurrency, end):
    starts, stamps, prompts, cached = zip(*records)
    itl = np.concatenate([np.diff(s) for s in stamps]) * 1e3
    ttft = np.array([s[0] - t for s, t in zip(stamps, starts)]) * 1e3
    tpot = np.array([(s[-1] - s[0]) / max(1, len(s) - 1) for s in stamps]) * 1e3
    return {
        "requests": len(records),
        "duration_s": duration,
        "output_tok_s": sum(map(len, stamps)) / duration,
        "steady_tok_s": steady_rate(starts, stamps, concurrency, end),
        "tpot_mean_ms": tpot.mean(),
        "itl_p50_ms": np.percentile(itl, 50),
        "itl_p99_ms": np.percentile(itl, 99),
        "ttft_p50_ms": np.percentile(ttft, 50),
        "ttft_p99_ms": np.percentile(ttft, 99),
        "prompt_mean": np.mean(prompts),
        "cached_share": sum(cached) / sum(prompts),
    }


async def main(args):
    if args.workload == "agents":
        prefixes, work = draw_sessions(args)
        tokenizer = AutoTokenizer.from_pretrained(args.model)
    else:
        prefixes, work = draw_requests(args)
    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(limit=0, keepalive_timeout=2),
        timeout=aiohttp.ClientTimeout(total=1800),
        read_bufsize=2**22,
    ) as session:
        server = f"http://{args.host}:{args.port}"
        async with session.get(f"{server}/flush_cache") as response:
            response.raise_for_status()
        await asyncio.sleep(1)
        client = Client(session, f"{server}/generate")
        for prefix in filter(None, prefixes):
            await client.generate(prefix, 2, record=False)
        begin = time.perf_counter()
        if args.workload == "agents":
            await run_agents(client, args, prefixes, work, tokenizer)
        else:
            texts = await run_requests(client, args, work)
        duration = time.perf_counter() - begin
    rows = args.concurrency * getattr(args, "samples", 1)
    summary = summarize(client.records, duration, rows, client.last_session)
    settings = {k: v for k, v in vars(args).items() if k not in LOCAL_ARGS}
    record = {**settings, **{k: round(float(v), 3) for k, v in summary.items()}}
    print(json.dumps(record))
    if args.output:
        with open(args.output, "a") as f:
            f.write(json.dumps(record) + "\n")
    if getattr(args, "texts", ""):
        with open(args.texts, "w") as f:
            json.dump(texts, f)


def parse_args():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--host", default="127.0.0.1")
    common.add_argument("--port", type=int, default=30000)
    common.add_argument("--model", required=True)
    common.add_argument("--dataset", required=True)
    common.add_argument("--token-cache", default="sharegpt_tokens.npy")
    common.add_argument("--apps", type=int, default=1)
    common.add_argument("--prefix", type=int, default=8192)
    common.add_argument("--levels", nargs="+", metavar="TOKENS:CHILDREN")
    common.add_argument("--seed", type=int, default=1)
    common.add_argument("--name", default="")
    common.add_argument("--output", default="")

    parser = argparse.ArgumentParser()
    workloads = parser.add_subparsers(dest="workload", required=True)

    requests = workloads.add_parser("requests", parents=[common])
    requests.add_argument("--texts", default="")
    requests.add_argument("--num", type=int, default=160)
    requests.add_argument("--concurrency", type=int, default=64)
    requests.add_argument("--rate", type=float, default=0.0)
    requests.add_argument("--samples", type=int, default=1)
    requests.add_argument("--unique", type=int, default=512)
    requests.add_argument("--unique-cv", type=float, default=1.0)
    requests.add_argument("--out-min", type=int, default=96)
    requests.add_argument("--out-max", type=int, default=160)

    agents = workloads.add_parser("agents", parents=[common])
    agents.add_argument("--sessions", type=int, default=80)
    agents.add_argument("--concurrency", type=int, default=32)
    agents.add_argument("--task", type=int, default=400)
    agents.add_argument("--tool", type=int, default=250)
    agents.add_argument("--turns-min", type=int, default=2)
    agents.add_argument("--turns-max", type=int, default=5)
    agents.add_argument("--fork", type=float, default=0.3)
    agents.add_argument("--branch", type=int, default=4)
    agents.add_argument("--out-min", type=int, default=48)
    agents.add_argument("--out-max", type=int, default=160)
    args = parser.parse_args()
    if args.levels:
        levels = [tuple(map(int, level.split(":"))) for level in args.levels]
        args.prefix = sum(length for length, _ in levels)
        args.apps = math.prod(children for _, children in levels)
    else:
        args.levels = [f"{args.prefix}:{args.apps}"]
    return args


if __name__ == "__main__":
    asyncio.run(main(parse_args()))
