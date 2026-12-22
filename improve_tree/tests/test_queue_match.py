import argparse
import random

import torch
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.schedule_policy import SchedulePolicy
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.sampling.sampling_params import SamplingParams


class FullMatchCache(RadixCache):
    def resume_match(self, key, node, length, limit):
        value, node = self.match_prefix(key[:limit])
        self.values = {**getattr(self, "values", {}), tuple(key[:limit]): value}
        return node, len(value), limit


def make_request(rid, ids):
    return Req(rid, "", list(ids), SamplingParams())


def dump(node):
    children = sorted(node.children.items())
    return [list(node.key), node.lock_ref, [dump(child) for _, child in children]]


class Replica:
    def __init__(self, cache, policy):
        self.cache, self.policy = cache, SchedulePolicy(policy, cache)
        self.queue, self.running, self.evicted = [], [], []

    def insert(self, ids, first):
        self.cache.insert(ids, torch.arange(first, first + len(ids)))

    def evict(self, count):
        self.cache.evict(count, lambda value: self.evicted.extend(value.tolist()))

    def admit(self):
        request = self.queue.pop(0)
        request.init_next_round_input(None)
        self.cache.inc_lock_ref(request.last_node)
        self.running.append(request)
        return request

    def finish(self, index, first):
        request = self.running.pop(index)
        self.cache.dec_lock_ref(request.last_node)
        self.insert(request.origin_input_ids, first)


def run(seed, steps, policy):
    rng = random.Random(seed)
    full = Replica(FullMatchCache(None, None), policy)
    resumed = Replica(RadixCache(None, None), policy)
    replicas, seen, first, checks = (full, resumed), [[]], 0, 0
    for step in range(steps):
        action = rng.random()
        if action < 0.3:
            base = rng.choice(seen)
            ids = base[: rng.randint(0, len(base))]
            ids = ids + [rng.randint(0, 3) for _ in range(rng.randint(2, 12))]
            seen.append(ids)
            for replica in replicas:
                replica.queue.append(make_request(step, ids))
        elif action < 0.5 and len(seen) > 1:
            ids = rng.choice(seen[1:])
            ids = tuple(ids) if rng.random() < 0.3 else list(ids)
            for replica in replicas:
                replica.insert(ids, first)
            first += len(ids)
        elif action < 0.65:
            count = rng.randint(1, 30)
            for replica in replicas:
                replica.evict(count)
        elif action < 0.7 and full.queue:
            index = rng.randrange(len(full.queue))
            for replica in replicas:
                replica.queue.pop(index)
        elif action < 0.8 and full.running:
            index = rng.randrange(len(full.running))
            for replica in replicas:
                replica.finish(index, first)
            first += len(seen[-1]) + 100
        elif full.queue:
            for replica in replicas:
                replica.policy.calc_priority(replica.queue)
            assert [r.rid for r in full.queue] == [r.rid for r in resumed.queue]
            for a, b in zip(full.queue, resumed.queue):
                assert a.queue_match[1:] == b.queue_match[1:]
                assert list(a.queue_match[0].key) == list(b.queue_match[0].key)
                checks += 1
            for _ in range(rng.randint(0, min(2, len(full.queue)))):
                expected = full.cache.values[tuple(full.queue[0].adjust_max_prefix_ids())]
                a, b = (replica.admit() for replica in replicas)
                assert a.prefix_indices.tolist() == b.prefix_indices.tolist() == expected.tolist()
                assert a.extend_input_len == b.extend_input_len
        assert dump(full.cache.root_node) == dump(resumed.cache.root_node)
        assert full.evicted == resumed.evicted
        assert full.cache.evictable_size() == resumed.cache.evictable_size()
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--steps", type=int, default=150)
    args = parser.parse_args()
    for policy in ("lpm", "dfs-weight"):
        checks = sum(run(args.seed + i, args.steps, policy) for i in range(args.runs))
        print(f"{policy}: {checks} matches equal to a full match")
