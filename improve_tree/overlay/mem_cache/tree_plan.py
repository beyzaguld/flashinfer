import itertools

import numpy as np

JOINT_TOKENS = 256

_uid = itertools.count(1)


class TreePlan:
    def __init__(self, reqs):
        self.uid, self.bs = next(_uid), len(reqs)
        index, parent, end, count, leaf = {}, [0], [0], [0], []
        for req in reqs:
            node, path = req.last_node, []
            while id(node) not in index and getattr(node, "parent", None) is not None:
                path.append(node)
                node = node.parent
            above = index.get(id(node), 0)
            for node in reversed(path):
                parent.append(above)
                end.append(end[above] + len(node.key))
                count.append(0)
                above = index[id(node)] = len(parent) - 1
            count[above] += 1
            leaf.append(above)

        free = count.copy()
        for i in range(len(parent) - 1, 0, -1):
            count[parent[i]] += count[i]
        first, segment, nodes = [0] * len(parent), [-1] * len(parent), []
        for i in range(1, len(parent)):
            above = parent[i]
            first[i] = first[above] + free[above]
            free[above] += count[i]
            if count[i] < 2 or end[i] == end[above]:
                segment[i] = segment[above]
            elif segment[above] >= 0 and count[above] == count[i]:
                segment[i] = segment[above]
                nodes[segment[i]][3] = end[i]
            else:
                segment[i] = len(nodes)
                nodes.append([first[i], first[i] + count[i], end[above], end[i]])
        self.nodes = np.array(nodes, np.int32).reshape(-1, 4)

        self.order = np.empty(self.bs, np.int64)
        for row, i in enumerate(leaf):
            self.order[first[i]] = row
            first[i] += 1


class DecodeInfo:
    def __init__(self, plan, lens, slots):
        self.plan = plan
        self.lens = np.asarray(lens, np.int64)
        self.slots = np.asarray(slots, np.int64)


class ExtendInfo:
    def __init__(self, reqs, prefix, new, slots, num_decode):
        self.prefix = np.asarray(prefix, np.int64)
        self.new = np.asarray(new, np.int64)
        self.slots = np.asarray(slots, np.int64)
        self.num_decode = num_decode
        self.num_append = len(reqs) - num_decode
        self.appended = int(self.new[: self.num_append].sum())
        self.joint = bool(
            num_decode
            and self.appended <= JOINT_TOKENS
            and self.prefix[: self.num_append].all()
        )
        self.first_row = 0 if self.joint else self.num_append
        self.plan = TreePlan(reqs[self.first_row :]) if num_decode else None

    def positions(self):
        first = self.prefix - np.cumsum(self.new) + self.new
        rows = np.repeat(first, self.new)
        return rows + np.arange(len(rows))
