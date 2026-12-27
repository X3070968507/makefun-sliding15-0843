"""Exact optimal solver for the 4x4 sliding 15-puzzle.

Input (stdin): one or more boards, each 16 integers 0..15 in row-major
order (0 is the blank), whitespace separated.  Output: the minimum
number of single-tile slides to reach the solved board, one per line.

Method: A* over 64-bit packed states with a bucket priority queue
(f values are small integers).  The heuristic is the maximum of three
additive pattern-database partitions (rows / columns / 2x2 blocks,
groups of 4,4,4,3 tiles, blank included in every group; see
gen_tables.py).  For each partition the four group codes are packed
into one integer (20 bits per group: blank nibble plus one nibble per
tile position), so a move updates a partition with a single addition
of a precomputed delta, and the heuristic is 12 table lookups.
"""
import base64
import lzma
import os
import sys

PARTITIONS = [
    [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15]],
    [[1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15], [4, 8, 12]],
    [[1, 2, 5, 6], [3, 4, 7, 8], [9, 10, 13, 14], [11, 12, 15]],
]
NEIGHBORS = []
for _i in range(16):
    _r, _c = divmod(_i, 4)
    NEIGHBORS.append(tuple((_r + dr) * 4 + (_c + dc)
                           for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                           if 0 <= _r + dr < 4 and 0 <= _c + dc < 4))
# (neighbour cell, its nibble shift) per blank cell, for the hot loop.
MOVES = [tuple((nb, 4 * nb) for nb in NEIGHBORS[i]) for i in range(16)]
GOAL = sum((i + 1) << (4 * i) for i in range(15))
MASK20 = (1 << 20) - 1

# DELTAS[p][tile<<8 | blank<<4 | new_blank]: change to partition p's
# packed code when `tile` slides from new_blank into blank.  Every
# group's blank nibble moves; the tile's own group also moves the
# tile nibble back into the old blank cell.
DELTAS = []
for _part in PARTITIONS:
    _d = [0] * 4096
    for _blank in range(16):
        for _nb in NEIGHBORS[_blank]:
            _base = sum((_nb - _blank) << (20 * _j) for _j in range(4))
            for _gi, _group in enumerate(_part):
                for _slot, _tile in enumerate(_group):
                    _d[(_tile << 8) | (_blank << 4) | _nb] = (
                        _base + ((_blank - _nb) << (20 * _gi + 4 * (_slot + 1))))
    DELTAS.append(_d)


def load_tables():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "tables.txt"), "rb") as fh:
        raw = lzma.decompress(base64.b85decode(fh.read().strip()))
    step = 1 << 20
    return [raw[i * step:(i + 1) * step] for i in range(12)]


TABLES = load_tables()
T0, T1, T2, T3, T4, T5, T6, T7, T8, T9, T10, T11 = TABLES
D0, D1, D2 = DELTAS


def heuristic(p0, p1, p2):
    s0 = (T0[p0 & MASK20] + T1[(p0 >> 20) & MASK20]
          + T2[(p0 >> 40) & MASK20] + T3[(p0 >> 60) & MASK20])
    s1 = (T4[p1 & MASK20] + T5[(p1 >> 20) & MASK20]
          + T6[(p1 >> 40) & MASK20] + T7[(p1 >> 60) & MASK20])
    s2 = (T8[p2 & MASK20] + T9[(p2 >> 20) & MASK20]
          + T10[(p2 >> 40) & MASK20] + T11[(p2 >> 60) & MASK20])
    return s0 if s0 >= s1 and s0 >= s2 else (s1 if s1 >= s2 else s2)


def solve(board):
    pos = [0] * 16
    for i, t in enumerate(board):
        pos[t] = i
    packed = []
    for part in PARTITIONS:
        p = 0
        for gi, group in enumerate(part):
            code = pos[0]
            for slot, tile in enumerate(group):
                code |= pos[tile] << (4 * (slot + 1))
            p |= code << (20 * gi)
        packed.append(p)
    state = 0
    for i, t in enumerate(board):
        state |= t << (4 * i)
    blank = pos[0]
    p0, p1, p2 = packed
    # Bucket index f*128 + (127-g): within one f, deeper nodes (larger
    # g, smaller h) pop first.  The f-plateau is huge in this puzzle,
    # and diving along it cuts expansions roughly in half.
    buckets = [[] for _ in range(200 * 128)]
    cur = heuristic(p0, p1, p2) * 128 + 127
    buckets[cur].append((state, blank, p0, p1, p2, 0))
    closed = {state: 0}
    closed_get = closed.get
    moves = MOVES
    d0, d1, d2 = D0, D1, D2
    while True:
        bucket = buckets[cur]
        if not bucket:
            cur += 1
            continue
        state, blank, p0, p1, p2, g = bucket.pop()
        if closed_get(state, 999) < g:
            continue
        if state == GOAL:
            return g
        ng = g + 1
        shift_blank = 4 * blank
        for nb, shift_nb in moves[blank]:
            tile = (state >> shift_nb) & 15
            ns = state - (tile << shift_nb) + (tile << shift_blank)
            if closed_get(ns, 999) <= ng:
                continue
            closed[ns] = ng
            idx = (tile << 8) | (blank << 4) | nb
            q0 = p0 + d0[idx]
            q1 = p1 + d1[idx]
            q2 = p2 + d2[idx]
            # heuristic(q0, q1, q2) inlined: this runs per child node.
            s0 = (T0[q0 & MASK20] + T1[(q0 >> 20) & MASK20]
                  + T2[(q0 >> 40) & MASK20] + T3[(q0 >> 60) & MASK20])
            s1 = (T4[q1 & MASK20] + T5[(q1 >> 20) & MASK20]
                  + T6[(q1 >> 40) & MASK20] + T7[(q1 >> 60) & MASK20])
            s2 = (T8[q2 & MASK20] + T9[(q2 >> 20) & MASK20]
                  + T10[(q2 >> 40) & MASK20] + T11[(q2 >> 60) & MASK20])
            h = s0 if s0 >= s1 and s0 >= s2 else (s1 if s1 >= s2 else s2)
            bi = (ng + h) * 128 + (127 - ng)
            buckets[bi].append((ns, nb, q0, q1, q2, ng))
            if bi < cur:
                cur = bi


def main():
    data = sys.stdin.buffer.read().split()
    if not data and os.path.isdir("/input"):
        # Fallback for file-based harnesses: /input/<id>.in -> /output/<id>.out
        os.makedirs("/output", exist_ok=True)
        for name in sorted(os.listdir("/input")):
            if not name.endswith(".in"):
                continue
            with open(os.path.join("/input", name), "rb") as fh:
                nums = list(map(int, fh.read().split()))
            answers = [str(solve(nums[i:i + 16]))
                       for i in range(0, len(nums) - 15, 16)]
            with open(os.path.join("/output", name[:-3] + ".out"), "w") as fh:
                fh.write("\n".join(answers) + "\n")
        return
    nums = list(map(int, data))
    out = [str(solve(nums[i:i + 16])) for i in range(0, len(nums) - 15, 16)]
    sys.stdout.write("\n".join(out) + ("\n" if out else ""))


if __name__ == "__main__":
    main()
