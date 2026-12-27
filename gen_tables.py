"""Generate the additive pattern-database tables shipped in tables.txt.

Three partitions of the 15 tiles into groups of 4,4,4,3 (rows, columns,
2x2 blocks).  Each group table is a blank-included pattern database:
the abstract state is the blank position plus the positions of the
group's tiles, packed as nibbles (blank in the low nibble, then one
nibble per tile).  Moving the blank through a non-group tile costs 0,
swapping it with a group tile costs 1, so the table value is a lower
bound on the number of moves of that group's tiles.  The four group
values of a partition sum to an admissible heuristic because every
real move moves exactly one tile, counted by exactly one group.

Tables are concatenated (each 2**20 bytes, the 3-tile groups use only
the low 2**16), lzma-compressed and base85-encoded into one long line.
"""
import base64
import lzma

PARTITIONS = [
    [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15]],      # rows
    [[1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15], [4, 8, 12]],      # columns
    [[1, 2, 5, 6], [3, 4, 7, 8], [9, 10, 13, 14], [11, 12, 15]],      # blocks
]

NEIGHBORS = []
for _i in range(16):
    _r, _c = divmod(_i, 4)
    NEIGHBORS.append([(_r + dr) * 4 + (_c + dc)
                      for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                      if 0 <= _r + dr < 4 and 0 <= _c + dc < 4])


def group_table(tiles):
    """0-1 BFS (Dial buckets) from the abstract goal state."""
    goal = 15  # blank home at cell 15
    for i, t in enumerate(tiles):
        goal |= (t - 1) << (4 * (i + 1))
    dist = bytearray(b"\x7f" * (1 << 20))
    dist[goal] = 0
    buckets = [[] for _ in range(64)]
    buckets[0].append(goal)
    for d in range(64):
        bucket = buckets[d]
        while bucket:
            code = bucket.pop()
            if dist[code] != d:
                continue
            blank = code & 15
            pos = [(code >> (4 * (i + 1))) & 15 for i in range(len(tiles))]
            for nb in NEIGHBORS[blank]:
                hit = -1
                for i, p in enumerate(pos):
                    if p == nb:
                        hit = i
                        break
                if hit < 0:
                    nc = code + (nb - blank)
                    if dist[nc] > d:
                        dist[nc] = d
                        bucket.append(nc)
                else:
                    nc = code + (nb - blank) + ((blank - nb) << (4 * (hit + 1)))
                    if dist[nc] > d + 1:
                        dist[nc] = d + 1
                        buckets[d + 1].append(nc)
    return bytes(dist)


def main():
    raw = b"".join(group_table(g) for part in PARTITIONS for g in part)
    packed = base64.b85encode(lzma.compress(raw, preset=9 | lzma.PRESET_EXTREME))
    with open("tables.txt", "wb") as fh:
        fh.write(packed + b"\n")
    print("raw", len(raw), "packed", len(packed))


if __name__ == "__main__":
    main()
