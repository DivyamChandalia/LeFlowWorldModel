"""Grid-maze helpers for the teleport-required goal set (teleport_goals.py): free cells, 4-neighbourhood, BFS path."""
from collections import deque


def maze_graph(m):
    free = {(i, j) for i in range(m.shape[0]) for j in range(m.shape[1]) if m[i, j] == 0}
    nb = {c: [(c[0] + di, c[1] + dj) for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)) if (c[0] + di, c[1] + dj) in free] for c in free}
    return free, nb


def bfs_path(nb, src, dst):
    prev = {src: None}
    q = deque([src])
    while q:
        c = q.popleft()
        if c == dst:
            break
        for n in nb[c]:
            if n not in prev:
                prev[n] = c
                q.append(n)
    if dst not in prev:
        return None
    path, c = [], dst
    while c is not None:
        path.append(c)
        c = prev[c]
    return path[::-1]
