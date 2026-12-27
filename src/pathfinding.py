"""Unweighted shortest-path (BFS & A*) engine for Quoridor wall legality and evaluation."""

from collections import deque
import heapq
from typing import Dict, List, Optional, Tuple
from src.constants import BOARD_SIZE, DIRECTIONS
from src.state import QuoridorState

Coord = Tuple[int, int]

_DIRS_SOUTH_FIRST: Tuple[Coord, ...] = (
    DIRECTIONS['S'],  # (1, 0) -> toward row 8 (P1 goal)
    DIRECTIONS['W'],  # (0, -1)
    DIRECTIONS['E'],  # (0, 1)
    DIRECTIONS['N'],  # (-1, 0)
)
_DIRS_NORTH_FIRST: Tuple[Coord, ...] = (
    DIRECTIONS['N'],  # (-1, 0) -> toward row 0 (P2 goal)
    DIRECTIONS['W'],  # (0, -1)
    DIRECTIONS['E'],  # (0, 1)
    DIRECTIONS['S'],  # (1, 0)
)
_DEFAULT_DIRS: Tuple[Coord, ...] = tuple(DIRECTIONS.values())


def _ordered_directions(start_r: int, target_row: int) -> Tuple[Coord, ...]:
    if target_row > start_r:
        return _DIRS_SOUTH_FIRST
    if target_row < start_r:
        return _DIRS_NORTH_FIRST
    return _DEFAULT_DIRS


def _validate_inputs(start: Coord, target_row: int) -> Tuple[int, int]:
    start_r, start_c = start
    if not (0 <= start_r < BOARD_SIZE and 0 <= start_c < BOARD_SIZE):
        raise ValueError(f"Start coordinate out of bounds: {start}")
    if not (0 <= target_row < BOARD_SIZE):
        raise ValueError(f"Target row out of bounds: {target_row}")
    return start_r, start_c


def shortest_path_length(
    state: QuoridorState,
    start: Coord,
    target_row: int,
    stats: Optional[Dict[str, int]] = None,
) -> Optional[int]:
    """Compute minimum orthogonal steps from `start` to `target_row` via BFS."""
    start_r, start_c = _validate_inputs(start, target_row)
    if start_r == target_row:
        if stats is not None:
            stats["nodes_expanded"] = 0
        return 0

    directions = _ordered_directions(start_r, target_row)
    visited = {start}
    queue: deque[Tuple[int, int, int]] = deque([(start_r, start_c, 0)])
    expanded = 0

    while queue:
        r, c, dist = queue.popleft()
        expanded += 1
        next_dist = dist + 1

        for dr, dc in directions:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE):
                continue

            neighbor = (nr, nc)
            if neighbor in visited or state.is_blocked(r, c, nr, nc):
                continue

            if nr == target_row:
                if stats is not None:
                    stats["nodes_expanded"] = expanded
                return next_dist

            visited.add(neighbor)
            queue.append((nr, nc, next_dist))

    if stats is not None:
        stats["nodes_expanded"] = expanded
    return None


def has_path_to_goal(
    state: QuoridorState,
    start: Coord,
    target_row: int,
) -> bool:
    """Return True if at least one valid path exists from `start` to `target_row`."""
    return shortest_path_length(state, start, target_row) is not None


def get_shortest_path(
    state: QuoridorState,
    start: Coord,
    target_row: int,
) -> Optional[List[Coord]]:
    """Reconstruct one shortest coordinate path from `start` to `target_row` via BFS."""
    start_r, start_c = _validate_inputs(start, target_row)
    if start_r == target_row:
        return [start]

    directions = _ordered_directions(start_r, target_row)
    parents: Dict[Coord, Optional[Coord]] = {start: None}
    queue: deque[Coord] = deque([start])

    while queue:
        r, c = queue.popleft()

        for dr, dc in directions:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE):
                continue

            neighbor = (nr, nc)
            if neighbor in parents or state.is_blocked(r, c, nr, nc):
                continue

            parents[neighbor] = (r, c)
            if nr == target_row:
                path: List[Coord] = []
                node: Optional[Coord] = neighbor
                while node is not None:
                    path.append(node)
                    node = parents[node]
                path.reverse()
                return path

            queue.append(neighbor)

    return None


# ---------------------------------------------------------------------------
#  A* Search (Manhattan vertical heuristic h(r, c) = |goal_row - r|)
# ---------------------------------------------------------------------------

def astar_shortest_path_length(
    state: QuoridorState,
    start: Coord,
    target_row: int,
    stats: Optional[Dict[str, int]] = None,
) -> Optional[int]:
    """Compute minimum orthogonal steps from `start` to `target_row` using A*.

    Heuristic: h(r, c) = |target_row - r| (admissible & consistent on unweighted grid).
    """
    start_r, start_c = _validate_inputs(start, target_row)
    if start_r == target_row:
        if stats is not None:
            stats["nodes_expanded"] = 0
        return 0

    directions = _ordered_directions(start_r, target_row)
    h0 = abs(target_row - start_r)

    # Heap entries: (f_score, h_score, tie_id, r, c)
    # Preferring smaller h_score breaks ties in favor of forward progress.
    open_heap: List[Tuple[int, int, int, int, int]] = [(h0, h0, 0, start_r, start_c)]
    best_g: Dict[Coord, int] = {start: 0}
    tie_id = 1
    expanded = 0

    while open_heap:
        f, h, _, r, c = heapq.heappop(open_heap)
        g = f - h

        # Skip stale heap entries if a cheaper route was already found
        if g > best_g.get((r, c), 10**9):
            continue

        if r == target_row:
            if stats is not None:
                stats["nodes_expanded"] = expanded
            return g

        expanded += 1
        next_g = g + 1

        for dr, dc in directions:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE):
                continue

            if state.is_blocked(r, c, nr, nc):
                continue

            neighbor = (nr, nc)
            if next_g < best_g.get(neighbor, 10**9):
                best_g[neighbor] = next_g
                nh = abs(target_row - nr)
                heapq.heappush(open_heap, (next_g + nh, nh, tie_id, nr, nc))
                tie_id += 1

    if stats is not None:
        stats["nodes_expanded"] = expanded
    return None


def astar_get_shortest_path(
    state: QuoridorState,
    start: Coord,
    target_row: int,
) -> Optional[List[Coord]]:
    """Reconstruct one shortest coordinate path from `start` to `target_row` via A*."""
    start_r, start_c = _validate_inputs(start, target_row)
    if start_r == target_row:
        return [start]

    directions = _ordered_directions(start_r, target_row)
    h0 = abs(target_row - start_r)

    open_heap: List[Tuple[int, int, int, int, int]] = [(h0, h0, 0, start_r, start_c)]
    best_g: Dict[Coord, int] = {start: 0}
    parents: Dict[Coord, Optional[Coord]] = {start: None}
    tie_id = 1

    while open_heap:
        f, h, _, r, c = heapq.heappop(open_heap)
        g = f - h
        curr = (r, c)

        if g > best_g.get(curr, 10**9):
            continue

        if r == target_row:
            path: List[Coord] = []
            node: Optional[Coord] = curr
            while node is not None:
                path.append(node)
                node = parents[node]
            path.reverse()
            return path

        next_g = g + 1
        for dr, dc in directions:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE):
                continue

            if state.is_blocked(r, c, nr, nc):
                continue

            neighbor = (nr, nc)
            if next_g < best_g.get(neighbor, 10**9):
                best_g[neighbor] = next_g
                parents[neighbor] = curr
                nh = abs(target_row - nr)
                heapq.heappush(open_heap, (next_g + nh, nh, tie_id, nr, nc))
                tie_id += 1

    return None