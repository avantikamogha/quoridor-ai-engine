"""Alpha-Beta Pruning with Domain Move Ordering & Iterative Deepening."""

import random
import time
from typing import List, Optional, Set, Tuple
from src.state import QuoridorState, Action
from src.agents.baselines import BaseAgent
from src.agents.minimax import _apply_action
from src.pathfinding import get_shortest_path, shortest_path_length
from src.evaluation import (
    evaluate_state,
    DEFAULT_WALL_WEIGHT,
    TERMINAL_WIN_SCORE,
    TERMINAL_LOSS_SCORE,
)

Edge = Tuple[Tuple[int, int], Tuple[int, int]]


class SearchTimeout(Exception):
    """Raised internally when iterative deepening reaches its per-move time budget."""


class AlphaBetaAgent(BaseAgent):
    """Alpha-Beta search with cutoffs and move ordering."""

    def __init__(
        self,
        depth: int = 3,
        wall_weight: float = DEFAULT_WALL_WEIGHT,
        prune_symmetry: bool = True,
        prune_irrelevant: bool = True,
        use_move_ordering: bool = True,
        max_time_sec: Optional[float] = None,
        seed: Optional[int] = 42,
        name: Optional[str] = None,
    ) -> None:
        if depth < 1:
            raise ValueError("Search depth must be >= 1.")
        default_name = (
            "Agent 2: Minimax (Depth-2)"
            if depth == 2
            else "Agent 3: Alpha-Beta (Depth-3)"
            if depth == 3
            else f"Agent-3 (Alpha-Beta D{depth})"
        )
        super().__init__(name=name or default_name)
        self.depth = depth
        self.wall_weight = wall_weight
        self.prune_symmetry = prune_symmetry
        self.prune_irrelevant = prune_irrelevant
        self.use_move_ordering = use_move_ordering
        self.max_time_sec = max_time_sec
        self.rng = random.Random(seed)
        self._nodes_explored = 0
        self._leaf_evaluations = 0
        self._cutoffs = 0
        self._deadline: Optional[float] = None

    def _order_actions(self, state: QuoridorState, actions: List[Action]) -> List[Action]:
        """Sort legal actions to maximize early alpha-beta cutoffs:
          1. Pawn advancements sorted by shortest BFS distance to mover's goal row.
          2. High-impact walls that cut edges on the opponent's current shortest path.
          3. Remaining walls sorted by proximity to the opponent's pawn.
        """
        if len(actions) <= 1:
            return actions

        mover = state.turn
        my_goal = 8 if mover == 1 else 0
        opp_pos = state.opponent_pos
        opp_goal = 0 if mover == 1 else 8
        opp_r, opp_c = opp_pos

        # Precompute undirected edges along the opponent's current shortest path
        opp_path = get_shortest_path(state, opp_pos, opp_goal) or []
        opp_path_edges: Set[Edge] = set()
        for u, v in zip(opp_path, opp_path[1:]):
            opp_path_edges.add((u, v))
            opp_path_edges.add((v, u))

        pawn_actions: List[Tuple[int, Action]] = []
        blocking_walls: List[Tuple[int, Action]] = []
        other_walls: List[Tuple[int, Action]] = []

        for action in actions:
            action_type, payload = action
            if action_type == 'MOVE':
                tr, tc = payload
                if tr == my_goal:
                    dist = -1  # Immediate win searched first
                else:
                    d = shortest_path_length(state, (tr, tc), my_goal)
                    dist = d if d is not None else 999
                pawn_actions.append((dist, action))
            else:
                wr, wc, ori = payload
                # Distance from wall center to opponent pawn
                dist_to_opp = abs(wr - opp_r) + abs(wc - opp_c)
                if ori == 'H':
                    cuts_opp = (
                        ((wr, wc), (wr + 1, wc)) in opp_path_edges
                        or ((wr, wc + 1), (wr + 1, wc + 1)) in opp_path_edges
                    )
                else:
                    cuts_opp = (
                        ((wr, wc), (wr, wc + 1)) in opp_path_edges
                        or ((wr + 1, wc), (wr + 1, wc + 1)) in opp_path_edges
                    )

                if cuts_opp:
                    blocking_walls.append((dist_to_opp, action))
                else:
                    other_walls.append((dist_to_opp, action))

        pawn_actions.sort(key=lambda item: item[0])
        blocking_walls.sort(key=lambda item: item[0])
        other_walls.sort(key=lambda item: item[0])

        ordered: List[Action] = [a for _, a in pawn_actions]
        ordered.extend(a for _, a in blocking_walls)
        ordered.extend(a for _, a in other_walls)
        return ordered

    def _get_ordered_actions(self, state: QuoridorState) -> List[Action]:
        actions = state.get_legal_actions(
            prune_symmetry=self.prune_symmetry,
            prune_irrelevant=self.prune_irrelevant,
        )
        if self.use_move_ordering:
            return self._order_actions(state, actions)
        return actions

    def _alphabeta(
        self,
        state: QuoridorState,
        depth: int,
        alpha: float,
        beta: float,
        ai_player: int,
    ) -> float:
        if self._deadline is not None and (self._nodes_explored & 63) == 0:
            if time.perf_counter() >= self._deadline:
                raise SearchTimeout()

        self._nodes_explored += 1

        if state.is_terminal:
            self._leaf_evaluations += 1
            if state.winner == ai_player:
                return TERMINAL_WIN_SCORE + depth
            return TERMINAL_LOSS_SCORE - depth

        if depth == 0:
            self._leaf_evaluations += 1
            return evaluate_state(state, ai_player=ai_player, wall_weight=self.wall_weight)

        actions = self._get_ordered_actions(state)

        is_maximizing = (state.turn == ai_player)
        if is_maximizing:
            value = float("-inf")
            for action in actions:
                child = _apply_action(state, action)
                score = self._alphabeta(child, depth - 1, alpha, beta, ai_player)
                if score > value:
                    value = score
                if value > alpha:
                    alpha = value
                if alpha >= beta:
                    self._cutoffs += 1
                    break
            return value
        else:
            value = float("inf")
            for action in actions:
                child = _apply_action(state, action)
                score = self._alphabeta(child, depth - 1, alpha, beta, ai_player)
                if score < value:
                    value = score
                if value < beta:
                    beta = value
                if beta <= alpha:
                    self._cutoffs += 1
                    break
            return value

    def _search_fixed_depth(
        self,
        state: QuoridorState,
        target_depth: int,
        root_actions: List[Action],
    ) -> Tuple[Action, float, List[Action]]:
        ai_player = state.turn
        alpha = float("-inf")
        beta = float("inf")
        best_score = float("-inf")
        best_actions: List[Action] = []

        for action in root_actions:
            child = _apply_action(state, action)
            score = self._alphabeta(child, target_depth - 1, alpha - 1e-9, beta, ai_player)

            if score > best_score + 1e-9:
                best_score = score
                best_actions = [action]
                if best_score > alpha:
                    alpha = best_score
            elif abs(score - best_score) <= 1e-9:
                best_actions.append(action)

        chosen = self.rng.choice(best_actions)
        return chosen, best_score, best_actions

    def choose_action(self, state: QuoridorState) -> Action:
        if state.is_terminal:
            raise ValueError("Cannot choose an action from a terminal state.")

        t0 = time.perf_counter()
        self._nodes_explored = 1
        self._leaf_evaluations = 0
        self._cutoffs = 0
        self._deadline = (t0 + self.max_time_sec) if self.max_time_sec is not None else None

        root_actions = self._get_ordered_actions(state)

        # Fixed-depth search when no time budget is set
        if self.max_time_sec is None:
            chosen, best_score, _ = self._search_fixed_depth(state, self.depth, root_actions)
            elapsed = time.perf_counter() - t0
            self.last_search_stats = {
                "nodes_explored": float(self._nodes_explored),
                "leaf_evaluations": float(self._leaf_evaluations),
                "cutoffs": float(self._cutoffs),
                "completed_depth": float(self.depth),
                "time_elapsed": elapsed,
                "best_score": best_score,
            }
            return chosen

        # Iterative deepening up to self.depth within max_time_sec budget
        chosen_action = root_actions[0]
        best_score = float("-inf")
        completed_depth = 0

        for d in range(1, self.depth + 1):
            try:
                action, score, _ = self._search_fixed_depth(state, d, root_actions)
                chosen_action = action
                best_score = score
                completed_depth = d
                # Promote principal move to front of root_actions for the next deeper iteration
                if chosen_action in root_actions:
                    root_actions.remove(chosen_action)
                    root_actions.insert(0, chosen_action)
                if best_score >= TERMINAL_WIN_SCORE:
                    break
            except SearchTimeout:
                break

        elapsed = time.perf_counter() - t0
        self.last_search_stats = {
            "nodes_explored": float(self._nodes_explored),
            "leaf_evaluations": float(self._leaf_evaluations),
            "cutoffs": float(self._cutoffs),
            "completed_depth": float(completed_depth),
            "time_elapsed": elapsed,
            "best_score": best_score,
        }
        return chosen_action