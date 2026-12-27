from dataclasses import dataclass, field
from typing import Tuple, Set, List, Union
from src.constants import DIRECTIONS, BOARD_SIZE, WALL_GRID_SIZE

PawnMove = Tuple[str, Tuple[int, int]]               # ('MOVE', (r, c))
WallMove = Tuple[str, Tuple[int, int, str]]          # ('WALL', (wr, wc, orientation))
Action = Union[PawnMove, WallMove]

@dataclass
class QuoridorState:
    p1_pos: Tuple[int, int] = (0, 4)
    p2_pos: Tuple[int, int] = (8, 4)
    p1_walls: int = 10
    p2_walls: int = 10
    turn: int = 1
    placed_walls: Set[Tuple[int, int, str]] = field(default_factory=set)
    blocked_edges: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = field(default_factory=set)

    def block_edge(self, r1: int, c1: int, r2: int, c2: int) -> None:
        self.blocked_edges.add(((r1, c1), (r2, c2)))
        self.blocked_edges.add(((r2, c2), (r1, c1)))

    def is_blocked(self, r1: int, c1: int, r2: int, c2: int) -> bool:
        return ((r1, c1), (r2, c2)) in self.blocked_edges

    def register_wall(self, wr: int, wc: int, orientation: str) -> None:
        self.placed_walls.add((wr, wc, orientation))
        if orientation == 'H':
            self.block_edge(wr, wc, wr + 1, wc)
            self.block_edge(wr, wc + 1, wr + 1, wc + 1)
        elif orientation == 'V':
            self.block_edge(wr, wc, wr, wc + 1)
            self.block_edge(wr + 1, wc, wr + 1, wc + 1)

    @property
    def current_player_pos(self) -> Tuple[int, int]:
        return self.p1_pos if self.turn == 1 else self.p2_pos

    @property
    def opponent_pos(self) -> Tuple[int, int]:
        return self.p2_pos if self.turn == 1 else self.p1_pos

    @property
    def current_player_walls(self) -> int:
        return self.p1_walls if self.turn == 1 else self.p2_walls

    @property
    def is_terminal(self) -> bool:
        """Terminal condition triggers when P1 hits row 8 or P2 hits row 0."""
        return self.p1_pos[0] == 8 or self.p2_pos[0] == 0

    @property
    def winner(self) -> Union[int, None]:
        if self.p1_pos[0] == 8:
            return 1
        if self.p2_pos[0] == 0:
            return 2
        return None

    def _in_bounds(self, r: int, c: int) -> bool:
        return 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE

    def get_legal_pawn_moves(self) -> List[Tuple[int, int]]:
        if self.is_terminal:
            return []

        cr, cc = self.current_player_pos
        opp_r, opp_c = self.opponent_pos
        valid_moves: List[Tuple[int, int]] = []

        for dr, dc in DIRECTIONS.values():
            nr, nc = cr + dr, cc + dc

            # Out of bounds or wall between current and adjacent target cell
            if not self._in_bounds(nr, nc) or self.is_blocked(cr, cc, nr, nc):
                continue

            # Standard move if adjacent cell is vacant
            if (nr, nc) != (opp_r, opp_c):
                valid_moves.append((nr, nc))
                continue

            # --- Adjacent cell has opponent: Jump logic ---
            straight_r, straight_c = opp_r + dr, opp_c + dc
            straight_blocked = (
                not self._in_bounds(straight_r, straight_c)
                or self.is_blocked(opp_r, opp_c, straight_r, straight_c)
            )

            if not straight_blocked:
                # 1. Straight jump is clear
                valid_moves.append((straight_r, straight_c))
            else:
                # 2. Straight jump blocked: check both perpendicular side branches
                # For any unit direction (dr, dc), 90-degree rotations are (dc, -dr) and (-dc, dr)
                perpendicular_dirs = [(dc, -dr), (-dc, dr)]

                for pdr, pdc in perpendicular_dirs:
                    diag_r, diag_c = opp_r + pdr, opp_c + pdc
                    if self._in_bounds(diag_r, diag_c) and not self.is_blocked(opp_r, opp_c, diag_r, diag_c):
                        valid_moves.append((diag_r, diag_c))

        return valid_moves


    def block_edge(self, r1: int, c1: int, r2: int, c2: int) -> None:
        self.blocked_edges.add(((r1, c1), (r2, c2)))
        self.blocked_edges.add(((r2, c2), (r1, c1)))

    def unblock_edge(self, r1: int, c1: int, r2: int, c2: int) -> None:
        self.blocked_edges.discard(((r1, c1), (r2, c2)))
        self.blocked_edges.discard(((r2, c2), (r1, c1)))

    def is_blocked(self, r1: int, c1: int, r2: int, c2: int) -> bool:
        return ((r1, c1), (r2, c2)) in self.blocked_edges

    @staticmethod
    def _wall_edges(
        wr: int, wc: int, orientation: str
    ) -> Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]:
        if orientation == 'H':
            return (wr, wc, wr + 1, wc), (wr, wc + 1, wr + 1, wc + 1)
        if orientation == 'V':
            return (wr, wc, wr, wc + 1), (wr + 1, wc, wr + 1, wc + 1)
        raise ValueError(f"Invalid wall orientation: {orientation!r}")

    def register_wall(self, wr: int, wc: int, orientation: str) -> None:
        e1, e2 = self._wall_edges(wr, wc, orientation)
        self.placed_walls.add((wr, wc, orientation))
        self.block_edge(*e1)
        self.block_edge(*e2)


    def can_place_wall(self, wr: int, wc: int, orientation: str) -> bool:
        if self.current_player_walls <= 0:
            return False

        if orientation not in ('H', 'V'):
            return False

        if not (0 <= wr < WALL_GRID_SIZE and 0 <= wc < WALL_GRID_SIZE):
            return False

        if (wr, wc, orientation) in self.placed_walls:
            return False

        opposite_orientation = 'V' if orientation == 'H' else 'H'
        if (wr, wc, opposite_orientation) in self.placed_walls:
            return False

        if orientation == 'H':
            if (wr, wc - 1, 'H') in self.placed_walls or (wr, wc + 1, 'H') in self.placed_walls:
                return False
        else:
            if (wr - 1, wc, 'V') in self.placed_walls or (wr + 1, wc, 'V') in self.placed_walls:
                return False

        # --- Speculative placement + BFS path legality guard ---
        from src.pathfinding import has_path_to_goal

        e1, e2 = self._wall_edges(wr, wc, orientation)
        self.block_edge(*e1)
        self.block_edge(*e2)
        try:
            return (
                has_path_to_goal(self, self.p1_pos, 8)
                and has_path_to_goal(self, self.p2_pos, 0)
            )
        finally:
            self.unblock_edge(*e1)
            self.unblock_edge(*e2)

    def _is_horizontally_symmetric(self) -> bool:
        """Return True if the entire board state is invariant under left-right reflection (c <-> 8 - c)."""
        if self.p1_pos[1] != BOARD_SIZE - 1 - self.p2_pos[1]:
            # P1 and P2 need not mirror each other vertically, only each pawn's own column must sit on col 4
            pass
        if self.p1_pos[1] != 4 or self.p2_pos[1] != 4:
            return False

        for wr, wc, ori in self.placed_walls:
            if ori == 'H':
                # Horizontal wall spans cols (wc, wc+1); mirror spans (7-wc, 8-wc) -> anchor 7 - wc
                mirror = (wr, WALL_GRID_SIZE - 1 - wc, 'H')
            else:
                # Vertical wall sits between cols wc and wc+1; mirror sits between 7-wc and 8-wc -> anchor 7 - wc
                mirror = (wr, WALL_GRID_SIZE - 1 - wc, 'V')
            if mirror not in self.placed_walls:
                return False

        return True

    def _is_relevant_wall(
        self,
        wr: int,
        wc: int,
        orientation: str,
        anchor_cells: Set[Tuple[int, int]],
    ) -> bool:
        """Return True if wall connects to an existing wall or lies near a pawn/shortest path."""
        # 1. Adjacent / connected to an already placed wall (extends barriers or forms L/T-junctions)
        for pwr, pwc, _ in self.placed_walls:
            if abs(pwr - wr) <= 2 and abs(pwc - wc) <= 2:
                return True

        # 2. Directly affects cells along either pawn's position or current shortest path
        wall_cells = ((wr, wc), (wr, wc + 1), (wr + 1, wc), (wr + 1, wc + 1))
        for r, c in wall_cells:
            if (r, c) in anchor_cells:
                return True

        return False

    def get_legal_actions(
        self,
        prune_symmetry: bool = True,
        prune_irrelevant: bool = True,
    ) -> List[Action]:
        """Aggregate legal pawn steps, jumps, and non-blocking wall placements.

        Args:
            prune_symmetry: Drop mirror-image walls when the board is left-right symmetric.
            prune_irrelevant: Restrict wall candidates to those near pawns, shortest paths,
                existing walls, or board edges to keep the search branching factor tractable.
        """
        if self.is_terminal:
            return []

        actions: List[Action] = []

        # 1. Pawn moves & jumps first (natural move-ordering priority for Phase 3 search)
        for target in self.get_legal_pawn_moves():
            actions.append(('MOVE', target))

        if self.current_player_walls <= 0:
            return actions

        from src.pathfinding import get_shortest_path

        symmetric = prune_symmetry and self._is_horizontally_symmetric()

        # Precompute cells along both players' shortest paths + 1-cell neighborhood
        anchor_cells: Set[Tuple[int, int]] = set()
        if prune_irrelevant:
            p1_path = get_shortest_path(self, self.p1_pos, 8) or [self.p1_pos]
            p2_path = get_shortest_path(self, self.p2_pos, 0) or [self.p2_pos]
            anchor_cells.update(p1_path)
            anchor_cells.update(p2_path)
            for pr, pc in (self.p1_pos, self.p2_pos):
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        anchor_cells.add((pr + dr, pc + dc))

        # 2. Non-blocking wall placements
        for wr in range(WALL_GRID_SIZE):
            for wc in range(WALL_GRID_SIZE):
                # When symmetric, mirror column is (7 - wc); skip right-half duplicates (wc >= 4)
                if symmetric and wc >= WALL_GRID_SIZE // 2:
                    continue

                for orientation in ('H', 'V'):
                    if prune_irrelevant and not self._is_relevant_wall(wr, wc, orientation, anchor_cells):
                        continue

                    if self.can_place_wall(wr, wc, orientation):
                        actions.append(('WALL', (wr, wc, orientation)))

        return actions

    def apply_pawn_move(self, target_r: int, target_c: int) -> 'QuoridorState':
        return QuoridorState(
            p1_pos=(target_r, target_c) if self.turn == 1 else self.p1_pos,
            p2_pos=(target_r, target_c) if self.turn == 2 else self.p2_pos,
            p1_walls=self.p1_walls,
            p2_walls=self.p2_walls,
            turn=2 if self.turn == 1 else 1,
            placed_walls=set(self.placed_walls),
            blocked_edges=set(self.blocked_edges)
        )

    def apply_wall_placement(self, wr: int, wc: int, orientation: str) -> 'QuoridorState':
        if not self.can_place_wall(wr, wc, orientation):
            raise ValueError(f"Illegal wall placement at ({wr}, {wc}, {orientation})")

        new_state = QuoridorState(
            p1_pos=self.p1_pos,
            p2_pos=self.p2_pos,
            p1_walls=self.p1_walls - 1 if self.turn == 1 else self.p1_walls,
            p2_walls=self.p2_walls - 1 if self.turn == 2 else self.p2_walls,
            turn=2 if self.turn == 1 else 1,
            placed_walls=set(self.placed_walls),
            blocked_edges=set(self.blocked_edges)
        )
        new_state.register_wall(wr, wc, orientation)
        return new_state