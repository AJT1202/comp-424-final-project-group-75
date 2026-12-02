"""Student agent v3: Iterative-deepening Alpha-Beta with TT, in-place search, and 70/30 heuristics."""
from __future__ import annotations

import time
import numpy as np

import constants
from agents.agent import Agent
from helpers import Move, LINES, get_valid_moves, check_winner, state_key
from store import register_agent

WIN_SCORE = 1_000_000

# Option 1: Weighted line counting (~70% primary decision driver with Option 2)
LINE_WEIGHTS = {
    3: (0, 25, 180),
    4: (0, 8, 40, 180),
}

# Option 2: Threat-based evaluation
THREAT_WEIGHT = 380
FORK_BONUS = 900
UNSTOPPABLE_BONUS = 1800
TURN_THREAT_BONUS = 1000

# Option 3: Material, piece safety, reserves, and buried pieces (~30% tie-breaker with Options 4-5)
TOP_PIECE_WEIGHTS = (2, 5, 10)
SCARCE_TOP_BONUS = (1, 2, 3)
VULNERABLE_PENALTY = 2
RESERVE_LARGE_WEIGHT = 4
RESERVE_MEDIUM_WEIGHT = 1
SCARCE_LARGE_BONUS = 1
BURIED_PIECE_PENALTY = (1, 2, 4)

# Option 4: Pinned / stuck pieces (uncovering rule)
HARD_PIN_PENALTY = 90
SOFT_PIN_PENALTY = 10
GUARD_PIN_PENALTY = 0

# Option 5: Positional square weights
POSITION_WEIGHT = 2

# Search & Transposition Table constants
REPETITION_PENALTY = 45
MAX_TT_SIZE = 150_000
TT_EXACT = 0
TT_LOWER = 1
TT_UPPER = 2


class _SearchTimeout(Exception):
    """Raised when the per-move time budget expires."""


def _compute_square_weights(board: np.ndarray, lines: tuple) -> list[list[int]]:
    """Count how many obstacle-free winning lines pass through each square."""
    n = constants.BOARD_SIZE
    weights = [[0] * n for _ in range(n)]
    for line in lines:
        if any(board[r, c, 0] == constants.OBSTACLE for r, c in line):
            continue
        for r, c in line:
            weights[r][c] += 1
    return weights


def _compute_cell_lines(board: np.ndarray, lines: tuple) -> list[list[tuple]]:
    """Map each cell (r, c) to the tuple of obstacle-free lines passing through it."""
    n = constants.BOARD_SIZE
    cell_lines = [[[] for _ in range(n)] for _ in range(n)]
    for line in lines:
        if any(board[r, c, 0] == constants.OBSTACLE for r, c in line):
            continue
        for r, c in line:
            cell_lines[r][c].append(line)
    return [[tuple(cell_lines[r][c]) for c in range(n)] for r in range(n)]


def _find_removed_size(board: np.ndarray, reserves: np.ndarray, player: int) -> int:
    """Identify which piece size (0, 1, or 2) had 1 piece removed at game start."""
    for s in range(constants.NUM_SIZES):
        on_board = int(np.count_nonzero(board[:, :, s] == player))
        if on_board + int(reserves[player, s]) < constants.INITIAL_RESERVE[s]:
            return s
    return -1


def _under_owner(board: np.ndarray, r: int, c: int, top_size: int) -> int:
    """Return the owner of the piece directly beneath `top_size` at (r, c), or EMPTY."""
    for s in range(top_size - 1, -1, -1):
        owner = int(board[r, c, s])
        if owner != constants.EMPTY:
            return owner
    return constants.EMPTY


def _has_line_fast(owners: list[list[int]], side: int, lines: tuple, win_len: int) -> bool:
    """Return True if `side` holds `win_len` top pieces in any line."""
    for line in lines:
        count = 0
        for r, c in line:
            if owners[r][c] == side:
                count += 1
            else:
                break
        if count == win_len:
            return True
    return False


def _max_usable_size(board: np.ndarray, owners: list[list[int]], sizes: list[list[int]],
                     reserves: np.ndarray, side: int, target_r: int, target_c: int,
                     lines: tuple, win_len: int) -> int:
    """Return the largest piece size `side` can safely put on (target_r, target_c), or -1."""
    for s in (constants.LARGE, constants.MEDIUM, constants.SMALL):
        if reserves[side, s] > 0:
            return s

    if not constants.ALLOW_MOVES:
        return -1

    opp = 3 - side
    best = -1
    orig_target_owner = owners[target_r][target_c]
    n = constants.BOARD_SIZE

    for r in range(n):
        row_owners = owners[r]
        row_sizes = sizes[r]
        for c in range(n):
            if (r == target_r and c == target_c) or row_owners[c] != side:
                continue
            s = row_sizes[c]
            if s <= best:
                continue

            orig_src_owner = row_owners[c]
            row_owners[c] = _under_owner(board, r, c, s)
            owners[target_r][target_c] = side
            safe = not _has_line_fast(owners, opp, lines, win_len)
            row_owners[c] = orig_src_owner
            owners[target_r][target_c] = orig_target_owner

            if safe:
                best = s
                if best == constants.LARGE:
                    return best
    return best


def _line_and_threat_score(board: np.ndarray, owners: list[list[int]], sizes: list[list[int]],
                           reserves: np.ndarray, side: int, lines: tuple, win_len: int) -> int:
    """Options 1 & 2: Compute weighted line progress and immediate threat score for `side`."""
    opp = 3 - side
    weights = LINE_WEIGHTS[win_len]
    score = 0
    threats = 0

    for line in lines:
        my_count = 0
        opp_count = 0
        blocked = False
        open_cell = None

        for r, c in line:
            owner = owners[r][c]
            if owner == constants.OBSTACLE:
                blocked = True
                break
            if owner == side:
                my_count += 1
            else:
                if owner == opp:
                    opp_count += 1
                open_cell = (r, c)

        if blocked:
            continue

        if opp_count == 0 and my_count < win_len:
            score += weights[my_count]

        if my_count == win_len - 1 and open_cell is not None:
            tr, tc = open_cell
            target_size = sizes[tr][tc]
            if target_size < constants.LARGE:
                my_max = _max_usable_size(board, owners, sizes, reserves, side, tr, tc, lines, win_len)
                if my_max > target_size:
                    threats += 1
                    score += THREAT_WEIGHT
                    if my_max == constants.LARGE:
                        opp_max = _max_usable_size(board, owners, sizes, reserves, opp, tr, tc, lines, win_len)
                        if opp_max < constants.LARGE:
                            score += UNSTOPPABLE_BONUS

    if threats >= 2:
        score += FORK_BONUS

    return score


def _pinned_piece_penalty(board: np.ndarray, owners: list[list[int]], sizes: list[list[int]],
                          side: int, cell_lines: list[list[tuple]], win_len: int) -> int:
    """Option 4: Penalize top pieces whose lifting uncovers dangerous opponent lines."""
    opp = 3 - side
    penalty = 0
    n = constants.BOARD_SIZE

    for r in range(n):
        for c in range(n):
            if owners[r][c] != side:
                continue
            under = _under_owner(board, r, c, sizes[r][c])
            if under != opp:
                continue

            owners[r][c] = opp
            for line in cell_lines[r][c]:
                opp_count = 0
                my_count = 0
                for lr, lc in line:
                    o = owners[lr][lc]
                    if o == opp:
                        opp_count += 1
                    elif o == side:
                        my_count += 1
                if opp_count == win_len:
                    penalty += HARD_PIN_PENALTY
                elif my_count == 0:
                    if opp_count == win_len - 1:
                        penalty += SOFT_PIN_PENALTY
                    elif GUARD_PIN_PENALTY > 0 and opp_count == win_len - 2:
                        penalty += GUARD_PIN_PENALTY
            owners[r][c] = side

    return penalty


def evaluate(board: np.ndarray, reserves: np.ndarray, player: int, opponent: int,
             turn_player: int, square_weights: list[list[int]],
             cell_lines: list[list[tuple]], removed_size: int) -> int:
    """Zero-allocation symmetric heuristic evaluation combining Options 1-5."""
    win_len = constants.WIN_LENGTH
    lines = LINES[win_len]
    n = constants.BOARD_SIZE

    owners = [[constants.EMPTY] * n for _ in range(n)]
    sizes = [[-1] * n for _ in range(n)]

    p1_has_med = int(reserves[1, constants.MEDIUM]) > 0
    p1_has_large = int(reserves[1, constants.LARGE]) > 0
    p2_has_med = int(reserves[2, constants.MEDIUM]) > 0
    p2_has_large = int(reserves[2, constants.LARGE]) > 0

    # Single board pass: extract top view, buried pieces, and positional control.
    p1_buried = 0
    p2_buried = 0
    p1_pos = 0
    p2_pos = 0

    for r in range(n):
        for c in range(n):
            s0 = int(board[r, c, 0])
            if s0 == constants.OBSTACLE:
                owners[r][c] = constants.OBSTACLE
                continue
            s1 = int(board[r, c, 1])
            s2 = int(board[r, c, 2])

            if s2 != constants.EMPTY:
                top_o, top_s = s2, 2
            elif s1 != constants.EMPTY:
                top_o, top_s = s1, 1
            elif s0 != constants.EMPTY:
                top_o, top_s = s0, 0
            else:
                continue

            owners[r][c] = top_o
            sizes[r][c] = top_s
            sq_w = square_weights[r][c]

            if top_o == 1:
                p1_pos += sq_w
                if top_s == 2:
                    p1_has_large = True
                elif top_s == 1:
                    p1_has_med = True
                if s1 == 2:
                    p2_buried += BURIED_PIECE_PENALTY[1]
                if s0 == 2:
                    p2_buried += BURIED_PIECE_PENALTY[0]
            else:
                p2_pos += sq_w
                if top_s == 2:
                    p2_has_large = True
                elif top_s == 1:
                    p2_has_med = True
                if s1 == 1:
                    p1_buried += BURIED_PIECE_PENALTY[1]
                if s0 == 1:
                    p1_buried += BURIED_PIECE_PENALTY[0]

    # Second quick pass over top pieces for material & vulnerability now that availability is known.
    p1_mat = 0
    p2_mat = 0
    for r in range(n):
        for c in range(n):
            top_o = owners[r][c]
            if top_o != 1 and top_o != 2:
                continue
            top_s = sizes[r][c]
            val = TOP_PIECE_WEIGHTS[top_s]
            if top_s == removed_size:
                val += SCARCE_TOP_BONUS[top_s]
            if top_o == 1:
                if (top_s == 0 and (p2_has_med or p2_has_large)) or (top_s == 1 and p2_has_large):
                    val -= VULNERABLE_PENALTY
                p1_mat += val
            else:
                if (top_s == 0 and (p1_has_med or p1_has_large)) or (top_s == 1 and p1_has_large):
                    val -= VULNERABLE_PENALTY
                p2_mat += val

    # Reserve material terms.
    large_res_w = RESERVE_LARGE_WEIGHT + (SCARCE_LARGE_BONUS if removed_size == constants.LARGE else 0)
    p1_res = int(reserves[1, constants.LARGE]) * large_res_w + int(reserves[1, constants.MEDIUM]) * RESERVE_MEDIUM_WEIGHT
    p2_res = int(reserves[2, constants.LARGE]) * large_res_w + int(reserves[2, constants.MEDIUM]) * RESERVE_MEDIUM_WEIGHT

    if player == 1:
        my_sec = (p1_mat + p1_res - p1_buried) + POSITION_WEIGHT * p1_pos
        opp_sec = (p2_mat + p2_res - p2_buried) + POSITION_WEIGHT * p2_pos
    else:
        my_sec = (p2_mat + p2_res - p2_buried) + POSITION_WEIGHT * p2_pos
        opp_sec = (p1_mat + p1_res - p1_buried) + POSITION_WEIGHT * p1_pos

    my_pri = _line_and_threat_score(board, owners, sizes, reserves, player, lines, win_len)
    opp_pri = _line_and_threat_score(board, owners, sizes, reserves, opponent, lines, win_len)

    if turn_player == player and my_pri >= THREAT_WEIGHT:
        my_pri += TURN_THREAT_BONUS
    elif turn_player == opponent and opp_pri >= THREAT_WEIGHT:
        opp_pri += TURN_THREAT_BONUS

    my_pin = _pinned_piece_penalty(board, owners, sizes, player, cell_lines, win_len)
    opp_pin = _pinned_piece_penalty(board, owners, sizes, opponent, cell_lines, win_len)

    return (my_pri + my_sec - my_pin) - (opp_pri + opp_sec - opp_pin)


def _apply_move(board: np.ndarray, reserves: np.ndarray, side: int, mv: Move) -> None:
    """Apply a validated move in place without copying arrays."""
    if mv.src is None:
        reserves[side, mv.size] -= 1
    else:
        board[mv.src[0], mv.src[1], mv.size] = constants.EMPTY
    board[mv.dest[0], mv.dest[1], mv.size] = side


def _undo_move(board: np.ndarray, reserves: np.ndarray, side: int, mv: Move) -> None:
    """Revert an in-place move applied by `_apply_move`."""
    board[mv.dest[0], mv.dest[1], mv.size] = constants.EMPTY
    if mv.src is None:
        reserves[side, mv.size] += 1
    else:
        board[mv.src[0], mv.src[1], mv.size] = side


def _top_owner_at(board: np.ndarray, r: int, c: int) -> int:
    """Return the owner of the top piece at (r, c), or EMPTY."""
    for s in (2, 1, 0):
        o = int(board[r, c, s])
        if o != constants.EMPTY:
            return o
    return constants.EMPTY


@register_agent("student_agent")
class StudentAgent(Agent):
    """Iterative-deepening Alpha-Beta agent with Transposition Table and 70/30 heuristics."""

    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"
        self._nodes = 0
        self._square_weights: list[list[int]] | None = None
        self._cell_lines: list[list[tuple]] | None = None
        self._removed_size: int | None = None
        self._tt: dict[bytes, tuple[int, int, int, Move | None]] = {}
        self._killers: list[list[Move | None]] = [[None, None] for _ in range(24)]
        self._seen_states: set[bytes] = set()

    def _order_moves(self, board: np.ndarray, moves: list[Move], opp: int,
                     depth: int, tt_move: Move | None) -> list[Move]:
        """Order moves: TT best -> opponent covers -> killers -> reserve placements -> board moves."""
        sq_w = self._square_weights
        k0, k1 = self._killers[depth] if depth < len(self._killers) else (None, None)

        def _priority(mv: Move) -> tuple[int, int, int]:
            if mv == tt_move:
                return (0, 0, 0)
            dr, dc = mv.dest
            sq_bonus = -sq_w[dr][dc] if sq_w is not None else 0
            if _top_owner_at(board, dr, dc) == opp:
                return (1, -mv.size, sq_bonus)
            if mv == k0 or mv == k1:
                return (2, -mv.size, sq_bonus)
            if mv.src is None:
                return (3, -mv.size, sq_bonus)
            return (4, -mv.size, sq_bonus)

        moves.sort(key=_priority)
        return moves

    def _record_killer(self, depth: int, mv: Move) -> None:
        if depth < len(self._killers) and self._killers[depth][0] != mv:
            self._killers[depth][1] = self._killers[depth][0]
            self._killers[depth][0] = mv

    def _alphabeta(self, board: np.ndarray, reserves: np.ndarray, depth: int,
                  alpha: int, beta: int, maximizing: bool, player: int, opponent: int,
                  ply: int, deadline: float) -> int:
        self._nodes += 1
        if (self._nodes & 127) == 0 and time.perf_counter() >= deadline:
            raise _SearchTimeout

        last_mover = opponent if maximizing else player
        winner = check_winner(board, last_mover)
        if winner == player:
            return WIN_SCORE - ply
        if winner == opponent:
            return -WIN_SCORE + ply
        if ply >= constants.MAX_PLIES:
            return 0

        turn_player = player if maximizing else opponent
        key = state_key(board, reserves, turn_player)
        orig_alpha = alpha
        orig_beta = beta
        tt_move: Move | None = None

        entry = self._tt.get(key)
        if entry is not None:
            tt_depth, tt_flag, tt_score, tt_move = entry
            if tt_depth >= depth:
                # Normalize stored mate distances back to current ply.
                if tt_score > WIN_SCORE - 1000:
                    tt_score -= ply
                elif tt_score < -WIN_SCORE + 1000:
                    tt_score += ply

                if tt_flag == TT_EXACT:
                    return tt_score
                if tt_flag == TT_LOWER and tt_score > alpha:
                    alpha = tt_score
                elif tt_flag == TT_UPPER and tt_score < beta:
                    beta = tt_score
                if alpha >= beta:
                    return tt_score

        if depth == 0:
            val = evaluate(board, reserves, player, opponent, turn_player,
                           self._square_weights, self._cell_lines, self._removed_size)
            if key in self._seen_states:
                if val > 0:
                    val -= REPETITION_PENALTY
                elif val < 0:
                    val += REPETITION_PENALTY
            return val

        moves = get_valid_moves(board, reserves, turn_player)
        if not moves:
            if constants.ALLOW_MOVES:
                return -WIN_SCORE + ply if maximizing else WIN_SCORE - ply
            other = 3 - turn_player
            if not get_valid_moves(board, reserves, other):
                return 0
            return self._alphabeta(board, reserves, depth - 1, alpha, beta,
                                   not maximizing, player, opponent, ply + 1, deadline)

        other_side = opponent if maximizing else player
        self._order_moves(board, moves, other_side, depth, tt_move)
        best_mv: Move | None = moves[0]

        if maximizing:
            best = -WIN_SCORE * 2
            for mv in moves:
                _apply_move(board, reserves, turn_player, mv)
                try:
                    val = self._alphabeta(board, reserves, depth - 1, alpha, beta,
                                          False, player, opponent, ply + 1, deadline)
                finally:
                    _undo_move(board, reserves, turn_player, mv)

                if val > best:
                    best = val
                    best_mv = mv
                if best > alpha:
                    alpha = best
                if alpha >= beta:
                    if _top_owner_at(board, mv.dest[0], mv.dest[1]) != other_side:
                        self._record_killer(depth, mv)
                    break
        else:
            best = WIN_SCORE * 2
            for mv in moves:
                _apply_move(board, reserves, turn_player, mv)
                try:
                    val = self._alphabeta(board, reserves, depth - 1, alpha, beta,
                                          True, player, opponent, ply + 1, deadline)
                finally:
                    _undo_move(board, reserves, turn_player, mv)

                if val < best:
                    best = val
                    best_mv = mv
                if best < beta:
                    beta = best
                if alpha >= beta:
                    if _top_owner_at(board, mv.dest[0], mv.dest[1]) != other_side:
                        self._record_killer(depth, mv)
                    break

        # Store result in Transposition Table.
        if len(self._tt) >= MAX_TT_SIZE:
            self._tt.clear()

        if best <= orig_alpha:
            flag = TT_UPPER
        elif best >= orig_beta:
            flag = TT_LOWER
        else:
            flag = TT_EXACT

        store_score = best
        if store_score > WIN_SCORE - 1000:
            store_score += ply
        elif store_score < -WIN_SCORE + 1000:
            store_score -= ply

        self._tt[key] = (depth, flag, store_score, best_mv)
        return best

    def step(self, board: np.ndarray, reserves: np.ndarray, player: int, opponent: int) -> Move:
        """Choose the best Move within STEP_TIME_LIMIT using iterative deepening."""
        deadline = time.perf_counter() + constants.STEP_TIME_LIMIT - 0.15

        if self._square_weights is None:
            lines = LINES[constants.WIN_LENGTH]
            self._square_weights = _compute_square_weights(board, lines)
            self._cell_lines = _compute_cell_lines(board, lines)
        if self._removed_size is None:
            self._removed_size = _find_removed_size(board, reserves, player)

        self._seen_states.add(state_key(board, reserves, player))

        moves = get_valid_moves(board, reserves, player)
        if len(moves) == 1:
            return moves[0]

        root_key = state_key(board, reserves, player)
        root_entry = self._tt.get(root_key)
        tt_root_move = root_entry[3] if root_entry is not None else None
        self._order_moves(board, moves, opponent, 0, tt_root_move)

        best_move = moves[0]
        self._nodes = 0

        pieces_on_board = int(np.count_nonzero((board == constants.PLAYER_1) | (board == constants.PLAYER_2)))
        ply = pieces_on_board

        for depth in range(1, 10):
            if time.perf_counter() >= deadline:
                break
            try:
                alpha = -WIN_SCORE * 2
                beta = WIN_SCORE * 2
                current_best = moves[0]
                best_val = -WIN_SCORE * 2

                for mv in moves:
                    _apply_move(board, reserves, player, mv)
                    try:
                        val = self._alphabeta(board, reserves, depth - 1, alpha, beta,
                                              False, player, opponent, ply + 1, deadline)
                    finally:
                        _undo_move(board, reserves, player, mv)

                    if val > best_val:
                        best_val = val
                        current_best = mv
                    if best_val > alpha:
                        alpha = best_val

                best_move = current_best
                self._tt[root_key] = (depth, TT_EXACT, best_val, best_move)
                moves.remove(best_move)
                moves.insert(0, best_move)

                if best_val >= WIN_SCORE - 100:
                    break
            except _SearchTimeout:
                break

        return best_move