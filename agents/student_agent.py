"""Student agent using Alpha-Beta search with line and threat evaluation."""
from __future__ import annotations

import time

"""A helper-based, iterative-deepening minimax agent for Goblet Gobblers."""

import math
import time

import numpy as np

import constants
from agents.agent import Agent
from helpers import (Move, LINES, get_valid_moves, execute_move, check_winner,
                     has_line, copy_state, top_view)
from store import register_agent

WIN_SCORE = 1_000_000
LINE_WEIGHTS = {
    3: (0, 10, 100),
    4: (0, 1, 10, 100),
}
THREAT_WEIGHT = 250 
FORK_BONUS = 600
UNSTOPPABLE_BONUS = 1500
TURN_THREAT_BONUS = 800


class _SearchTimeout(Exception):
    """Raised when the per-move time budget expires."""


def _under_owner(board: np.ndarray, r: int, c: int, top_size: int) -> int:
    """Return the owner of the piece directly beneath `top_size` at (r, c), or EMPTY."""
    stack = board[r, c]
    for s in range(top_size - 1, -1, -1):
        if stack[s] != constants.EMPTY:
            return int(stack[s])
    return constants.EMPTY


def _max_usable_size(board: np.ndarray, owners: np.ndarray, sizes: np.ndarray,
                     reserves: np.ndarray, side: int, target_r: int, target_c: int) -> int:
    """Return the largest piece size `side` can safely put on (target_r, target_c), or -1."""
    # Check reserves first (placements never uncover a piece).
    for s in (constants.LARGE, constants.MEDIUM, constants.SMALL):
        if reserves[side, s] > 0:
            return s

    if not constants.ALLOW_MOVES:
        return -1

    # Check movable top pieces on the board that do not uncover an opponent line.
    opp = 3 - side
    best = -1
    orig_target_owner = owners[target_r, target_c]

    for r in range(constants.BOARD_SIZE):
        for c in range(constants.BOARD_SIZE):
            if (r, c) == (target_r, target_c) or owners[r, c] != side:
                continue
            s = int(sizes[r, c])
            if s <= best:
                continue

            #Check if we can move (r, c) to (target_r, target_c) without uncovering an opponent line.
            # Temporarily simulate lifting (r, c) and covering (target_r, target_c).
            orig_src_owner = owners[r, c]
            owners[r, c] = _under_owner(board, r, c, s)
            owners[target_r, target_c] = side
            safe = not has_line(owners, opp)
            owners[r, c] = orig_src_owner
            owners[target_r, target_c] = orig_target_owner

            if safe:
                best = s
                if best == constants.LARGE:
                    return best
    return best


def _side_features(board: np.ndarray, owners: np.ndarray, sizes: np.ndarray,
                   reserves: np.ndarray, side: int, lines: tuple, win_len: int) -> tuple[int, int]:
    """Compute (line_score, threat_score) for `side`."""
    opp = 3 - side
    weights = LINE_WEIGHTS[win_len]
    line_score = 0
    threat_score = 0
    threats = 0

    for line in lines:
        my_count = 0
        opp_count = 0
        blocked = False
        open_cell = None

        for r, c in line:
            owner = owners[r, c]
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

        # Option 1: Uncontested line progress.
        if opp_count == 0 and my_count < win_len:
            line_score += weights[my_count]

        # Option 2: Threat detection when holding (win_len - 1) squares of the line.
        if my_count == win_len - 1 and open_cell is not None:
            tr, tc = open_cell
            target_size = int(sizes[tr, tc])
            if target_size < constants.LARGE:
                my_max = _max_usable_size(board, owners, sizes, reserves, side, tr, tc)
                if my_max > target_size:
                    threats += 1
                    threat_score += THREAT_WEIGHT
                    if my_max == constants.LARGE:
                        opp_max = _max_usable_size(board, owners, sizes, reserves, opp, tr, tc)
                        if opp_max < constants.LARGE:
                            threat_score += UNSTOPPABLE_BONUS

    if threats >= 2:
        threat_score += FORK_BONUS

    return line_score, threat_score


def evaluate(board: np.ndarray, reserves: np.ndarray, player: int, opponent: int,
             turn_player: int) -> int:
    """Return a symmetric heuristic score from `player`'s perspective."""
    win_len = constants.WIN_LENGTH
    lines = LINES[win_len]
    owners, sizes = top_view(board)

    my_lines, my_threats = _side_features(board, owners, sizes, reserves, player, lines, win_len)
    opp_lines, opp_threats = _side_features(board, owners, sizes, reserves, opponent, lines, win_len)

    if turn_player == player and my_threats > 0:
        my_threats += TURN_THREAT_BONUS
    elif turn_player == opponent and opp_threats > 0:
        opp_threats += TURN_THREAT_BONUS

    return (my_lines + my_threats) - (opp_lines + opp_threats)


@register_agent("student_agent")
class StudentAgent(Agent):
    """Minimax agent with Alpha-Beta pruning and iterative deepening."""

    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"
        self._nodes = 0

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
        if depth == 0:
            return evaluate(board, reserves, player, opponent, turn_player)

        moves = get_valid_moves(board, reserves, turn_player)
        if not moves:
            if constants.ALLOW_MOVES:
                return -WIN_SCORE + ply if maximizing else WIN_SCORE - ply
            other = 3 - turn_player
            if not get_valid_moves(board, reserves, other):
                return 0
            return self._alphabeta(board, reserves, depth - 1, alpha, beta,
                                   not maximizing, player, opponent, ply + 1, deadline)

        # Search placements and larger pieces first for better pruning.
        moves.sort(key=lambda m: (m.src is not None, -m.size))

        if maximizing:
            best = -WIN_SCORE * 2
            for mv in moves:
                b2, r2 = copy_state(board, reserves)
                execute_move(b2, r2, turn_player, mv)
                val = self._alphabeta(b2, r2, depth - 1, alpha, beta,
                                      False, player, opponent, ply + 1, deadline)
                if val > best:
                    best = val
                if best > alpha:
                    alpha = best
                if alpha >= beta:
                    break
            return best
        else:
            best = WIN_SCORE * 2
            for mv in moves:
                b2, r2 = copy_state(board, reserves)
                execute_move(b2, r2, turn_player, mv)
                val = self._alphabeta(b2, r2, depth - 1, alpha, beta,
                                      True, player, opponent, ply + 1, deadline)
                if val < best:
                    best = val
                if best < beta:
                    beta = best
                if alpha >= beta:
                    break
            return best

    def step(self, board: np.ndarray, reserves: np.ndarray, player: int, opponent: int) -> Move:
        """Choose the best Move within STEP_TIME_LIMIT using iterative deepening."""
        deadline = time.perf_counter() + constants.STEP_TIME_LIMIT - 0.15
        moves = get_valid_moves(board, reserves, player)
        if len(moves) == 1:
            return moves[0]

        moves.sort(key=lambda m: (m.src is not None, -m.size))
        best_move = moves[0]
        self._nodes = 0

        # Estimate current ply from pieces already on the board.
        pieces_on_board = int(np.count_nonzero((board == constants.PLAYER_1) | (board == constants.PLAYER_2)))
        ply = pieces_on_board

        for depth in range(1, 7):
            if time.perf_counter() >= deadline:
                break
            try:
                alpha = -WIN_SCORE * 2
                beta = WIN_SCORE * 2
                current_best = moves[0]
                best_val = -WIN_SCORE * 2

                for mv in moves:
                    b2, r2 = copy_state(board, reserves)
                    execute_move(b2, r2, player, mv)
                    val = self._alphabeta(b2, r2, depth - 1, alpha, beta,
                                          False, player, opponent, ply + 1, deadline)
                    if val > best_val:
                        best_val = val
                        current_best = mv
                    if best_val > alpha:
                        alpha = best_val

                best_move = current_best
                # Put the best move from this depth first for the next iteration.
                moves.remove(best_move)
                moves.insert(0, best_move)
                if best_val >= WIN_SCORE - 100:
                    break
            except _SearchTimeout:
                break

        return best_move