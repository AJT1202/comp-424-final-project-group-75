<<<<<<< HEAD
"""Student agent using Alpha-Beta search with line and threat evaluation."""
from __future__ import annotations

import time
=======
"""A helper-based, iterative-deepening minimax agent for Goblet Gobblers."""

import math
import time

>>>>>>> origin/main
import numpy as np

import constants
from agents.agent import Agent
<<<<<<< HEAD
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
=======
from helpers import LINES, Move, check_endgame, copy_state, execute_move, get_valid_moves, top_view
from store import register_agent


# Scores for zero, one, two, and three visible pieces on a nonterminal line.
# Increasing increments favor concentrating pieces along the same line.
LINE_WEIGHTS = (0, 1, 4, 12)
# Even the 24 possible three-cell lines together contribute at most 24 * 12.
WIN_SCORE = 1000
# Leave room to finish the current helper call and return to the referee.
TIME_MARGIN_SECONDS = 0.30


class SearchTimeout(Exception):
    """Unwind an unfinished search iteration when the turn's deadline is reached."""


def _after_move(
    board: np.ndarray, reserves: np.ndarray, player: int, move: Move
) -> tuple[np.ndarray, np.ndarray]:
    """Return independent board and reserve arrays after player's legal move.

    execute_move mutates both arrays for a placement, so copy both before
    applying any move. The parent and all sibling positions stay intact.
    """
    child_board, child_reserves = copy_state(board, reserves)
    execute_move(child_board, child_reserves, player, move)
    return child_board, child_reserves
>>>>>>> origin/main


@register_agent("student_agent")
class StudentAgent(Agent):
<<<<<<< HEAD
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
=======
    """Search from the current seat's perspective. Higher scores favor that seat."""

    def __init__(self) -> None:
        """Initialize one game. The referee creates a fresh instance for each seat it plays."""
        super().__init__()  # Keeps the inherited autoplay flag enabled for this game.
        self.name = "StudentAgent"  # Display name for the lifetime of this instance.
        self._turns_played = 0  # Number of earlier step calls in this game.
        self._deadline = 0.0  # Absolute perf_counter time, reset at the start of each step.

    def step(self, board: np.ndarray, reserves: np.ndarray, player: int, opponent: int) -> Move:
        """Choose a legal Move for player against opponent (the two seat numbers).

        board contains the current piece stacks and reserves the unplaced counts.
        Search reads these fresh arrays on every call. Only the turn counter
        and deadline persist. The referee calls step only when a legal move exists.
        """
        self._deadline = time.perf_counter() + constants.STEP_TIME_LIMIT - TIME_MARGIN_SECONDS
        # A ply is one turn by either seat. With tournament movement enabled
        # there are no passes, so seat 1 plays even plies and seat 2 odd plies.
        ply = 2 * self._turns_played + player - 1
        self._turns_played += 1
        moves = get_valid_moves(board, reserves, player)
        committed_move = moves[0]

        # Depth counts plies ahead, including our proposed move. Looking past
        # the game's ply cap cannot reveal a different outcome.
        for depth in range(1, constants.MAX_PLIES - ply + 1):
            try:
                move, score = self._search_root(board, reserves, player, opponent, moves, depth, ply)
            except SearchTimeout:
                # Keep the last completed choice, or the fallback if depth one expired.
                break
            committed_move = move
            if abs(score) == WIN_SCORE:
                break  # Only terminal positions can establish a forced win or loss.
        return committed_move

    def _search_root(
        self, board: np.ndarray, reserves: np.ndarray, player: int, opponent: int,
        moves: list[Move], depth: int, ply: int,
    ) -> tuple[Move, float]:
        """Return the best move and its score for player at one fixed depth.

        moves is the nonempty legal list for the supplied position at absolute
        ply. Each child leaves depth - 1 plies for opponent and later replies.
        SearchTimeout propagates to step without committing a partial result.
        """
        best_move = moves[0]
        best_score = -math.inf
        for move in moves:
            self._check_time()
            child_board, child_reserves = _after_move(board, reserves, player, move)
            # Our best completed alternative is the lower bound (alpha).
            # At the root there is no opponent-imposed upper bound (beta).
            score = self._minimax(child_board, child_reserves, opponent, player,
                                  depth - 1, ply + 1, best_score, math.inf)
            if score > best_score:  # Keep helper order when moves tie.
                best_move, best_score = move, score
        self._check_time()
        return best_move, best_score

    def _minimax(
        self, board: np.ndarray, reserves: np.ndarray, player_to_move: int,
        root_player: int, depth: int, ply: int, alpha: float, beta: float,
    ) -> float:
        """Score this position for root_player with depth plies left to search.

        ply counts turns already played in the actual game and this branch.
        player_to_move acts next. Alpha is a lower bound already available to
        the maximizing seat, beta an upper bound available to the minimizing
        seat. A cutoff can return a bound sufficient for the caller's choice.
        Reads the given arrays and raises SearchTimeout if the deadline expires.
        """
        self._check_time()
        # The helper judges the complete move, including any uncovered piece.
        # Check even at depth zero so a winning final ply takes priority over a draw.
        over, winner, _ = check_endgame(board, reserves, player_to_move, ply)
        if over:
            if winner == 0:
                return 0
            return WIN_SCORE if winner == root_player else -WIN_SCORE
        if depth == 0:
            return self._evaluate(board, root_player)

        next_player = 3 - player_to_move
        moves = get_valid_moves(board, reserves, player_to_move)
        if not moves:
            # Only placement-only games can continue with a forced pass.
            return self._minimax(board, reserves, next_player, root_player,
                                 depth - 1, ply + 1, alpha, beta)

        maximizing = player_to_move == root_player
        best_score = -math.inf if maximizing else math.inf
        for move in moves:
            self._check_time()
            child_board, child_reserves = _after_move(board, reserves, player_to_move, move)
            score = self._minimax(child_board, child_reserves, next_player, root_player,
                                  depth - 1, ply + 1, alpha, beta)
            if maximizing:
                best_score = max(best_score, score)
                alpha = max(alpha, best_score)
            else:
                best_score = min(best_score, score)
                beta = min(beta, best_score)
            if alpha >= beta:
                break  # An ancestor already has an alternative at least this good.
        return best_score

    def _evaluate(self, board: np.ndarray, root_player: int) -> int:
        """Estimate a nonterminal board by visible line progress for root_player.

        Add our count's weight and subtract the opponent's on each usable
        line. Mixed lines still matter because a piece can be covered later.
        Only the obstacle permanently rules out a line. Reads board without
        changing it. Terminal lines have already been handled by check_endgame.
        """
        owners, _ = top_view(board)
        opponent = 3 - root_player
        score = 0
        for line in LINES[constants.WIN_LENGTH]:
            visible = [owners[cell] for cell in line]
            if constants.OBSTACLE in visible:
                continue
            score += LINE_WEIGHTS[visible.count(root_player)] - LINE_WEIGHTS[visible.count(opponent)]
        return score

    def _check_time(self) -> None:
        """Raise SearchTimeout at the current turn's deadline, otherwise return normally."""
        if time.perf_counter() >= self._deadline:
            raise SearchTimeout
>>>>>>> origin/main
