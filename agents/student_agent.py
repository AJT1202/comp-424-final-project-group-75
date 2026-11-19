"""A helper-based, iterative-deepening minimax agent for Goblet Gobblers."""

import math
import time

import numpy as np

import constants
from agents.agent import Agent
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


@register_agent("student_agent")
class StudentAgent(Agent):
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
