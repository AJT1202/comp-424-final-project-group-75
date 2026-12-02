"""A helper-based, iterative-deepening minimax agent for Goblet Gobblers."""

import math
import time

import numpy as np

import constants
from agents.agent import Agent
from helpers import (LINES, Move, check_endgame, copy_state, execute_move, get_valid_moves,
                     top_view)
from store import register_agent


# Scores for zero, one, two, ... pieces of one side on a line the opponent does not hold.
LINE_WEIGHTS = {
    3: (0, 10, 100),
    4: (0, 1, 10, 100),
}
THREAT_WEIGHT = 250  # Per line where one more piece completes a win.
FORK_BONUS = 600  # Two or more such threats at once.
UNSTOPPABLE_BONUS = 1500  # We can finish the line with a large piece the opponent cannot answer.
TURN_THREAT_BONUS = 800  # The side to move can act on its threat first.
# A nonterminal evaluation stays below 10 lines * (100 + 250 + 1500) + 600 + 800 < 20,000
# per side, so terminal scores sit far outside any heuristic value.
WIN_SCORE = 1_000_000
# Leave room to finish the current helper call and return to the referee.
TIME_MARGIN_SECONDS = 0.30


class SearchTimeout(Exception):
    """Unwind an unfinished search iteration when the turn's deadline is reached."""


def _tops(board: np.ndarray) -> tuple[list, list]:
    """Return top_view(board) as nested Python lists, which are faster to index in loops."""
    owners, sizes = top_view(board)
    return owners.tolist(), sizes.tolist()


def _has_line(owners: list, player: int) -> bool:
    """Return True if player owns every cell of a winning line (helpers.has_line on lists)."""
    for line in LINES[constants.WIN_LENGTH]:
        for r, c in line:
            if owners[r][c] != player:
                break
        else:
            return True
    return False


def _can_move(owners: list, sizes: list, reserves: np.ndarray, player: int) -> bool:
    """Return True if player has any legal move with board moves enabled.

    Equivalent to bool(get_valid_moves(...)) but stops at the first move found.
    A placement fits wherever the top is smaller; a top piece can move to
    any other cell whose top is smaller. The obstacle has size -1 and is excluded.
    """
    largest_reserve = max((s for s in (constants.SMALL, constants.MEDIUM, constants.LARGE)
                           if reserves[player, s] > 0), default=-1)
    largest_top = max((sizes[r][c] for r in range(constants.BOARD_SIZE)
                       for c in range(constants.BOARD_SIZE) if owners[r][c] == player), default=-1)
    for r in range(constants.BOARD_SIZE):
        for c in range(constants.BOARD_SIZE):
            if owners[r][c] == constants.OBSTACLE:
                continue
            # A cell smaller than our largest top is never that top's own cell.
            if sizes[r][c] < largest_reserve or sizes[r][c] < largest_top:
                return True
    return False


def _under_owner(board: np.ndarray, r: int, c: int, top_size: int) -> int:
    """Return the owner of the piece directly beneath `top_size` at (r, c), or EMPTY."""
    stack = board[r, c]
    for s in range(top_size - 1, -1, -1):
        if stack[s] != constants.EMPTY:
            return int(stack[s])
    return constants.EMPTY


def _max_usable_size(board: np.ndarray, owners: list, sizes: list,
                     reserves: np.ndarray, side: int, target_r: int, target_c: int) -> int:
    """Return the largest piece size `side` can safely put on (target_r, target_c), or -1.

    owners and sizes are the nested lists from _tops. owners is changed
    temporarily while a lift is simulated and restored before returning.
    """
    # Check reserves first (placements never uncover a piece).
    for s in (constants.LARGE, constants.MEDIUM, constants.SMALL):
        if reserves[side, s] > 0:
            return s

    if not constants.ALLOW_MOVES:
        return -1

    # Check movable top pieces on the board that do not uncover an opponent line.
    opp = 3 - side
    best = -1
    orig_target_owner = owners[target_r][target_c]

    for r in range(constants.BOARD_SIZE):
        for c in range(constants.BOARD_SIZE):
            if (r, c) == (target_r, target_c) or owners[r][c] != side:
                continue
            s = sizes[r][c]
            if s <= best:
                continue

            # Temporarily simulate lifting (r, c) and covering (target_r, target_c).
            orig_src_owner = owners[r][c]
            owners[r][c] = _under_owner(board, r, c, s)
            owners[target_r][target_c] = side
            safe = not _has_line(owners, opp)
            owners[r][c] = orig_src_owner
            owners[target_r][target_c] = orig_target_owner

            if safe:
                best = s
                if best == constants.LARGE:
                    return best
    return best


def _side_features(board: np.ndarray, owners: list, sizes: list,
                   reserves: np.ndarray, side: int, lines: tuple, win_len: int) -> tuple[int, int]:
    """Compute (line_score, threat_score) for `side`."""
    opp = 3 - side
    weights = LINE_WEIGHTS[win_len]
    line_score = 0
    threat_score = 0
    threat_targets = set()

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

        # Option 1: Uncontested line progress.
        if opp_count == 0 and my_count < win_len:
            line_score += weights[my_count]

        # Option 2: Threat detection when holding (win_len - 1) squares of the line.
        if my_count == win_len - 1 and open_cell is not None:
            tr, tc = open_cell
            target_size = sizes[tr][tc]
            if target_size < constants.LARGE:
                my_max = _max_usable_size(board, owners, sizes, reserves, side, tr, tc)
                if my_max > target_size:
                    threat_targets.add((tr, tc))
                    threat_score += THREAT_WEIGHT
                    if my_max == constants.LARGE:
                        opp_max = _max_usable_size(board, owners, sizes, reserves, opp, tr, tc)
                        if opp_max < constants.LARGE:
                            threat_score += UNSTOPPABLE_BONUS

    # A fork needs two different squares the opponent must defend.
    if len(threat_targets) >= 2:
        threat_score += FORK_BONUS

    return line_score, threat_score


def evaluate(board: np.ndarray, reserves: np.ndarray, player: int, opponent: int,
             turn_player: int, tops: tuple[list, list] | None = None) -> int:
    """Return a symmetric heuristic score from `player`'s perspective.

    tops is (owners, sizes) from _tops(board) when the caller already has it.
    """
    win_len = constants.WIN_LENGTH
    lines = LINES[win_len]
    owners, sizes = tops if tops is not None else _tops(board)

    my_lines, my_threats = _side_features(board, owners, sizes, reserves, player, lines, win_len)
    opp_lines, opp_threats = _side_features(board, owners, sizes, reserves, opponent, lines, win_len)

    if turn_player == player and my_threats > 0:
        my_threats += TURN_THREAT_BONUS
    elif turn_player == opponent and opp_threats > 0:
        opp_threats += TURN_THREAT_BONUS

    return (my_lines + my_threats) - (opp_lines + opp_threats)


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
        self._root_ply = 0  # Absolute ply of the current turn's root.
        self._killers: list[tuple[Move, ...]] = [()] * (constants.MAX_PLIES + 1)
        self._history: dict[tuple[int, Move], int] = {}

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
        # Cutoff hints describe this turn's tree; start each turn without them.
        self._root_ply = ply
        self._killers = [()] * (constants.MAX_PLIES + 1)
        self._history = {}
        moves = get_valid_moves(board, reserves, player)
        committed_move = moves[0]
        ordered_moves = moves  # Depth one searches in helper order.

        # Depth counts plies ahead, including our proposed move. Looking past
        # the game's ply cap cannot reveal a different outcome.
        for depth in range(1, constants.MAX_PLIES - ply + 1):
            try:
                move, score = self._search_root(board, reserves, player, opponent,
                                                ordered_moves, depth, ply)
            except SearchTimeout:
                # Keep the last completed choice, or the fallback if depth one expired.
                break
            committed_move = move
            if abs(score) == WIN_SCORE:
                break  # Only terminal positions can establish a forced win or loss.
            # Search the completed depth's choice first next time. It usually stays
            # strong, so its score becomes alpha early and later root moves prune
            # sooner. Every other move keeps its helper order and is searched once.
            ordered_moves = [move] + [m for m in moves if m != move]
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
        if not constants.ALLOW_MOVES:
            # Placement-only games can pass or end exhausted; keep the helper's rules.
            over, winner, _ = check_endgame(board, reserves, player_to_move, ply)
            if over:
                return 0 if winner == 0 else (WIN_SCORE if winner == root_player else -WIN_SCORE)
            tops = None
        else:
            # The same checks as check_endgame, in its order, sharing one top view and
            # generating no move list at a leaf. Check even at depth zero so a winning
            # final ply takes priority over a draw. The side to move wins first if the
            # last move uncovered its line.
            tops = _tops(board)
            for side in (player_to_move, 3 - player_to_move):
                if _has_line(tops[0], side):
                    return WIN_SCORE if side == root_player else -WIN_SCORE
            if ply >= constants.MAX_PLIES:
                return 0
            if depth == 0 and not _can_move(*tops, reserves, player_to_move):
                return -WIN_SCORE if player_to_move == root_player else WIN_SCORE
        if depth == 0:
            return self._evaluate(board, reserves, player_to_move, root_player, tops)

        next_player = 3 - player_to_move
        moves = get_valid_moves(board, reserves, player_to_move)
        if not moves:
            if constants.ALLOW_MOVES:
                return -WIN_SCORE if player_to_move == root_player else WIN_SCORE
            # Only placement-only games can continue with a forced pass.
            return self._minimax(board, reserves, next_player, root_player,
                                 depth - 1, ply + 1, alpha, beta)

        # Try the moves that recently refuted a sibling at this distance from the
        # root first (killers), then moves with more cutoffs this turn (history).
        # The sort is stable, so ties keep helper order. Order never changes the
        # minimax value, only how soon alpha-beta can stop.
        distance = ply - self._root_ply
        killers = self._killers[distance]
        history = self._history
        moves.sort(key=lambda m: (m not in killers, -history.get((player_to_move, m), 0)))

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
                # An ancestor already has an alternative at least this good.
                if move not in killers:
                    self._killers[distance] = (move,) + killers[:1]
                key = (player_to_move, move)
                history[key] = history.get(key, 0) + depth * depth
                break
        return best_score

    def _evaluate(
        self, board: np.ndarray, reserves: np.ndarray, player_to_move: int, root_player: int,
        tops: tuple[list, list] | None = None,
    ) -> int:
        """Estimate a nonterminal position for root_player with player_to_move acting next.

        Delegates to Person 1's line and threat evaluator. The threat terms
        read reserves and favor the side to move. tops is the node's (owners,
        sizes) lists when _minimax already has them. Reads the arrays without
        changing them. Terminal positions have already been handled.
        """
        return evaluate(board, reserves, root_player, 3 - root_player, player_to_move, tops)

    def _check_time(self) -> None:
        """Raise SearchTimeout at the current turn's deadline, otherwise return normally."""
        if time.perf_counter() >= self._deadline:
            raise SearchTimeout
