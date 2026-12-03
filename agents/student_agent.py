import math
import time

import numpy as np

import constants
from agents.agent import Agent
from helpers import (
    LINES,
    Move,
    check_endgame,
    get_valid_moves,
    state_key, #v7: for table key 
    top_view,
)
from store import register_agent

#Evaluator weights
LINE_WEIGHTS = {
    3: (0, 10, 100),
    4: (0, 1, 10, 100),
}
#threat bonuses
THREAT_WEIGHT = 250
FORK_BONUS = 600
UNSTOPPABLE_BONUS = 1500
TURN_THREAT_BONUS = 800
WIN_SCORE = 1_000_000 #score for win/loss position, needs to be larger than anything the evaluator can give
TIME_MARGIN_SECONDS = 0.30 #stop searching at 1.70 secs

#v7: from Ethan line 45-48 (table size cap and the 3 kinds of stored score)
MAX_TT_SIZE = 150_000
TT_EXACT = 0
TT_LOWER = 1
TT_UPPER = 2


MAX_EVAL_CACHE = 200_000 #v8: limit on remembered evaluator scores, gets wiped when full

#Exception class to abandon search from within the recursion when time runs out
class SearchTimeout(Exception):
    pass

## BOARD HELPERS ##

#v3 change: converts the Numpy arrays from the helper to regular python arrays which is much faster to read
def _tops(board: np.ndarray) -> tuple[list, list]:
    owners, sizes = top_view(board)
    return owners.tolist(), sizes.tolist()

#v3 change: checks if player has 4 in a row
def _has_line(owners: list, player: int) -> bool:
    for line in LINES[constants.WIN_LENGTH]: #goes through all lines
        for r, c in line: #checks if all 4 cells in curr line owned by player, breaks if at least one isnt owned
            if owners[r][c] != player:
                break
        else: #the else runs only if the entire for loop ran without a break, which means all 4 cells belonged to player 
            return True #return True because player has line
    return False

#v3 change: checks if player has at least one legal move without building full list
def _can_move(owners: list, sizes: list, reserves: np.ndarray, player: int) -> bool:
    largest_reserve = max(
        (
            s
            for s in (constants.SMALL, constants.MEDIUM, constants.LARGE)
            if reserves[player, s] > 0
        ),
        default=-1,
    )
    largest_top = max(
        (
            sizes[r][c]
            for r in range(constants.BOARD_SIZE)
            for c in range(constants.BOARD_SIZE)
            if owners[r][c] == player
        ),
        default=-1,
    )
    for r in range(constants.BOARD_SIZE):
        for c in range(constants.BOARD_SIZE):
            if owners[r][c] == constants.OBSTACLE:
                continue
            if sizes[r][c] < largest_reserve or sizes[r][c] < largest_top:
                return True
    return False


def _under_owner(board: np.ndarray, r: int, c: int, top_size: int) -> int:
    stack = board[r, c]
    for s in range(top_size - 1, -1, -1):
        if stack[s] != constants.EMPTY:
            return int(stack[s])
    return constants.EMPTY


def _max_usable_size(
    board: np.ndarray,
    owners: list,
    sizes: list,
    reserves: np.ndarray,
    side: int,
    target_r: int,
    target_c: int,
) -> int:
    for s in (constants.LARGE, constants.MEDIUM, constants.SMALL):
        if reserves[side, s] > 0:
            return s

    if not constants.ALLOW_MOVES:
        return -1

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


def _side_features(
    board: np.ndarray,
    owners: list,
    sizes: list,
    reserves: np.ndarray,
    side: int,
    lines: tuple,
    win_len: int,
) -> tuple[int, int]:
    opp = 3 - side
    weights = LINE_WEIGHTS[win_len]
    line_score = 0
    threat_score = 0
    threat_targets = set()  #v12: Arons fork fix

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
            line_score += weights[my_count]

        if my_count == win_len - 1 and open_cell is not None:
            tr, tc = open_cell
            target_size = sizes[tr][tc]
            if target_size < constants.LARGE:
                my_max = _max_usable_size(board, owners, sizes, reserves, side, tr, tc)
                if my_max > target_size:
                    threat_targets.add((tr, tc))
                    threat_score += THREAT_WEIGHT
                    if my_max == constants.LARGE:
                        opp_max = _max_usable_size(
                            board, owners, sizes, reserves, opp, tr, tc
                        )
                        if opp_max < constants.LARGE:
                            threat_score += UNSTOPPABLE_BONUS

    if len(threat_targets) >= 2:
        threat_score += FORK_BONUS

    return line_score, threat_score


def evaluate(
    board: np.ndarray,
    reserves: np.ndarray,
    player: int,
    opponent: int,
    turn_player: int,
    tops: tuple[list, list] | None = None,
) -> int:
    win_len = constants.WIN_LENGTH
    lines = LINES[win_len]
    owners, sizes = tops if tops is not None else _tops(board)

    my_lines, my_threats = _side_features(
        board, owners, sizes, reserves, player, lines, win_len
    )
    opp_lines, opp_threats = _side_features(
        board, owners, sizes, reserves, opponent, lines, win_len
    )

    if turn_player == player and my_threats > 0:
        my_threats += TURN_THREAT_BONUS
    elif turn_player == opponent and opp_threats > 0:
        opp_threats += TURN_THREAT_BONUS

    return (my_lines + my_threats) - (opp_lines + opp_threats)

#v6: from Ethanlines 351-366
#replaces our old _after_move so moves are now made in place and undone after,
#used in _search_root and _minimax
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


@register_agent("student_agent")
class StudentAgent(Agent):
    def __init__(self) -> None:
        super().__init__()
        self.name = "StudentAgent"
        self._turns_played = 0 #how many times we called step() this game
        self._deadline = 0.0
        self._root_ply = 0 #ply at start of curr search to keep track of depth for _minimax()
        self._killers: list[tuple[Move, ...]] = [()] * (constants.MAX_PLIES + 1) #v5 change: one slot per possible depth below root, each with at most 2 moves (most recent moves to cause cutoff at depth corresponding to index)
        self._history: dict[tuple[int, Move], int] = {} #v5 change: score per player/move, grows by depth*depth every time that move caused a cutoff
        #v7: from Ethan the transposition table/position key (depth, kind, score, best move)
        # fmt: off
        self._tt: dict[bytes, tuple[int, int, int, Move | None]] = {}
        # fmt: on
        self._eval_cache: dict[bytes, int] = {} #v8: evaluator cache

    #returns the move the agent will play. Only called once per turn
    #board/reserves: copies of curr position
    #player/opponent: either 1 or 2
    def step(
        self, board: np.ndarray, reserves: np.ndarray, player: int, opponent: int 
    ) -> Move: #step() has to return a legal move
        #imposes the 1.70 sec deadline (subject to change)
        self._deadline = ( 
            time.perf_counter() + constants.STEP_TIME_LIMIT - TIME_MARGIN_SECONDS
        )
        ply = 2 * self._turns_played + player - 1 #player 1 moves on even plies, player 2 on odd plies
        self._turns_played += 1 #add 1 to the turn counter
        self._root_ply = ply #remember where the search starts so _minimax can keep track of depth

        #v5: wipe killers/history from previous turn
        self._killers = [()] * (constants.MAX_PLIES + 1)
        self._history = {}
        self._tt = {} #v7: reset table between each turn

        #safety fallback
        moves = get_valid_moves(board, reserves, player) #every legal move in the helpers default order
        committed_move = moves[0] #move we play if nothing better is found (this will basically never happen at depth 1 though)
        ordered_moves = moves #order the root will try moves in. It starts as the default order

        #run a full search at each depth using _search_root() which returns best move
        for depth in range(1, constants.MAX_PLIES - ply + 1):
            try:
                move, score = self._search_root(
                    board, reserves, player, opponent, ordered_moves, depth, ply
                )
            except SearchTimeout: #if time runs out mid search _check_time() raises SearchTimeout within recursion
                break #unfinished search on that depth is thrown away
            committed_move = move #committed move is best move of last fully searched depth
            if abs(score) > WIN_SCORE - 1000: #v9: from Ethan line 600, forced win or loss, we dont need to search deeper
                break
            ordered_moves = [move] + [m for m in moves if m != move] #v2: use current depths best move as starting point for next depth and order the next move order to explore
        return committed_move #move from the deepest finished search
    
    #runs one complete search at a specified depth, returns best move
    def _search_root(
        self,
        board: np.ndarray,
        reserves: np.ndarray,
        player: int,
        opponent: int,
        moves: list[Move],
        depth: int,
        ply: int,
    ) -> tuple[Move, float]:
        best_move = moves[0] #placeholder
        best_score = -math.inf #will be replaced by first move found
        for move in moves: #try our options of legal moves in the order provided by step()
            self._check_time() #make sure deadline not exceeded
            #v6: Ethans root loop, kept my names and minmax function
            #make the move in place, search then undo 
            _apply_move(board, reserves, player, move)
            try:
                score = self._minimax(
                    board,
                    reserves,
                    opponent,
                    player,
                    depth - 1,
                    ply + 1,
                    best_score, #alpha
                    math.inf, #beta, no upper limit at the root
                )
            finally: #the finally undoes it even if a timeout interrupts the search
                _undo_move(board, reserves, player, move)
            if score > best_score:
                best_move, best_score = move, score
        self._check_time()
        return best_move, best_score

    def _minimax(
        self,
        board: np.ndarray,
        reserves: np.ndarray,
        player_to_move: int,
        root_player: int,
        depth: int,
        ply: int,
        alpha: float,
        beta: float,
    ) -> float:
        self._check_time()
        if not constants.ALLOW_MOVES:
            over, winner, _ = check_endgame(board, reserves, player_to_move, ply)
            if over:
                return (
                    0
                    if winner == 0
                    else (WIN_SCORE - ply if winner == root_player else -WIN_SCORE + ply) #v9: by distance, see below
                )
            tops = None
        else:
            tops = _tops(board)
            for side in (player_to_move, 3 - player_to_move):
                if _has_line(tops[0], side):
                    #before: every win scored exactly +1 000 000 and every loss −1 000 000 no matter when it happened in the game
                    #v9: from Ethan, wins and losses are scored by the move number they happen on (faster win and a slower loss score better)
                    return WIN_SCORE - ply if side == root_player else -WIN_SCORE + ply
            if ply >= constants.MAX_PLIES:
                return 0
            if depth == 0 and not _can_move(*tops, reserves, player_to_move):
                return -WIN_SCORE + ply if player_to_move == root_player else WIN_SCORE - ply #v9: by distance
        if depth == 0:
            return self._evaluate(board, reserves, player_to_move, root_player, tops)

        key = state_key(board, reserves, player_to_move)#v7: the positions key for the table
        
        #v10: small fix, added the move number to the key
        key += bytes([ply]) #reasoning is bc the same move near the 100 move draw limit is not worth the same as say the same move within the first 1o moves for example
        #score from earlier in the game is never reused near the 100 move limit

        #save the original alpha-beta window bc its needed at the end of the function
        orig_alpha = alpha
        orig_beta = beta

        tt_move: Move | None = None #if position isnt in the table theres no remembered move. Just a type hint, doesnt affect anything when the code runs

        #v7 and v10: table lookup
        entry = self._tt.get(key) #equals none if we never searched the position
        if entry is not None:
            tt_depth, tt_flag, tt_score, tt_move = entry #depth searched, exact or only at least/at most, the actual score, best move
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

        next_player = 3 - player_to_move
        moves = get_valid_moves(board, reserves, player_to_move)
        if not moves:
            if constants.ALLOW_MOVES:
                return -WIN_SCORE + ply if player_to_move == root_player else WIN_SCORE - ply #v9: adapted from Ethan, line 474, by distance
            return self._minimax(
                board,
                reserves,
                next_player,
                root_player,
                depth - 1,
                ply + 1,
                alpha,
                beta,
            )

        distance = ply - self._root_ply
        killers = self._killers[distance]
        history = self._history

        #v7: order the moves. The order is 1.Killers, then 2.Table and then everything else, sorted by their history score
        moves.sort(
            key=lambda m: (m not in killers, m != tt_move, -history.get((player_to_move, m), 0))
        )

        maximizing = player_to_move == root_player
        best_score = -math.inf if maximizing else math.inf
        #v7: from Ethan, best move saved in the table
        best_mv: Move | None = moves[0]
    
        for move in moves:
            self._check_time()
            #v6:Ethan 488-493/507-512 (the inner loops from his code) with my names and _minimax
            #make the move in place, search, then undo
            _apply_move(board, reserves, player_to_move, move)
            try:
                score = self._minimax(
                    board,
                    reserves,
                    next_player,
                    root_player,
                    depth - 1,
                    ply + 1,
                    alpha,
                    beta,
                )
            finally:
                _undo_move(board, reserves, player_to_move, move)
            if maximizing:
                if score > best_score: #v7: remember which move was best
                    best_mv = move
                best_score = max(best_score, score)
                alpha = max(alpha, best_score)
            else:
                if score < best_score: #v7: Ethan 514-516
                    best_mv = move
                best_score = min(best_score, score)
                beta = min(beta, best_score)
            if alpha >= beta:
                if move not in killers:
                    self._killers[distance] = (move,) + killers[:1]
                history_key = (player_to_move, move) #v7: renamed from key bc it clashed with the name key used as the table key
                history[history_key] = history.get(history_key, 0) + depth * depth
                break

        
        #v7: Ethan line 524-541, save position's result and best move
        # store result in the table
        if len(self._tt) >= MAX_TT_SIZE: #whipe table if it reaches max size
            self._tt.clear()

        #exact score or just a bound if alphabeta cuts it
        if best_score <= orig_alpha:
            flag = TT_UPPER
        elif best_score >= orig_beta:
            flag = TT_LOWER
        else:
            flag = TT_EXACT

        store_score = best_score
        if store_score > WIN_SCORE - 1000:
            store_score += ply
        elif store_score < -WIN_SCORE + 1000:
            store_score -= ply

        self._tt[key] = (depth, flag, store_score, best_mv)
        return best_score

    def _evaluate(
        self,
        board: np.ndarray,
        reserves: np.ndarray,
        player_to_move: int,
        root_player: int,
        tops: tuple[list, list] | None = None,
    ) -> int:
        
        #v8: evaluation cache
        #position already evaluated is looked up in constant time rather than reevaluated
        key = state_key(board, reserves, player_to_move) + bytes([root_player])
        score = self._eval_cache.get(key)
        if score is None:
            score = evaluate(
                board, reserves, root_player, 3 - root_player, player_to_move, tops
            )
            if len(self._eval_cache) >= MAX_EVAL_CACHE: #full: start over
                self._eval_cache.clear()
            self._eval_cache[key] = score
        return score

    def _check_time(self) -> None:
        if time.perf_counter() >= self._deadline:
            raise SearchTimeout
