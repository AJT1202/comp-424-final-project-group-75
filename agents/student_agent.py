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

#v13: evaluator weights (Options 1-5) from transposition-table lines 14-41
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
WIN_SCORE = 1_000_000 #score for win/loss position, needs to be larger than anything the evaluator can give
TIME_MARGIN_SECONDS = 0.30 #stop searching at 1.70 secs

#v7: from Ethan line 45-48 (table size cap and the 3 kinds of stored score)
MAX_TT_SIZE = 150_000
TT_EXACT = 0
TT_LOWER = 1
TT_UPPER = 2


MAX_EVAL_CACHE = 200_000 #v8: limit on remembered evaluator scores, gets wiped when full
REPETITION_PENALTY = 45 #v17: from Ethan line 44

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


#v13: from Ethan lines 55-348, his whole evaluator copied as is (except the v12 fork fix)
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
    #v18: eval fix, before it returned the biggest reserve piece right away and never looked at board pieces,
    #now the biggest reserve piece is the starting point and board pieces can still beat it
    best = -1
    for s in (constants.LARGE, constants.MEDIUM, constants.SMALL):
        if reserves[side, s] > 0:
            best = s
            break
    if best == constants.LARGE or not constants.ALLOW_MOVES:
        return best

    opp = 3 - side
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


#v18: eval fix, largest piece size that really wins on (target_r, target_c) with one move, or -1
#a board piece only counts if after moving it the side has the whole line and the opponent has none
#so lifting a piece out of the same line no longer counts as a threat
def _max_winning_size(board: np.ndarray, owners: list[list[int]], sizes: list[list[int]],
                      reserves: np.ndarray, side: int, target_r: int, target_c: int,
                      lines: tuple, win_len: int) -> int:
    top = sizes[target_r][target_c]
    best = -1
    for s in (constants.LARGE, constants.MEDIUM, constants.SMALL):
        if reserves[side, s] > 0:
            if s > top:
                best = s  #placing from the reserve uncovers nothing and the other 3 squares are already ours
            break
    if best == constants.LARGE or not constants.ALLOW_MOVES:
        return best

    opp = 3 - side
    orig_target_owner = owners[target_r][target_c]
    n = constants.BOARD_SIZE
    for r in range(n):
        for c in range(n):
            if (r == target_r and c == target_c) or owners[r][c] != side:
                continue
            s = sizes[r][c]
            if s <= best or s <= top:
                continue
            owners[r][c] = _under_owner(board, r, c, s)
            owners[target_r][target_c] = side
            wins = not _has_line_fast(owners, opp, lines, win_len) and _has_line_fast(owners, side, lines, win_len)
            owners[r][c] = side
            owners[target_r][target_c] = orig_target_owner
            if wins:
                best = s
                if best == constants.LARGE:
                    return best
    return best


#v18 eval fix, the defender can also stop a threat by covering one of the attackers 3 line pieces with a bigger piece, not only by blocking the open square
def _can_cover_line_piece(board: np.ndarray, owners: list[list[int]], sizes: list[list[int]],
                          reserves: np.ndarray, defender: int, line: tuple, target_r: int, target_c: int,
                          lines: tuple, win_len: int) -> bool:
    for r, c in line:
        if (r == target_r and c == target_c) or sizes[r][c] >= constants.LARGE:
            continue
        if _max_usable_size(board, owners, sizes, reserves, defender, r, c, lines, win_len) > sizes[r][c]:
            return True
    return False


def _line_and_threat_score(board: np.ndarray, owners: list[list[int]], sizes: list[list[int]],
                           reserves: np.ndarray, side: int, lines: tuple, win_len: int) -> int:
    """Options 1 & 2: Compute weighted line progress and immediate threat score for `side`."""
    opp = 3 - side
    weights = LINE_WEIGHTS[win_len]
    score = 0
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
            score += weights[my_count]

        if my_count == win_len - 1 and open_cell is not None:
            tr, tc = open_cell
            target_size = sizes[tr][tc]
            if target_size < constants.LARGE:
                my_max = _max_winning_size(board, owners, sizes, reserves, side, tr, tc, lines, win_len) #v18:fix, was _max_usable_size
                if my_max > target_size:
                    threat_targets.add((tr, tc))
                    score += THREAT_WEIGHT
                    if my_max == constants.LARGE:
                        opp_max = _max_usable_size(board, owners, sizes, reserves, opp, tr, tc, lines, win_len)
                        if opp_max < constants.LARGE and not _can_cover_line_piece(
                                board, owners, sizes, reserves, opp, line, tr, tc, lines, win_len):  #v18, eval fix
                            score += UNSTOPPABLE_BONUS

    if len(threat_targets) >= 2:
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

#v15: exact check if side can win with one move follows the game rules not the evaluators threat code Only the open 4th square of a line where side already has 3 tops can win
def _can_win_now(board: np.ndarray, owners: list, sizes: list, reserves: np.ndarray, side: int) -> bool:
    targets = set()
    for line in LINES[constants.WIN_LENGTH]:
        mine = 0
        open_cell = None
        for r, c in line:
            o = owners[r][c]
            if o == side:
                mine += 1
            elif o == constants.OBSTACLE:
                break
            else:
                open_cell = (r, c)
        else:
            if mine == constants.WIN_LENGTH - 1:
                targets.add(open_cell)
    if not targets:
        return False
    biggest_reserve = max(
        (s for s in (constants.SMALL, constants.MEDIUM, constants.LARGE) if reserves[side, s] > 0),
        default=-1,
    )
    opp = 3 - side
    for tr, tc in targets:
        top = sizes[tr][tc]
        if biggest_reserve > top: #reserve piece never uncovers anything so its a win
            return True
        if not constants.ALLOW_MOVES:
            continue
        target_owner = owners[tr][tc]
        for r in range(constants.BOARD_SIZE):
            for c in range(constants.BOARD_SIZE):
                if owners[r][c] != side or sizes[r][c] <= top or (r == tr and c == tc):
                    continue
                #try lifting this piece onto the target if it uncovers an opponent line the opponent wins
                owners[r][c] = _under_owner(board, r, c, sizes[r][c])
                owners[tr][tc] = side
                wins = not _has_line(owners, opp) and _has_line(owners, side)
                owners[r][c] = side
                owners[tr][tc] = target_owner
                if wins:
                    return True
    return False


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
class StudentAgentV4(Agent):
    def __init__(self) -> None:
        super().__init__()
        self.name = "StudentAgent"
        self._turns_played = 0 #how many times we called step() this game
        self._deadline = 0.0
        self._root_ply = 0 #ply at start of curr search to keep track of depth for _minimax()
        self._killers: list[tuple[Move, ...]] = [()] * (constants.MAX_PLIES + 1) #v5 change: one slot per possible depth below root, each with at most 2 moves (most recent moves to cause cutoff at depth corresponding to index)
        self._history: dict[tuple[int, Move], int] = {} #v5 change: score per player/move, grows by depth*depth every time that move caused a cutoff
        #v7: from Ethan the transposition table/position key (depth, kind, score, best move)
        self._tt: dict[bytes, tuple[int, int, int, Move | None]] = {}
        self._eval_cache: dict[bytes, int] = {} #v8: evaluator cache
        self._partial_best: Move | None = None #v16: best fully searched root move of the unfinished depth
        self._seen_states: set[bytes] = set() #v17: from Ethan line 391, positions we already had on our turn this game
        #v13: from Ethan lines 386-388, per-game evaluator setup (filled on the first call)
        self._square_weights: list[list[int]] | None = None
        self._cell_lines: list[list[tuple]] | None = None
        self._removed_size: int | None = None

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
        #v14: table is no longer reset between turns so repeated positions reuse old results

        self._game_setup(board, reserves, player) #v13
        self._seen_states.add(state_key(board, reserves, player)) #v17: from Ethan line 555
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
                #v16: the unfinished depth is only used if it fully searched the previous best (always tried first)
                #and then found a move that scored strictly better, otherwise its thrown away like before
                if self._partial_best is not None and self._partial_best != ordered_moves[0]:
                    committed_move = self._partial_best
                break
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
        self._partial_best = None #v16: best move among the moves fully searched so far at this depth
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
            self._partial_best = best_move #v16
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
            #v15: side to move can win with its next move, so score it as that win (one ply later) instead of a threat bonus
            if depth == 0 and _can_win_now(board, *tops, reserves, player_to_move):
                return WIN_SCORE - (ply + 1) if player_to_move == root_player else -WIN_SCORE + (ply + 1)
        if depth == 0:
            return self._evaluate(board, reserves, player_to_move, root_player, tops)

        key = state_key(board, reserves, player_to_move)#v7: the positions key for the table
        
        #v10: small fix, added the move number to the key
        #v14: only when the search below can reach the 100 move limit, thats the only place the move number changes the score
        near_cap = ply + depth >= constants.MAX_PLIES
        if near_cap:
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
            if tt_depth >= depth and (near_cap or ply + tt_depth < constants.MAX_PLIES): #v14: stored search must not have been able to reach the limit from here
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
                return -WIN_SCORE + ply if player_to_move == root_player else WIN_SCORE - ply #v9: from Ethan line 474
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
            if self._square_weights is None: #v13: only when _evaluate is called without step()
                self._game_setup(board, reserves, root_player)
            score = evaluate( #v13: Ethans evaluator builds its own top view, tops not used
                board, reserves, root_player, 3 - root_player, player_to_move,
                self._square_weights, self._cell_lines, self._removed_size,
            )
            if len(self._eval_cache) >= MAX_EVAL_CACHE: #full: start over
                self._eval_cache.clear()
            self._eval_cache[key] = score
        #v17: from Ethan lines 464-468, a position we already had this game gets pulled 45 toward 0 (done after the cache so the cache doesnt depend on the game history)
        if key[:-1] in self._seen_states:
            if score > 0:
                score -= REPETITION_PENALTY
            elif score < 0:
                score += REPETITION_PENALTY
        return score

    #v13: from Ethan lines 548-553, square weights, lines per cell and removed size are fixed for the whole game
    def _game_setup(self, board: np.ndarray, reserves: np.ndarray, player: int) -> None:
        lines = LINES[constants.WIN_LENGTH]
        if self._square_weights is None:
            self._square_weights = _compute_square_weights(board, lines)
            self._cell_lines = _compute_cell_lines(board, lines)
        if self._removed_size is None:
            self._removed_size = _find_removed_size(board, reserves, player)

    def _check_time(self) -> None:
        if time.perf_counter() >= self._deadline:
            raise SearchTimeout
