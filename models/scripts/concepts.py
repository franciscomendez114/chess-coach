# Positional concepts for the fact sheet: pawn structure, files, outposts, king safety, space, mobility.
# Pure python-chess, no engine. Gives the coach the "why" words (weak pawns, open files, a safe king)
# that tactics alone do not, so quiet positions have something true to explain.

import chess

COLOR_NAMES = {chess.WHITE: "White", chess.BLACK: "Black"}


def forward(color):
    return 1 if color == chess.WHITE else -1


def is_ahead(color, rank, of_rank):
    # Is `rank` further up the board than `of_rank`, seen from `color`'s side?
    return rank > of_rank if color == chess.WHITE else rank < of_rank


def pawns_on_files(board, color, files):
    return [sq for sq in board.pieces(chess.PAWN, color) if chess.square_file(sq) in files]


def pawn_structure(board, color):
    enemy = not color
    pawns = board.pieces(chess.PAWN, color)
    result = {"passed": [], "isolated": [], "doubled": [], "backward": []}

    for sq in pawns:
        file, rank = chess.square_file(sq), chess.square_rank(sq)
        neighbours = {file - 1, file + 1}

        # Passed: no enemy pawn ahead on this file or the files next to it
        if not any(is_ahead(color, chess.square_rank(e), rank)
                   for e in pawns_on_files(board, enemy, neighbours | {file})):
            result["passed"].append(chess.square_name(sq))

        # Isolated: no friendly pawn on the files next to it
        friends = pawns_on_files(board, color, neighbours)
        if not friends:
            result["isolated"].append(chess.square_name(sq))
            continue

        # Backward: every friendly neighbour is already ahead of it, so none can ever defend it,
        # and an enemy pawn guards the square in front, so it cannot catch up safely
        front = sq + 8 * forward(color)
        can_be_supported = any(not is_ahead(color, chess.square_rank(f), rank) for f in friends)
        front_guarded = 0 <= front < 64 and board.attackers(enemy, front) & board.pieces(chess.PAWN, enemy)
        if not can_be_supported and front_guarded:
            result["backward"].append(chess.square_name(sq))

    for file in range(8):
        on_file = pawns_on_files(board, color, {file})
        if len(on_file) > 1:
            result["doubled"].append(chess.FILE_NAMES[file])
    return result


def file_status(board):
    # Open: no pawns at all. Half-open for a side: none of its own pawns, but enemy pawns.
    status = {"open": [], "half_open": {"White": [], "Black": []}}
    for file in range(8):
        white = pawns_on_files(board, chess.WHITE, {file})
        black = pawns_on_files(board, chess.BLACK, {file})
        name = chess.FILE_NAMES[file]
        if not white and not black:
            status["open"].append(name)
        elif not white:
            status["half_open"]["White"].append(name)
        elif not black:
            status["half_open"]["Black"].append(name)
    return status


def rooks_on_files(board, color, files):
    results = []
    for sq in board.pieces(chess.ROOK, color) | board.pieces(chess.QUEEN, color):
        name = chess.FILE_NAMES[chess.square_file(sq)]
        piece = chess.piece_name(board.piece_type_at(sq))
        if name in files["open"]:
            results.append(f"{piece} on {chess.square_name(sq)} (open {name}-file)")
        elif name in files["half_open"][COLOR_NAMES[color]]:
            results.append(f"{piece} on {chess.square_name(sq)} (half-open {name}-file)")
    return results


def outposts(board, color):
    # A knight or bishop in the enemy half, defended by a pawn, that no enemy pawn can ever attack
    enemy = not color
    results = []
    for piece_type in (chess.KNIGHT, chess.BISHOP):
        for sq in board.pieces(piece_type, color):
            file, rank = chess.square_file(sq), chess.square_rank(sq)
            in_enemy_half = rank in ((3, 4, 5) if color == chess.WHITE else (2, 3, 4))
            pawn_defended = board.attackers(color, sq) & board.pieces(chess.PAWN, color)
            can_be_chased = any(is_ahead(color, chess.square_rank(e), rank)
                                for e in pawns_on_files(board, enemy, {file - 1, file + 1}))
            if in_enemy_half and pawn_defended and not can_be_chased:
                results.append(f"{chess.piece_name(piece_type)} on {chess.square_name(sq)}")
    return results


def king_safety(board, color):
    king = board.king(color)
    if king is None:
        return None
    file, rank = chess.square_file(king), chess.square_rank(king)
    near_files = {f for f in (file - 1, file, file + 1) if 0 <= f < 8}

    # Shield: own pawns one or two squares in front of the king, on its file or the files next to it
    shield = [chess.square_name(sq) for sq in pawns_on_files(board, color, near_files)
              if chess.square_rank(sq) - rank in (forward(color), 2 * forward(color))]

    # Enemy pieces (not pawns or the king) that hit the king or the squares around it, with the squares they hit
    zone = chess.SquareSet(chess.BB_KING_ATTACKS[king]) | chess.SquareSet.from_square(king)
    attackers = {}
    for sq in sorted(zone):
        for attacker in board.attackers(not color, sq):
            if board.piece_type_at(attacker) not in (chess.PAWN, chess.KING):
                attackers.setdefault(attacker, []).append(chess.square_name(sq))

    return {
        "square": chess.square_name(king),
        "shield": shield,
        "attackers": [f"{chess.piece_symbol(board.piece_type_at(sq)).upper()}{chess.square_name(sq)} ({', '.join(hit)})"
                      for sq, hit in sorted(attackers.items())],
        "files_without_own_pawn": [chess.FILE_NAMES[f] for f in sorted(near_files)
                                   if not pawns_on_files(board, color, {f})],
    }


def pawn_space(board, color):
    # Squares in the opponent's half that our pawns control: a simple measure of space
    enemy_half = range(4, 8) if color == chess.WHITE else range(0, 4)
    controlled = chess.SquareSet()
    for sq in board.pieces(chess.PAWN, color):
        controlled |= chess.SquareSet(chess.BB_PAWN_ATTACKS[color][sq])
    return sum(1 for sq in controlled if chess.square_rank(sq) in enemy_half)


def mobility(board, color):
    # Moves available to `color` as if it were its turn (pseudo-legal, so both sides are counted the same way)
    copy = board.copy(stack=False)
    copy.turn = color
    copy.ep_square = None
    return copy.pseudo_legal_moves.count()


def majorities(board):
    # Pawn majorities by wing (queenside a-d, kingside e-h), the classic source of a passed pawn
    out = []
    for wing, files in (("queenside", {0, 1, 2, 3}), ("kingside", {4, 5, 6, 7})):
        white, black = len(pawns_on_files(board, chess.WHITE, files)), len(pawns_on_files(board, chess.BLACK, files))
        if white != black:
            leader = "White" if white > black else "Black"
            out.append(f"{leader} has a {wing} pawn majority ({max(white, black)} against {min(white, black)})")
    return out


def opposite_bishops(board):
    # One bishop each, on squares of different colours: often drawish in an endgame, sharp in a middlegame
    white, black = board.pieces(chess.BISHOP, chess.WHITE), board.pieces(chess.BISHOP, chess.BLACK)
    if len(white) != 1 or len(black) != 1:
        return False
    w, b = next(iter(white)), next(iter(black))
    return (chess.square_file(w) + chess.square_rank(w)) % 2 != (chess.square_file(b) + chess.square_rank(b)) % 2


def concepts(board):
    files = file_status(board)
    result = {"files": files, "bishop_pair": None, "majorities": majorities(board),
              "opposite_bishops": opposite_bishops(board)}
    for color in chess.COLORS:
        name = COLOR_NAMES[color]
        result[name] = {
            "pawns": pawn_structure(board, color),
            "heavy_pieces_on_files": rooks_on_files(board, color, files),
            "outposts": outposts(board, color),
            "king": king_safety(board, color),
            "space": pawn_space(board, color),
            "mobility": mobility(board, color),
        }
        if len(board.pieces(chess.BISHOP, color)) >= 2 and len(board.pieces(chess.BISHOP, not color)) < 2:
            result["bishop_pair"] = name
    return result


def render_concepts(c, phase):
    out = ["Pawn structure:"]
    for name in ("White", "Black"):
        pawns = c[name]["pawns"]
        parts = []
        if pawns["passed"]:
            # How far each passed pawn is from promoting, since that decides most endgames
            color = chess.WHITE if name == "White" else chess.BLACK
            def to_go(sq):
                rank = chess.square_rank(chess.parse_square(sq))
                n = 7 - rank if color == chess.WHITE else rank
                return f"{sq} ({n} square{'s' if n > 1 else ''} from promoting)"
            parts.append("passed " + ", ".join(to_go(sq) for sq in pawns["passed"]))
        parts += [f"{key} {' '.join(pawns[key])}" for key in ("isolated", "backward") if pawns[key]]
        if pawns["doubled"]:
            parts.append("doubled on the " + ", ".join(f"{f}-file" for f in pawns["doubled"]))
        out.append(f"   - {name}: " + ("; ".join(parts) if parts else "no passed, isolated, backward or doubled pawns"))

    files = c["files"]
    file_parts = [f"open: {', '.join(files['open'])}" if files["open"] else "no open files"]
    for name in ("White", "Black"):
        if files["half_open"][name]:
            file_parts.append(f"half-open for {name}: {', '.join(files['half_open'][name])}")
    out.append("Files: " + "; ".join(file_parts))

    for name in ("White", "Black"):
        if c[name]["heavy_pieces_on_files"]:
            out.append(f"{name} rooks and queens on open or half-open files: " + "; ".join(c[name]["heavy_pieces_on_files"]))
        if c[name]["outposts"]:
            out.append(f"{name} outposts (pawn-defended, no enemy pawn can attack): " + "; ".join(c[name]["outposts"]))
    if c["majorities"]:
        out.append("Pawn majorities: " + "; ".join(c["majorities"]))
    if c["bishop_pair"]:
        out.append(f"Bishop pair: {c['bishop_pair']} (the other side does not have both bishops)")
    if c["opposite_bishops"]:
        out.append("Bishops: one each, on opposite colours")

    # In an endgame the king should be active, so shield and attackers are noise there
    if phase != "endgame":
        out.append("King safety:")
        for name in ("White", "Black"):
            king = c[name]["king"]
            parts = [f"pawn shield {' '.join(king['shield'])}" if king["shield"] else "no pawn shield"]
            if king["attackers"]:
                parts.append("enemy pieces hitting it or the squares next to it: " + ", ".join(king["attackers"]))
            else:
                parts.append("no enemy pieces hit the squares next to it")
            if king["files_without_own_pawn"]:
                parts.append("files next to it without its own pawn: " + ", ".join(king["files_without_own_pawn"]))
            if king["square"][0] in "de":
                parts.append("still in the center")
            out.append(f"   - {name} king on {king['square']}: " + "; ".join(parts))

    out.append(f"Space (squares in the other half controlled by pawns): White {c['White']['space']}, "
               f"Black {c['Black']['space']}, so {more(c, 'space', 'has more space', 'space is even')}")
    out.append(f"Mobility (moves available): White {c['White']['mobility']}, Black {c['Black']['mobility']}, "
               f"so {more(c, 'mobility', 'has more moves', 'mobility is even')}")
    return out


def more(c, key, leads, even):
    # The comparison in words, so "you have more space" is a lookup and not arithmetic
    white, black = c["White"][key], c["Black"][key]
    if white == black:
        return even
    return f"{'White' if white > black else 'Black'} {leads}"
