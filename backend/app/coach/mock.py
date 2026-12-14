"""A rule-based stand-in for the coaching model.

It answers from board facts and the engine lines in the request, so it stays grounded,
but it has templates rather than understanding. It exists to exercise the whole experience.
"""

import asyncio
import re
from collections.abc import AsyncIterator

import chess

from app.coach import facts
from app.schemas.coach import (
    CoachEvent,
    CoachRequest,
    Line,
    LineEvent,
    Moment,
    Position,
    Reference,
    SuggestionsEvent,
    TextEvent,
)

SHOWN_PLIES = 6


def _pattern(words: str) -> re.Pattern[str]:
    return re.compile(rf"\b(?:{words})\b", re.I)


REPLY = _pattern(r"what if|what happens|responds?|response|repl(?:y|ies)|answers?|after|then")
COMPARE = _pattern(
    r"instead|better|worse|compared?|versus|vs|rather|or|difference|prefer|why not|why can'?t"
)
CHALLENGE = _pattern(
    r"are you sure|disagree|don'?t (?:think|believe|agree|buy)|not convinced|wrong about|prove|really"
)
MISTAKES = _pattern(
    r"go(?:es)? wrong|went wrong|mistakes?|blunders?|critical|turning point|los[et] this|key moments?"
)
HINT = _pattern(r"hint|clue|don'?t tell me|let me (?:guess|find|try)")
MOVE = _pattern(r"best|should|plan|recommend|candidates?|what would you|next move|idea")


class Script:
    """Collects an answer as paragraphs of text and clickable lines."""

    def __init__(self) -> None:
        self.events: list[CoachEvent] = []
        self._fresh = True

    def say(self, text: str) -> None:
        glue = "" if self._fresh or text[0] in ".,:" else " "
        self.events.append(TextEvent(text=glue + text))
        self._fresh = False

    def paragraph(self) -> None:
        if self.events:
            self.events.append(TextEvent(text="\n\n"))
            self._fresh = True

    def line(self, position: Position, moves: list[str]) -> None:
        if not self._fresh:
            self.events.append(TextEvent(text=" "))
        self.events.append(LineEvent(from_moves=position.moves, moves=moves))
        self._fresh = False

    def suggest(self, *questions: str | None) -> None:
        unique = list(dict.fromkeys(q for q in questions if q))
        if unique:
            self.events.append(SuggestionsEvent(questions=unique[:3]))


class MockCoach:
    name = "mock"

    def __init__(self, word_delay: float = 0.018):
        self._delay = word_delay

    async def answer(self, request: CoachRequest) -> AsyncIterator[CoachEvent]:
        for event in compose(request):
            if isinstance(event, TextEvent) and self._delay:
                for chunk in re.findall(r"\s*\S+|\s+", event.text):
                    yield TextEvent(text=chunk)
                    await asyncio.sleep(self._delay)
            else:
                yield event


def compose(request: CoachRequest) -> list[CoachEvent]:
    script = Script()
    question = request.question
    refs = request.references

    if refs:
        if request.unresolved:
            _unresolved(script, request)
            script.paragraph()
        last = refs[-1]
        rivals = [
            r for r in refs if r.position.moves == last.position.moves and r.move != last.move
        ]
        deeper = len(last.position.moves) > len(request.position.moves)
        if rivals:
            _compare(script, rivals[-1], last)
        elif COMPARE.search(question) and (rival := _rival(request, last)):
            _compare(script, rival, last)
        elif deeper or REPLY.search(question):
            _explore(script, last)
        else:
            _why(script, last)
    elif request.unresolved:
        _unresolved(script, request)
    elif MISTAKES.search(question):
        _mistakes(script, request)
    elif CHALLENGE.search(question) and (moves := _last_line(request)):
        _defend(script, request, moves)
    elif request.position.board().is_game_over():
        _game_over(script, request)
    elif HINT.search(question):
        _hint(script, request)
    elif MOVE.search(question):
        _recommend(script, request)
    else:
        _overview(script, request)
    return script.events


def _first(line: Line) -> chess.Move:
    return chess.Move.from_uci(line.moves[0])


def _engine_lines(request: CoachRequest) -> list[Line]:
    return request.analysis.lines if request.analysis else []


def _show(script: Script, position: Position, line: Line, limit: int = SHOWN_PLIES) -> None:
    script.line(position, line.moves[:limit])


def _payoff(board: chess.Board, line: Line) -> str | None:
    """What the line wins or costs for the side that starts it, when that is concrete."""
    if line.score.type == "mate":
        return None
    us = board.turn
    moves = [chess.Move.from_uci(m) for m in line.moves]
    change = facts.material_change(board, facts.settled(board, moves), us)
    name = facts.color_name(us)
    if change > 0:
        return f"If you follow it to the end, {name} wins {facts.points(change)}."
    if change < 0 and facts.score_for(line.score, us) > -0.8:
        return (
            f"{name} gives up {facts.points(-change)} along the way, "
            "so judge it by the activity, not the count."
        )
    if change < 0:
        return f"If you follow it to the end, {name} loses {facts.points(-change)}."
    return None


def _reply_question(board: chess.Board, line: Line) -> str | None:
    """A forcing reply the player is likely to wonder about, other than the main line's."""
    if len(line.moves) < 2:
        return None
    after = board.copy(stack=False)
    after.push(_first(line))
    main = chess.Move.from_uci(line.moves[1])
    forcing = [
        m for m in after.legal_moves if m != main and (after.is_capture(m) or after.gives_check(m))
    ]

    def captured(move: chess.Move) -> int:
        return facts.VALUE.get(after.piece_type_at(move.to_square) or 0, 0)

    choice = max(forcing, key=captured, default=main)
    return f"What if {facts.color_name(after.turn)} replies {after.san(choice)}?"


def _other(lines: list[Line], move: str) -> Line | None:
    return next((line for line in lines if line.moves[0] != move), None)


def _why(script: Script, ref: Reference) -> None:
    board = ref.position.board()
    move = chess.Move.from_uci(ref.move)
    us = board.turn
    san = board.san(move)

    script.say(facts.describe_move(board, move))
    if not ref.line:
        return
    ours = facts.score_for(ref.line.score, us)
    best = ref.alternatives[0] if ref.alternatives else None
    gap = facts.score_for(best.score, us) - ours if best and best.moves[0] != ref.move else 0

    if hanging := facts.left_hanging(board, move):
        if gap >= 0.5:
            script.say(f"The problem is the {hanging[0]}, which can now be taken.")
        elif ours > 0.3:
            script.say(
                f"The striking part is what it ignores: the {hanging[0]} can be taken. "
                "That is deliberate, because the reply to the capture is stronger than the loss."
            )
        else:
            script.say(f"It does allow the {hanging[0]} to be taken, so follow it up precisely.")

    if len(ref.line.moves) > 1:
        script.paragraph()
        script.say("The main line runs")
        _show(script, ref.position, ref.line)
        script.say(f"and {facts.verdict(ref.line.score)}.")
        if payoff := _payoff(board, ref.line):
            script.say(payoff)

    rival = _other(ref.alternatives, ref.move)
    if best and gap >= 0.5:
        script.paragraph()
        script.say("I would not choose it, though. Stockfish prefers")
        _show(script, ref.position, best, 3)
        script.say(f"where {facts.verdict(best.score)}.")
    elif rival:
        script.paragraph()
        if ours - facts.score_for(rival.score, us) >= 1:
            script.say("Precision matters here. The next best try is")
            _show(script, ref.position, rival, 3)
            script.say(f"and after that {facts.verdict(rival.score)}, so {san} is the move to find.")
        else:
            script.say("It is not the only good move. Consider")
            _show(script, ref.position, rival, 3)
            script.say(f"as well: there, {facts.verdict(rival.score)}.")
    script.suggest(
        _reply_question(board, ref.line),
        f"Would {board.san(_first(rival))} be better instead?" if rival else None,
        "What is the plan from here?",
    )


def _explore(script: Script, ref: Reference) -> None:
    board = ref.position.board()
    move = chess.Move.from_uci(ref.move)
    them, us = facts.color_name(board.turn), facts.color_name(not board.turn)

    script.say(facts.describe_move(board, move))
    if not ref.line:
        return
    after = board.copy(stack=False)
    after.push(move)
    answer = None
    if len(ref.line.moves) > 1:
        reply = chess.Move.from_uci(ref.line.moves[1])
        answer = after.san(reply)
        script.paragraph()
        script.say(f"{us}'s best answer is {answer}.")
        script.say(facts.describe_move(after, reply, "It"))
        script.say("Play could continue")
        _show(script, ref.position, ref.line)
        script.say(f"and {facts.verdict(ref.line.score)}.")
        if payoff := _payoff(board, ref.line):
            script.say(payoff)

    best = ref.alternatives[0] if ref.alternatives else None
    if best:
        script.paragraph()
        if best.moves[0] == ref.move:
            script.say(f"That is also {them}'s best move, so it is the line to prepare for.")
        else:
            side = board.turn
            loss = facts.score_for(best.score, side) - facts.score_for(ref.line.score, side)
            script.say(
                f"So that is not {them}'s toughest reply. The better try is"
                if loss >= 0.5
                else f"It holds up well. {them} could also choose"
            )
            _show(script, ref.position, best, 4)
            script.say(f"and then {facts.verdict(best.score)}.")
    other = _other(ref.alternatives, ref.move)
    script.suggest(
        f"Why is {answer} the best answer?" if answer else None,
        f"What if {them} replies {board.san(_first(other))}?" if other else None,
    )


def _rival(request: CoachRequest, ref: Reference) -> Reference | None:
    """The move to compare against: the one under discussion, else the engine's choice."""

    def as_reference(line: Line) -> Reference:
        return ref.model_copy(update={"move": line.moves[0], "line": line})

    lines = {line.moves[0]: line for line in ref.alternatives}
    for turn in reversed(request.conversation):
        for shown in turn.lines if turn.role == "coach" else []:
            if shown.from_moves == ref.position.moves and shown.moves:
                move = shown.moves[0]
                if move != ref.move and move in lines:
                    return as_reference(lines[move])
    other = _other(ref.alternatives, ref.move)
    return as_reference(other) if other else None


def _compare(script: Script, first: Reference, second: Reference) -> None:
    if not first.line or not second.line:
        return _why(script, second)
    board = first.position.board()
    us = board.turn
    names = [board.san(chess.Move.from_uci(r.move)) for r in (first, second)]
    gap = facts.score_for(first.line.score, us) - facts.score_for(second.line.score, us)
    if abs(gap) < 0.3:
        script.say(
            f"There is little between them. {names[0]} and {names[1]} lead to "
            "different games, not better or worse ones."
        )
    else:
        winner, loser = names if gap > 0 else reversed(names)
        size = "a little" if abs(gap) < 0.8 else "clearly" if abs(gap) < 2 else "much"
        script.say(f"{winner} is {size} better than {loser}.")

    for ref in (first, second):
        move = chess.Move.from_uci(ref.move)
        script.paragraph()
        script.say(facts.describe_move(board, move))
        if hanging := facts.left_hanging(board, move):
            script.say(f"It leaves the {hanging[0]} where it can be taken.")
        script.say("Best play is")
        _show(script, ref.position, ref.line)
        script.say(f"and {facts.verdict(ref.line.score)}.")
        if payoff := _payoff(board, ref.line):
            script.say(payoff)

    better = first if gap >= 0 else second
    script.suggest(
        f"Why is {board.san(chess.Move.from_uci(better.move))} strong?",
        _reply_question(board, better.line),
    )


def _unresolved(script: Script, request: CoachRequest) -> None:
    turn = facts.color_name(request.position.board().turn)
    script.say(
        f"I can't find a legal way to play {facts.joined(request.unresolved)} here. "
        f"It is {turn}'s move in the position I'm looking at."
    )
    if not request.references and (lines := _engine_lines(request)):
        script.say("The moves I would consider are")
        for line in lines[:3]:
            _show(script, request.position, line, 1)
        script.say(". If you meant another position, go to it on the board and ask again.")


def _mistakes(script: Script, request: CoachRequest) -> None:
    color = {"white": chess.WHITE, "black": chess.BLACK}.get(request.player.color or "")
    moments = [(moment.position.board(), moment) for moment in request.moments]
    moments = [(b, m) for b, m in moments if color is None or b.turn == color]
    if not moments:
        script.say(
            "I don't see a serious slip in the moves reviewed so far. "
            "If the review is still running, ask me again once it finishes."
        )
        script.suggest("What is the plan from here?", "Who is better here?")
        return

    worst = sorted(moments, key=lambda m: m[1].win_after - m[1].win_before)[:3]
    worst.sort(key=lambda m: len(m[1].position.moves))
    script.say(
        "One moment mattered most." if len(worst) == 1 else f"{len(worst)} moments mattered most."
    )
    for board, moment in worst:
        _moment(script, board, moment)
    script.suggest("What is the plan from here?", "Who is better here?")


def _moment(script: Script, board: chess.Board, moment: Moment) -> None:
    script.paragraph()
    script.line(moment.position, [moment.move])
    article = "an" if moment.severity == "inaccuracy" else "a"
    script.say(
        f"was {article} {moment.severity}. {facts.color_name(board.turn)}'s winning chances went "
        f"from {moment.win_before:.0f}% to {moment.win_after:.0f}%."
    )
    if not moment.best or moment.best.moves[0] == moment.move:
        return
    if hanging := facts.left_hanging(board, chess.Move.from_uci(moment.move)):
        script.say(f"It left the {hanging[0]} vulnerable.")
    script.say("Better was")
    _show(script, moment.position, moment.best, 4)
    script.say(".")
    script.say(facts.describe_move(board, _first(moment.best)))


def _last_line(request: CoachRequest) -> list[str] | None:
    """The line most recently shown for the current position."""
    for turn in reversed(request.conversation):
        for line in turn.lines if turn.role == "coach" else []:
            if line.from_moves == request.position.moves and line.moves:
                return line.moves
    return None


def _defend(script: Script, request: CoachRequest, moves: list[str]) -> None:
    board = request.position.board()
    san = board.san(chess.Move.from_uci(moves[0]))
    match = next((line for line in _engine_lines(request) if line.moves[0] == moves[0]), None)
    script.say("That is a fair challenge, so let's test it.")
    if match and request.analysis:
        script.say(f"At depth {request.analysis.depth}, Stockfish follows {san} with this line:")
        _show(script, request.position, match)
        script.say(f". Its judgment is that {facts.verdict(match.score)}.")
        if payoff := _payoff(board, match):
            script.say(payoff)
    else:
        script.say("This is the line I am relying on:")
        script.line(request.position, moves)
        script.say(".")
    script.paragraph()
    script.say(
        "Click through it and look for the first move you disagree with. "
        "Play your improvement on the board, then ask me about it there."
    )
    script.suggest(_reply_question(board, match) if match else None, f"Why is {san} good?")


def _game_over(script: Script, request: CoachRequest) -> None:
    board = request.position.board()
    if board.is_checkmate():
        script.say(f"This is checkmate. {facts.color_name(not board.turn)} has won.")
    else:
        script.say("The game is over here, and it is a draw.")
    script.say("Step back a few moves and ask me where it turned.")
    script.suggest("Where did this game go wrong?")


def _no_analysis(script: Script) -> None:
    script.say("I don't have engine analysis for this position yet, so I won't guess at a move.")


def _hint(script: Script, request: CoachRequest) -> None:
    if not (lines := _engine_lines(request)):
        return _no_analysis(script)
    board = request.position.board()
    move = _first(lines[0])
    threatened = {} if board.is_check() else facts.capturable(board, not board.turn)
    if board.is_capture(move):
        nudge = "Start with the captures, including the ones that look wrong at first."
    elif board.gives_check(move):
        nudge = "Look at every check."
    elif threatened:
        piece = facts.piece_at(board, max(threatened, key=threatened.__getitem__))
        nudge = f"The {piece} is under fire. Ask whether you have to respond to that at all."
    else:
        nudge = "Nothing is forced, so ask which of your pieces is doing the least."
    kind = chess.piece_name(board.piece_type_at(move.from_square) or chess.PAWN)
    script.say(f"{nudge} The move I have in mind is made by a {kind}.")
    script.paragraph()
    script.say("Try it on the board, then ask me about whatever you played.")
    script.suggest("Show me the best move", "Who is better here?")


def _recommend(script: Script, request: CoachRequest) -> None:
    if not (lines := _engine_lines(request)):
        return _no_analysis(script)
    best = lines[0]
    _why(
        script,
        Reference(
            text="",
            position=request.position,
            move=best.moves[0],
            line=best,
            alternatives=lines,
        ),
    )


def _overview(script: Script, request: CoachRequest) -> None:
    board = request.position.board()
    lines = _engine_lines(request)
    side = facts.color_name(board.turn)
    script.say(
        f"It is {side} to move, and {facts.verdict(lines[0].score)}."
        if lines
        else f"It is {side} to move."
    )
    for note in facts.position_notes(board)[:4]:
        script.say(note)
    if lines:
        move = _first(lines[0])
        script.paragraph()
        script.say("The move to look at first is")
        _show(script, request.position, lines[0], 4)
        script.say(".")
        script.say(facts.describe_move(board, move))
        script.suggest(
            f"Why is {board.san(move)} good?",
            "Give me a hint instead",
            "Where did this game go wrong?",
        )
