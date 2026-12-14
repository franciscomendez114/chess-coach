import shutil
import chess
import chess.engine

STOCKFISH_PATH = shutil.which("stockfish")

board = chess.Board()
with chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH) as engine:
    infos = engine.analyse(board, chess.engine.Limit(depth=18), multipv=3)
    for info in infos:
        print(info["score"].white(), board.variation_san(info["pv"][:6]))