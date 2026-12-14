import { Dialog } from "../Dialog";
import { ChessComPane, PastePane } from "./ImportPanes";

const TITLES = {
  paste: "Paste a PGN or FEN",
  player: "Look up a player",
};
export type LibraryPane = keyof typeof TITLES;

export function Library({ pane, onClose }: { pane: LibraryPane; onClose: () => void }) {
  return (
    <Dialog title={TITLES[pane]} className="library" onClose={onClose}>
      {(close) => (
        <>
          {pane === "paste" && <PastePane onOpen={close} />}
          {pane === "player" && <ChessComPane onOpen={close} />}
        </>
      )}
    </Dialog>
  );
}
