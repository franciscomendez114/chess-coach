import { create } from "zustand";
import { DEFAULTS, parseAppearance, type Appearance } from "./options";

// index.html reads this too, to avoid a flash of the wrong background.
const KEY = "chess-coach:appearance";

export const useAppearance = create<Appearance>(() => parseAppearance(localStorage.getItem(KEY)));

export function setAppearance(change: Partial<Appearance>) {
  useAppearance.setState(change);
  localStorage.setItem(KEY, JSON.stringify(useAppearance.getState()));
}

export const resetAppearance = () => setAppearance(DEFAULTS);

/** Theme and accent apply to the page; the board and chat read their own settings. */
function apply({ theme, accent }: Appearance) {
  const root = document.documentElement;
  root.dataset.theme = theme;
  root.dataset.accent = accent;
  document
    .querySelector('meta[name="theme-color"]')
    ?.setAttribute("content", getComputedStyle(root).getPropertyValue("--ground").trim());
}
apply(useAppearance.getState());
useAppearance.subscribe(apply);
