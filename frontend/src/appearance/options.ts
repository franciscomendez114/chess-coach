/** Colors for each theme and accent live in styles.css, under the same ids. */
const THEMES = {
  black: "Black",
  graphite: "Graphite",
  plum: "Plum",
  navy: "Navy",
  pine: "Pine",
  dusk: "Dusk",
  mist: "Mist",
  sage: "Sage",
  sand: "Sand",
  white: "White",
};

export const OPTIONS = {
  theme: THEMES,
  accent: {
    mint: "Mint",
    blue: "Blue",
    violet: "Violet",
    rose: "Rose",
    amber: "Amber",
    cyan: "Cyan",
    lime: "Lime",
    coral: "Coral",
    iris: "Iris",
  },
  board: {
    terracotta: "Terracotta",
    walnut: "Walnut",
    green: "Green",
    blue: "Blue",
    gray: "Gray",
    lagoon: "Lagoon",
    lilac: "Lilac",
    cherry: "Cherry",
    slate: "Slate",
  },
  chatTheme: { match: "Same as app", ...THEMES },
  bubble: { subtle: "Subtle", accent: "Highlighted", outline: "Outlined" },
  chatFont: { book: "Book", clean: "Clean", mono: "Mono" },
  chatSize: { small: "Small", medium: "Medium", large: "Large" },
};

export type Appearance = { [K in keyof typeof OPTIONS]: keyof (typeof OPTIONS)[K] };

export const DEFAULTS: Appearance = {
  theme: "black",
  accent: "mint",
  board: "terracotta",
  chatTheme: "match",
  bubble: "subtle",
  chatFont: "book",
  chatSize: "medium",
};

interface BoardColors {
  light: string;
  dark: string;
  /** Coordinates, on each kind of square. */
  onLight: string;
  onDark: string;
  lastMove: string;
  picked: string;
  arrow: string;
}

/** Highlights are chosen per board: green on a green board would not show. */
export const BOARDS: Record<Appearance["board"], BoardColors> = {
  terracotta: {
    light: "#ecdcc3",
    dark: "#a8664f",
    onLight: "#8f5240",
    onDark: "#f3e3cb",
    lastMove: "rgb(126 200 172 / 0.5)",
    picked: "rgb(88 178 146 / 0.75)",
    arrow: "#3d9c80",
  },
  walnut: {
    light: "#f0d9b5",
    dark: "#ab7b55",
    onLight: "#855a37",
    onDark: "#fff3df",
    lastMove: "rgb(196 208 60 / 0.5)",
    picked: "rgb(150 172 44 / 0.75)",
    arrow: "#4b7f3c",
  },
  green: {
    light: "#ebecd0",
    dark: "#6c8f4c",
    onLight: "#4f6f33",
    onDark: "#f6f8e6",
    lastMove: "rgb(255 236 70 / 0.5)",
    picked: "rgb(240 200 30 / 0.75)",
    arrow: "#d07a14",
  },
  blue: {
    light: "#dee7ee",
    dark: "#6288aa",
    onLight: "#3f6388",
    onDark: "#f6fafd",
    lastMove: "rgb(245 215 90 / 0.5)",
    picked: "rgb(235 185 50 / 0.75)",
    arrow: "#d07a14",
  },
  lagoon: {
    light: "#d5efea",
    dark: "#43857e",
    onLight: "#215952",
    onDark: "#f5fffd",
    lastMove: "rgb(255 216 82 / 0.5)",
    picked: "rgb(248 169 33 / 0.75)",
    arrow: "#b44c10",
  },
  lilac: {
    light: "#ede5f6",
    dark: "#8b73ab",
    onLight: "#594075",
    onDark: "#fffaff",
    lastMove: "rgb(120 231 185 / 0.5)",
    picked: "rgb(54 201 156 / 0.75)",
    arrow: "#006955",
  },
  cherry: {
    light: "#fae2d9",
    dark: "#995363",
    onLight: "#783447",
    onDark: "#fff3ef",
    lastMove: "rgb(91 206 239 / 0.5)",
    picked: "rgb(44 171 219 / 0.75)",
    arrow: "#006186",
  },
  slate: {
    light: "#cedae4",
    dark: "#4c6078",
    onLight: "#33465d",
    onDark: "#f4faff",
    lastMove: "rgb(255 226 99 / 0.5)",
    picked: "rgb(250 179 42 / 0.75)",
    arrow: "#c5570c",
  },
  gray: {
    light: "#dcdcdc",
    dark: "#818181",
    onLight: "#5a5a5a",
    onDark: "#ffffff",
    lastMove: "rgb(100 168 235 / 0.5)",
    picked: "rgb(60 135 220 / 0.7)",
    arrow: "#2f74c0",
  },
};

/** Reads saved choices, falling back to the default for anything missing or unknown. */
export function parseAppearance(saved: string | null): Appearance {
  let stored: unknown;
  try {
    stored = JSON.parse(saved ?? "");
  } catch {
    return DEFAULTS;
  }
  if (typeof stored !== "object" || stored === null) return DEFAULTS;
  const valid = Object.entries(stored).filter(
    ([key, value]) =>
      Object.hasOwn(OPTIONS, key) &&
      typeof value === "string" &&
      Object.hasOwn(OPTIONS[key as keyof Appearance], value),
  );
  return { ...DEFAULTS, ...Object.fromEntries(valid) };
}
