import type { ReactNode } from "react";
import { Dialog } from "../Dialog";
import { resetAppearance, setAppearance, useAppearance } from "./appearance";
import { BOARDS, OPTIONS, type Appearance } from "./options";

export function AppearancePanel({ onClose }: { onClose: () => void }) {
  const theme = useAppearance((s) => s.theme);
  return (
    <Dialog title="Appearance" className="appearance" onClose={onClose}>
      {() => (
        <>
          <Choices
            setting="theme"
            label="Background"
            preview={(id) => (
              <span className="preview page" data-theme={id}>
                <i />
                <b />
              </span>
            )}
          />
          <Choices
            setting="accent"
            label="Highlight color"
            preview={(id) => <span className="preview dot" data-theme={theme} data-accent={id} />}
          />
          <Choices
            setting="board"
            label="Board"
            preview={(id) => {
              const { light, dark } = BOARDS[id];
              return (
                <span
                  className="preview squares"
                  style={{ backgroundImage: `conic-gradient(${dark} 25%, ${light} 0 50%, ${dark} 0 75%, ${light} 0)` }}
                />
              );
            }}
          />
          <h3>Chat</h3>
          <Choices
            setting="chatTheme"
            label="Chat background"
            preview={(id) => (
              <span
                className={id === "match" ? "preview bubbles match" : "preview bubbles"}
                data-theme={id === "match" ? theme : id}
              >
                <i />
                <b />
              </span>
            )}
          />
          <Choices setting="bubble" label="Your messages" />
          <Choices setting="chatFont" label="Coach's font" />
          <Choices setting="chatSize" label="Text size" />
          <button type="button" className="reset" onClick={resetAppearance}>
            Reset to defaults
          </button>
        </>
      )}
    </Dialog>
  );
}

interface ChoicesProps<K extends keyof Appearance> {
  setting: K;
  label: string;
  preview?: (id: Appearance[K]) => ReactNode;
}

function Choices<K extends keyof Appearance>({ setting, label, preview }: ChoicesProps<K>) {
  const value = useAppearance((s) => s[setting]);
  const options = Object.entries(OPTIONS[setting]) as [Appearance[K] & string, string][];
  return (
    <fieldset className={preview ? "choices" : "choices plain"}>
      <legend>{label}</legend>
      <div>
        {options.map(([id, name]) => (
          <label key={id}>
            <input
              type="radio"
              name={setting}
              checked={id === value}
              onChange={() => setAppearance({ [setting]: id } as Partial<Appearance>)}
            />
            {preview?.(id)}
            <span>{name}</span>
          </label>
        ))}
      </div>
    </fieldset>
  );
}
