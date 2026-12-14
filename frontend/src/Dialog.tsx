import { useEffect, useRef, type ReactNode } from "react";

interface Props {
  title: string;
  className: string;
  onClose: () => void;
  children: (close: () => void) => ReactNode;
}

/** A modal window with a title and a Close button. Clicking outside also closes it. */
export function Dialog({ title, className, onClose, children }: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const close = () => dialog.current?.close();

  useEffect(() => {
    dialog.current?.showModal();
    dialog.current?.querySelector<HTMLElement>("input:not([type=radio]), textarea")?.focus();
  }, []);

  return (
    <dialog
      ref={dialog}
      className={`dialog ${className}`}
      aria-label={title}
      onClose={onClose}
      onClick={(e) => e.target === dialog.current && close()}
    >
      <div className="dialog-body">
        <div className="dialog-head">
          <h2>{title}</h2>
          <button type="button" onClick={close}>
            Close
          </button>
        </div>
        <div className="dialog-pane">{children(close)}</div>
      </div>
    </dialog>
  );
}
