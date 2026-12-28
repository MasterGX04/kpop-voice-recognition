from gui.platform_utils import MOD_NAME
import tkinter as tk

DELETE_LABEL = "label"
DELETE_BOTH = "both"


def askDeleteLabel(parent, labelDesc, previews, maxShown=4):
    """
    Confirm deleting a label that has lyric cards on it. Returns DELETE_LABEL (delete the label; the lyrics stay,
    orphaned), DELETE_BOTH (delete the label and those lyrics) or None (cancel / closed).

    labelDesc: e.g. "Rei 197-214". previews: one short text line per affected lyric.
    """
    result = {"value": None}
    win = tk.Toplevel(parent)
    win.title("Delete label")
    win.transient(parent)
    win.resizable(False, False)

    many = len(previews) > 1
    body = tk.Frame(win, padx=16, pady=12)
    body.pack(fill="x")
    tk.Label(body, text=f"Are you sure you want to delete this label?  ({labelDesc})", anchor="w",
             justify="left", font=("Arial", 10, "bold")).pack(fill="x")
    tk.Label(body, text=("These lyrics will be orphaned:" if many else "The lyric will be orphaned:"),
             anchor="w").pack(fill="x", pady=(8, 2))
    for text in previews[:maxShown]:
        tk.Label(body, text=f"“{text or '(empty)'}”", anchor="w", justify="left", padx=12,
                 wraplength=420).pack(fill="x")
    if len(previews) > maxShown:
        tk.Label(body, text=f"…and {len(previews) - maxShown} more", anchor="w", padx=12, fg="#666666").pack(fill="x")
    tk.Label(body, text=f"{MOD_NAME}+Z undoes either choice.", anchor="w", fg="#666666",
             font=("Arial", 9)).pack(fill="x", pady=(8, 0))

    def choose(value):
        result["value"] = value
        win.destroy()

    buttons = tk.Frame(win, padx=16, pady=8)
    buttons.pack(fill="x")
    cancel = tk.Button(buttons, text="Cancel", width=10, command=lambda: choose(None))
    cancel.pack(side="right")
    tk.Button(buttons, text="Delete label and lyric" + ("s" if many else ""), command=lambda: choose(DELETE_BOTH)
              ).pack(side="right", padx=6)
    tk.Button(buttons, text="Delete label only", command=lambda: choose(DELETE_LABEL)).pack(side="right")

    win.bind("<Escape>", lambda e: choose(None))
    win.protocol("WM_DELETE_WINDOW", lambda: choose(None))
    win.update_idletasks()
    x = parent.winfo_rootx() + max(0, (parent.winfo_width() - win.winfo_width()) // 2)
    y = parent.winfo_rooty() + max(0, (parent.winfo_height() - win.winfo_height()) // 3)
    win.geometry(f"+{x}+{y}")
    win.grab_set()
    cancel.focus_set()
    parent.wait_window(win)
    return result["value"]
