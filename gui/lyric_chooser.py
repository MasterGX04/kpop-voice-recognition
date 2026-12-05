import tkinter as tk


class LyricChooser:
    """
    Small popup for a label that has several lyric cards on it (BTS-style split cards): pick the one to edit, or add a
    new card on the label. Rows use the same spec as gui.lyric_tooltip.LyricTooltip ({"name", "nameColor", "text",
    "note"}). Double-click / Enter / "Edit" picks the highlighted row; Escape / "Cancel" closes it.

    onPick(index) and onAddNew() run after the popup is gone, so they may open a modal editor.
    """
    BG = "#ffffff"
    SELECTED = "#cfe3ff"

    def __init__(self, root, rows, header, onPick, onAddNew=None, at=None):
        self.root = root
        self.rows = rows
        self.onPick = onPick
        self.onAddNew = onAddNew
        self.selected = 0
        self._rowFrames = []

        win = self.win = tk.Toplevel(root)
        win.title("Which lyric?")
        win.transient(root)
        win.resizable(False, False)
        win.configure(bg=self.BG)
        if at:
            win.geometry(f"+{at[0] + 10}+{at[1] + 10}")

        tk.Label(win, text=header, bg=self.BG, fg="#555555", font=("Arial", 9), anchor="w", justify="left",
                 padx=10, pady=6).pack(fill="x")
        listFrame = tk.Frame(win, bg=self.BG, padx=6)
        listFrame.pack(fill="x")
        for i, row in enumerate(rows):
            self._buildRow(listFrame, i, row)

        buttons = tk.Frame(win, bg=self.BG, padx=8, pady=8)
        buttons.pack(fill="x")
        tk.Button(buttons, text="Edit", width=8, command=self._pick).pack(side="left")
        if onAddNew:
            tk.Button(buttons, text="Add new lyric here", command=self._addNew).pack(side="left", padx=6)
        tk.Button(buttons, text="Cancel", width=8, command=self.close).pack(side="right")

        win.bind("<Return>", lambda e: self._pick())
        win.bind("<Escape>", lambda e: self.close())
        win.bind("<Up>", lambda e: self._select(self.selected - 1))
        win.bind("<Down>", lambda e: self._select(self.selected + 1))
        win.protocol("WM_DELETE_WINDOW", self.close)
        self._select(0)
        win.update_idletasks()
        win.grab_set()
        win.focus_force()

    def _buildRow(self, parent, i, row):
        frame = tk.Frame(parent, bg=self.BG, padx=6, pady=3)
        frame.pack(fill="x", pady=1)
        parts = []
        if row.get("name"):
            parts.append(tk.Label(frame, text=row["name"] + "  ", bg=self.BG, fg=row.get("nameColor") or "#000000",
                                  font=("Arial", 10, "bold")))
        parts.append(tk.Label(frame, text=row.get("text", ""), bg=self.BG, fg="#111111", font=("Arial", 10)))
        if row.get("note"):
            parts.append(tk.Label(frame, text="  " + row["note"], bg=self.BG, fg="#777777", font=("Arial", 9, "italic")))
        for part in parts:
            part.pack(side="left")
        for widget in [frame] + parts:
            widget.bind("<Button-1>", lambda e, i=i: self._select(i))
            widget.bind("<Double-Button-1>", lambda e, i=i: (self._select(i), self._pick()))
        self._rowFrames.append((frame, parts))

    def _select(self, index):
        if not self._rowFrames:
            return
        self.selected = max(0, min(len(self._rowFrames) - 1, index))
        for i, (frame, parts) in enumerate(self._rowFrames):
            color = self.SELECTED if i == self.selected else self.BG
            frame.configure(bg=color)
            for part in parts:
                part.configure(bg=color)

    def _pick(self):
        index = self.selected
        self.close()
        self.root.after(0, lambda: self.onPick(index))

    def _addNew(self):
        self.close()
        self.root.after(0, self.onAddNew)

    def close(self):
        try:
            self.win.grab_release()
            self.win.destroy()
        except tk.TclError:
            pass
