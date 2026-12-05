import tkinter as tk


class LyricTooltip:
    """
    Small light tooltip that follows the pointer: an optional grey header line, then one row per lyric
    (singer name in their colour, the lyric's first line, an optional grey note such as "(inferred)"), or a grey
    "nothing here" line. Used by the label lanes to show which lyric cards sit on the label being hovered.

    rows: list of dicts {"name", "nameColor", "text", "note"}; any key but "text" may be missing.
    """
    BG = "#fffdf2"
    GREY = "#777777"

    def __init__(self, root):
        self.root = root
        self._win = None
        self._body = None
        self.visible = False

    def _ensure(self):
        if self._win:
            return
        win = tk.Toplevel(self.root)
        win.overrideredirect(True)
        win.attributes("-topmost", True)
        win.withdraw()
        outer = tk.Frame(win, bg=self.BG, bd=1, relief="solid")
        outer.pack()
        self._body = tk.Frame(outer, bg=self.BG, padx=8, pady=5)
        self._body.pack()
        self._win = win

    def show(self, event, header=None, rows=None, emptyText=None):
        self._ensure()
        for child in self._body.winfo_children():
            child.destroy()
        if header:
            tk.Label(self._body, text=header, bg=self.BG, fg=self.GREY, font=("Arial", 8), anchor="w").pack(fill="x")
        for row in rows or []:
            line = tk.Frame(self._body, bg=self.BG)
            line.pack(fill="x", anchor="w")
            if row.get("name"):
                tk.Label(line, text=row["name"] + "  ", bg=self.BG, fg=row.get("nameColor") or "#000000",
                         font=("Arial", 10, "bold")).pack(side="left")
            tk.Label(line, text=row.get("text", ""), bg=self.BG, fg="#111111", font=("Arial", 10)).pack(side="left")
            if row.get("note"):
                tk.Label(line, text="  " + row["note"], bg=self.BG, fg=self.GREY,
                         font=("Arial", 9, "italic")).pack(side="left")
        if emptyText:
            tk.Label(self._body, text=emptyText, bg=self.BG, fg=self.GREY, font=("Arial", 10, "italic")).pack(anchor="w")
        self.move(event)
        self._win.deiconify()
        self.visible = True

    def move(self, event):
        if self._win:
            self._win.geometry(f"+{event.x_root + 14}+{event.y_root + 14}")

    def hide(self, event=None):
        if self._win:
            self._win.withdraw()
        self.visible = False
