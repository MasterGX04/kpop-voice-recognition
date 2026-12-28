"""Small cross-platform helpers for Tk code (Windows / macOS / Linux).

- askString / askInteger: drop-in replacements for tkinter.simpledialog.askstring / askinteger.
  simpledialog calls ::tk::unsupported::MacWindowStyle on macOS, which Tk 9 removed, so it crashes
  there. These use a plain Toplevel and work on every platform.
- wheelUnits: converts a <MouseWheel> event into scroll "units" (Windows sends multiples of 120,
  macOS sends small values like 1-5, so int(delta / 120) rounds to 0 on a Mac).
"""
import sys
import tkinter as tk
from tkinter import ttk, messagebox


# macOS: trackpads/mice send many small deltas per swipe (1-10+ each, with inertia), and a canvas "unit" is
# ~10% of the visible height, so one unit per event is far too fast. Divide and carry the remainder instead.
# Raise MAC_WHEEL_DIVISOR to scroll slower, lower it to scroll faster.
MAC_WHEEL_DIVISOR = 8.0
MAC_WHEEL_MAX_UNITS = 2
_macWheelRemainder = 0.0


# The main shortcut key: Command on a Mac, Control elsewhere. A few shortcuts stay on Control on purpose
# (Command+H hides the app, Command+Space is Spotlight, Command+S would be mistaken for "save").
MOD_KEY = "Command" if sys.platform == "darwin" else "Control"
MOD_NAME = "Command" if sys.platform == "darwin" else "Ctrl"
REDO_SEQUENCES = (("<Command-Shift-Z>", "<Command-Shift-z>") if sys.platform == "darwin"
                  else ("<Control-y>",))


def wheelUnits(event):
    """Scroll units for yview_scroll(..., "units"): negative = up, positive = down."""
    global _macWheelRemainder
    delta = getattr(event, "delta", 0) or 0
    if delta == 0:
        return 0
    if sys.platform == "darwin":
        _macWheelRemainder += -delta / MAC_WHEEL_DIVISOR
        units = int(_macWheelRemainder)  # truncates toward zero
        _macWheelRemainder -= units
        return max(-MAC_WHEEL_MAX_UNITS, min(MAC_WHEEL_MAX_UNITS, units))
    steps = int(delta / 120)
    return -(steps if steps else (1 if delta > 0 else -1))


def placeTooltip(tip, event, offset=12):
    """Show `tip` (a widget inside the window) beside the pointer, flipping sides to stay within the window.

    Tooltips are drawn inside the window rather than as separate Toplevels: on macOS a separate borderless window
    popping up over a full-screen window switches the desktop to the app's other window.
    """
    top = tip.master
    tip.update_idletasks()
    w, h = tip.winfo_reqwidth(), tip.winfo_reqheight()
    x, y = event.x_root - top.winfo_rootx(), event.y_root - top.winfo_rooty()
    left = x + offset if x + offset + w <= top.winfo_width() else x - offset - w
    upper = y + offset if y + offset + h <= top.winfo_height() else y - offset - h
    tip.place(x=max(left, 0), y=max(upper, 0))
    tip.lift()


def askString(title, prompt, parent=None, initialvalue=None):
    """Modal text prompt. Returns the entered string, or None if cancelled."""
    return _ask(title, prompt, parent, "" if initialvalue is None else str(initialvalue), None)


def askInteger(title, prompt, parent=None, initialvalue=None, minvalue=None, maxvalue=None):
    """Modal integer prompt with range checking. Returns an int, or None if cancelled."""
    def convert(text):
        try:
            value = int(text.strip())
        except ValueError:
            raise ValueError("Please enter a whole number.")
        if minvalue is not None and value < minvalue:
            raise ValueError(f"The number must be at least {minvalue}.")
        if maxvalue is not None and value > maxvalue:
            raise ValueError(f"The number must be at most {maxvalue}.")
        return value
    return _ask(title, prompt, parent, "" if initialvalue is None else str(initialvalue), convert)


def _ask(title, prompt, parent, initial, convert):
    master = parent or tk._default_root
    result = {"value": None}

    win = tk.Toplevel(master)
    win.title(title)
    win.resizable(False, False)
    if parent is not None:
        win.transient(parent.winfo_toplevel())

    ttk.Label(win, text=prompt, justify="left", wraplength=520).pack(padx=14, pady=(14, 6), anchor="w")
    entry = ttk.Entry(win, width=50)
    entry.pack(padx=14, pady=4, fill="x")
    entry.insert(0, initial)
    entry.select_range(0, "end")

    def ok(_event=None):
        text = entry.get()
        if convert is not None:
            try:
                result["value"] = convert(text)
            except ValueError as err:
                messagebox.showwarning(title, str(err), parent=win)
                return
        else:
            result["value"] = text
        win.destroy()

    def cancel(_event=None):
        result["value"] = None
        win.destroy()

    buttons = ttk.Frame(win)
    buttons.pack(padx=14, pady=(8, 14), anchor="e")
    ttk.Button(buttons, text="Cancel", command=cancel).pack(side="right", padx=(6, 0))
    ttk.Button(buttons, text="OK", command=ok).pack(side="right")
    win.bind("<Return>", ok)
    win.bind("<Escape>", cancel)
    win.protocol("WM_DELETE_WINDOW", cancel)

    win.update_idletasks()
    if master is not None:
        top = master.winfo_toplevel()
        x = top.winfo_rootx() + (top.winfo_width() - win.winfo_width()) // 2
        y = top.winfo_rooty() + (top.winfo_height() - win.winfo_height()) // 3
        win.geometry(f"+{max(x, 0)}+{max(y, 0)}")
    win.deiconify()
    win.lift()
    entry.focus_set()
    try:
        win.grab_set()
    except tk.TclError:
        pass  # window not viewable yet on some platforms; still works non-grabbed
    win.wait_window()
    return result["value"]


def isDarkBackground(widget):
    """True if `widget`'s background is dark. Reads the real colour Tk resolved, so it follows macOS
    dark mode / Windows themes with no OS-specific code."""
    try:
        r, g, b = widget.winfo_rgb(widget.cget("bg"))  # 16-bit channels
    except tk.TclError:
        return False
    return (0.299 * r + 0.587 * g + 0.114 * b) / 65535 < 0.5


def themedFg(widget, light="#666666", dark="#9a9a9a"):
    """Pick a text colour for `widget`: `light` on light backgrounds, `dark` on dark ones.
    Call it where a hard-coded fg would otherwise be unreadable in dark mode (muted greys, dark reds)."""
    return dark if isDarkBackground(widget) else light
