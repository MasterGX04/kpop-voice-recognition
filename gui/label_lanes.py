import tkinter as tk
from core.util_functions import pickTextColorForBg

class LabelLaneRenderer:
    """
    Draws label bars in up to N fixed lanes above the progress bar (DAW style).
    Uses greedy interval lane assignment by start time.

    labels: list like [memberName, startChunk, endChunk, isBacking, isAdlib]

    Bars can be hovered / double-clicked: setBarHandlers() registers callbacks that get (event, bar) where bar is
    {"member", "start", "end", "isBacking", "isAdlib"} - the label's own span, not the part clipped to the view.
    Only the rectangle is interactive (the duration text and edge triangles are disabled items, so the pointer
    never flickers between a bar and the text drawn on it).
    """
    def __init__(
        self,
        canvas: tk.Canvas,
        zoomManager,
        progressBarCanvas,
        getLabelsFn,
        getMemberColorFn,
        *,
        chunksPerSecond=25.0,   # 40ms chunks => 25 chunks/sec
        maxLanes=4,
        laneHeight=12,
        laneGap=4,
        topPadding=10,
        barOutline="#000000",
        tag="label_bar",
    ):
        self.canvas = canvas
        self.zoomManager = zoomManager
        self.progressBarCanvas = progressBarCanvas
        self.getLabels = getLabelsFn
        self.getMemberColor = getMemberColorFn

        self.chunksPerSecond = chunksPerSecond
        self.maxLanes = maxLanes
        self.laneHeight = laneHeight
        self.laneGap = laneGap
        self.topPadding = topPadding
        self.barOutline = barOutline
        self.tag = tag
        self.visible = True
        self._handlers = {}
        self._onRedraw = None

    def setBarHandlers(self, *, enter=None, move=None, leave=None, doubleClick=None, redraw=None):
        """Callbacks f(event, bar) for the pointer entering / moving over / leaving a bar and for a double click on
        it. Applies to bars drawn from now on (the next drawSection). `redraw()` runs before every redraw: the old
        bars are deleted then, so a pointer resting on one never gets its Leave."""
        self._handlers = {"<Enter>": enter, "<Motion>": move, "<Leave>": leave, "<Double-Button-1>": doubleClick}
        self._onRedraw = redraw

    def _bindBar(self, rectId, bar):
        for sequence, handler in self._handlers.items():
            if handler is not None:
                self.canvas.tag_bind(rectId, sequence, lambda event, h=handler, b=bar: h(event, b))

    def clear(self):
        self.canvas.delete(self.tag)
        
    def _durationSecs(self, start, end):
        # end is treated as exclusive in your tooltip math; keep consistent
        return round((end - start) / self.chunksPerSecond, 2)

    def _assignLanes(self, intervals):
        """
        intervals: list of dicts: { "member": str, "start": int, "end": int, ... }
        Sort by start, then greedy place into first lane where lastEnd < start,
        else spill into next lane. If still no lane (more than maxLanes overlap),
        clamp to last lane (lane maxLanes-1).
        """
        intervals.sort(key=lambda x: (x["start"], x["end"]))

        lastEnd = [-10**9] * self.maxLanes  # last end chunk in each lane
        for it in intervals:
            placed = False
            for lane in range(self.maxLanes):
                if lastEnd[lane] < it["start"]:
                    it["lane"] = lane
                    lastEnd[lane] = it["end"]
                    placed = True
                    break

            if not placed:
                # Too many overlaps. Robust fallback: clamp to last lane.
                it["lane"] = self.maxLanes - 1
                # Update lastEnd so later items still behave sensibly
                lastEnd[self.maxLanes - 1] = max(lastEnd[self.maxLanes - 1], it["end"])

        return intervals

    def drawSection(self, sectionIndex, progressBarWidth):
        """
        Draw label bars for labels that intersect the visible chunk window for sectionIndex.
        """
        if not self.visible:
            return

        if self._onRedraw:
            self._onRedraw()
        self.clear()

        chunksInView = self.zoomManager.currentChunksInView
        windowStart = sectionIndex * chunksInView
        windowEnd = windowStart + chunksInView

        # pull labels and filter those that intersect the window
        raw = self.getLabels() or []
        intervals = []
        for lab in raw:
            if len(lab) < 3:
                continue
            member, start, end = lab[0], lab[1], lab[2]
            isBacking = lab[3] if len(lab) > 3 else False
            isAdlib = lab[4] if len(lab) > 4 else False

            # intersect check: [start,end) intersects [windowStart, windowEnd)
            if end <= windowStart or start >= windowEnd:
                continue
            
            interval = {
                "member": member,
                "start": start,
                "end": end,
                "isBacking": isBacking,
                "isAdlib": isAdlib,
            }   
            intervals.append(interval)

        if not intervals:
            return

        self._assignLanes(intervals)

        # Geometry
        baseX = self.progressBarCanvas.winfo_x()
        barY = self.progressBarCanvas.winfo_y()

        # Lanes sit above the progress bar; lane 0 is closest to bar, lane 3 highest
        # You can invert if you prefer.
        for it in intervals:
            lane = it["lane"]

            wrapsLeft = it["start"] < windowStart
            wrapsRight = it["end"] > windowEnd

            # Clamp interval to window for drawing
            s = max(it["start"], windowStart)
            e = min(it["end"], windowEnd)

            # Convert chunk -> x in pixels within the section
            sRel = (s - windowStart) / chunksInView
            eRel = (e - windowStart) / chunksInView

            x1 = self.canvas.canvasx(baseX + sRel * progressBarWidth)
            x2 = self.canvas.canvasx(baseX + eRel * progressBarWidth)

            # Minimum visible width
            if x2 - x1 < 2:
                x2 = x1 + 2

            y2 = barY - self.topPadding - lane * (self.laneHeight + self.laneGap)
            y1 = y2 - self.laneHeight
            
            yMid = (y1 + y2) / 2
            fill = self.getMemberColor(it["member"]) or "#888888"
            self._drawEdgeGlyphs(x1, x2, yMid, fill, left=wrapsLeft, right=wrapsRight)


            rectId = self.canvas.create_rectangle(
                x1, y1, x2, y2,
                fill=fill,
                outline=self.barOutline,
                width=1,
                tags=(self.tag,)
            )
            self._bindBar(rectId, {k: it[k] for k in ("member", "start", "end", "isBacking", "isAdlib")})

            # Bonus: show duration in secs on the bar (keep short so it doesn’t clutter)
            dur = self._durationSecs(it["start"], it["end"])
            roleSuffix = ""
            if it["isAdlib"]:
                roleSuffix = " (A)"
            elif it["isBacking"]:
                roleSuffix = " (B)"

            text = f"{it['member']} {dur:.2f}s{roleSuffix}"
            textFill = pickTextColorForBg(fill)
            # Only draw text if there's enough room
            if (x2 - x1) >= 60:
                self.canvas.create_text(
                    x1 + 4,
                    (y1 + y2) / 2,
                    text=text,
                    anchor="w",
                    fill=textFill,
                    font=("Arial", 8),
                    tags=(self.tag,),
                    state=tk.DISABLED,
                )
    # end drawSection
    
    def _drawEdgeGlyphs(self, xLeft, xRight, yMid, fill, *, left=False, right=False):
        """
        Draw small DAW-style continuation triangles at the left/right edges.
        xLeft/xRight are the bar edges; yMid is vertical center of the bar lane.
        """
        triW = 7
        triH = 7

        if left:
            # left-pointing triangle near xLeft
            pts = [
                xLeft + 2, yMid,                 # tip (points left)
                xLeft + 2 + triW, yMid - triH/2, # top-right
                xLeft + 2 + triW, yMid + triH/2, # bottom-right
            ]
            self.canvas.create_polygon(
                pts, fill=fill, outline="", tags=(self.tag,), state=tk.DISABLED
            )

        if right:
            # right-pointing triangle near xRight
            pts = [
                xRight - 2, yMid,                 # tip (points right)
                xRight - 2 - triW, yMid - triH/2, # top-left
                xRight - 2 - triW, yMid + triH/2, # bottom-left
            ]
            self.canvas.create_polygon(
                pts, fill=fill, outline="", tags=(self.tag,), state=tk.DISABLED
            )
    
    def show(self):
        self.visible = True

    def hide(self):
        self.visible = False
        self.clear()

    def toggle(self):
        self.visible = not self.visible
        if not self.visible:
            self.clear()