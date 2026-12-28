from PIL import Image, ImageTk
import tkinter as tk
import bisect
import re
import tkinter.font as tkfont

from core.line_timing import karaokeUnits
from core.lyric_text import stripForDisplay as _stripForDisplay, stripAll

# The lyric font (Pretendard, a Korean font) draws curly quotes full-width, so "We’ll" shows as "We’ ll". Straight
# apostrophes are the same width in every font; one character for one, so no position or length changes.
_STRAIGHT_QUOTES = str.maketrans({"’": "'", "‘": "'", "`": "'"})


def straightQuotes(text):
    return text.translate(_STRAIGHT_QUOTES)


def stripForDisplay(text):
    return straightQuotes(_stripForDisplay(text))

LYRIC_ENTRANCE_ANIMATION_CHUNKS = 9   # entrance/push-down animation length, in 40ms chunks
LYRIC_LEAD_BUFFER_CHUNKS = 2
LYRIC_LEAD_CHUNKS = LYRIC_ENTRANCE_ANIMATION_CHUNKS + LYRIC_LEAD_BUFFER_CHUNKS  # = 11

class LyricBox:
    def __init__(self, canvas, parent, memberNames, circleImages,
                 koreanLyric, romanization, englishTrans,
                 startChunk, language, lyricId, isAdLib=False, adLibDuration=25,
                 linkedLabel=None, splitHyphens=False):
        self.canvas = canvas
        self.parent = parent
        self.memberNames = memberNames
        self.koreanLyric = koreanLyric
        self.romanization = romanization
        self.englishTrans = englishTrans
        self.startChunk = startChunk
        self.lyricId = lyricId
        self.linkedLabel = linkedLabel
        self.splitHyphens = splitHyphens   # le-le-lethal times as separate words (core.line_timing.timingTextOf)
        self.karaokeSpan = None    # (start, end) chunks, set by attachKaraokeTiming (TK2)
        self.karaokeTiming = None  # core.line_timing result, None when the lyric has no karaoke
        self.karaokeTokens = []    # one canvas item per word/gap of the sung line (TK3), see _createKaraokeText
        self._karaokeSegments = None
        self._karaokeStarts = []   # start chunk of each karaoke unit, set by _karaokeLayout
        self._plainBase = 0
        self._measureFonts = {}
        self._litCount = None      # words currently painted lit (None = tokens not painted yet)
        self._lastKaraokeChunk = None   # the chunk last painted, so a rebuild (resize) can repaint at once
        self.isAdLib = isAdLib  # New flag for ad-libs
        self.adLibDuration = adLibDuration
        
        self.photoY = 0
        
        self.BASE_W = 1920
        self.BASE_H = 1080
        self.cardBgId = None
        
        self.circleImages = circleImages
        self.memberPhotos = self.resizeMemberImages(circleImages)
        self._animCursor = 0
        self._heldBaseY = None
        self.textItems = []  # Store canvas item IDs
        self.textOnlyItems = [] 
        self.totalHeight = 0  # To calculate total height of the lyric box
        self.isVisible = False
        self.language = language
        
        self.photoItemIds = []
        self._photoRefByItemId = {}
        
        # Assign colors for each member if multiple
        names = memberNames if isinstance(memberNames, list) else [memberNames]
        # "All" / Gang Vocal (and any name that is not a group member) has no member colour: getMemberColor returns None.
        # A None fill still draws (Tk default black) but crashes _karaokeColor's winfo_rgb the moment a word must be
        # dimmed - i.e. on every seek backwards - so give those lines an explicit black, as the lyric editor does.
        self.memberColors = [parent.getMemberColor(name, forLyrics=True) or "#000000" for name in names]
        # "All" / Gang Vocal: the whole group sings, so the words take the members' colours in turn instead of black.
        self.cycleColors = False
        if len(names) == 1 and names[0] in ("All", "Gang Vocal"):
            groupColors = [c for c in (parent.getMemberColor(m["name"], forLyrics=True) for m in getattr(parent, "members", []))
                           if c]
            if len(groupColors) > 1:
                self.memberColors, self.cycleColors = groupColors, True

        self.startY = -self.totalHeight
        self.endY = self._pxY(5)
        self.baseFontSizePx = 30
        
        self.fontSize = 20
        self.recalculateFontSize(baseFontPx=self.baseFontSizePx)
        self.animations = []
        
        self.lyricsPadding = self._pxY(30)
        self.addLyricDuration = LYRIC_ENTRANCE_ANIMATION_CHUNKS
        
        if isAdLib:
            self.createAdLibDisplay()
        else:
            self.createLyricDisplay()
            self.initializeLyricPosition()
            
        self.lastChunkSeen = -1
        self.hide()
    
    def recalculateFontSize(self, baseFontPx=15, minPx=12, maxPx=72, fontFamily="Pretendard Variable"):
        """
        Recompute font tuples based on current app height (scaleY).
        Design baseline: baseFontPx at 1080p (i.e., BASE_H).
        Call this whenever parent.scaleY changes (e.g., onCanvasResize).
        """
        scaleY = float(getattr(self.parent, "scaleY", 1.0) or 1.0)

        # Main scaling rule: font tracks fitted height scale
        size = int(round(baseFontPx * scaleY))

        # Clamp so it stays readable across extremes
        size = max(minPx, min(maxPx, size))
        self.fontSize = size
        
        self.font = (fontFamily, self.fontSize, "normal")
        self.boldFont = (fontFamily, self.fontSize, "bold")

        # If you want English slightly bigger than the base, scale the delta too
        # (keeps the +2 feeling consistent at different resolutions)
        englishDelta = max(1, int(round(2 * scaleY)))
        self.englishFont = (fontFamily, self.fontSize + englishDelta)
    
    def resizeMemberImages(self, memberPhotos):
        """
        Resize already-loaded member photos to match the current canvas scale.

        Assumes memberPhotos is a list of PIL.Image objects (typically the 'circle' images),
        already selected/saved in the correct order (so indices stay consistent).

        Base design size: 100px at 1920x1080, i.e.
        - width ratio  = 100/1920 of the design width
        - height ratio = 100/1080 of the design height
        """
        # Current scale from parent (computed in onCanvasResize)
        scaleY = getattr(self.parent, "scaleY", 1.0)

        # Base (design) size derived from ratios
        # (Equivalent to "100px in a 1920x1080 design")
        baseImgH = int((120 / 1080) * 1080)  # = 100, kept explicit for sanity
        imgH = max(1, int(baseImgH * scaleY))
        # Ensure list for consistency
        if not memberPhotos:
            transparent = Image.new("RGBA", (imgH, imgH), (0, 0, 0, 0))
            return [ImageTk.PhotoImage(transparent)]
        
        if not isinstance(memberPhotos, (list, tuple)):
            memberPhotos = [memberPhotos]
        
        resizedTkPhotos = []
        for img in memberPhotos:
            try:
                # Support either PIL.Image or ImageTk.PhotoImage being passed in
                pilImg = img
                if isinstance(img, ImageTk.PhotoImage):
                    # If you ever pass PhotoImage by accident, you can't reliably get PIL back.
                    # Treat it as unsupported to avoid silent wrong behavior.
                    raise TypeError("resizeMemberImages expects PIL.Image objects, not ImageTk.PhotoImage.")

                resizedPil = pilImg.resize((imgH, imgH), Image.LANCZOS)
                resizedTkPhotos.append(ImageTk.PhotoImage(resizedPil))
            except Exception as e:
                print(f"Warning: Failed to resize member image: {e}")

        return resizedTkPhotos
    
    def _baseAnchor(self):
        # you asked specifically for the 760/1920 ratio
        baseX = self.parent.targetLyricsX
        baseY = int((10  / 1080) * self.BASE_H)   # keep your old top padding but ratio-based
        return baseX, baseY
    
    def _anchorXY(self):
        baseX, baseY = self._baseAnchor()

        scaleX = getattr(self.parent, "scaleX", 1.0)
        scaleY = getattr(self.parent, "scaleY", 1.0)

        offX = getattr(self.parent, "viewportOffsetX", 0)
        offY = getattr(self.parent, "viewportOffsetY", 0)

        x = offX + int(baseX * scaleX)
        y = offY + int(baseY * scaleY)
        return x, y
    
    def _storeOffset(self, itemId, itemX, itemY):
        # store RELATIVE offsets (dx, dy)
        self.textItemOffsets.append((itemId, itemX - self.originX, itemY - self.originY))
    
    def _getEffectiveBlockHeightPx(self):
        """
        Returns the visual height the lyric should occupy on screen.

        This is the larger of:
        - the text/card height
        - the stacked member photo column height

        Used for enter animations and push-down spacing so multi-member stacks
        don't visually overlap or compress transitions.
        """
        textHeightPx = max(0, int(getattr(self, "totalHeight", 0)))

        members = getattr(self, "memberNames", [])
        if isinstance(members, str):
            numMembers = 1
        else:
            numMembers = max(1, len(members))

        photoColumnHeightPx = 0
        if self.memberPhotos:
            try:
                photoHeight = self.memberPhotos[0].height()
            except Exception:
                photoHeight = 0

            # Must match the overlap used in createLyricDisplay()
            photoOverlapY = self._pxY(10)

            if photoHeight > 0:
                photoColumnHeightPx = (
                    photoHeight * numMembers
                    - photoOverlapY * max(0, numMembers - 1)
                )

        return max(textHeightPx, photoColumnHeightPx)
    
    def initializeLyricPosition(self):
        startChunk = self.startChunk
        endChunk = self.startChunk + self.addLyricDuration

        endYBase = 10

        scaleY = getattr(self.parent, "scaleY", 1.0)
        if scaleY <= 0:
            scaleY = 1.0

        # Use EFFECTIVE visual height, not just text box height
        effectiveHeightPx = self._getEffectiveBlockHeightPx()
        effectiveHeightBase = effectiveHeightPx / scaleY

        # 1) Enter animation for THIS lyric
        # Start fully above the screen using the larger of text/card or image stack
        self.animatePosition(
            startY=-effectiveHeightBase,
            endY=endYBase,
            startChunk=startChunk,
            endChunk=endChunk
        )

        # 2) Compute push-down delta
        extraPadY = self._pxY(20)

        # Amount of vertical space this lyric should reserve
        additionalCanvasHeightPx = effectiveHeightPx + self.lyricsPadding + extraPadY
        pushDownBaseY = additionalCanvasHeightPx / scaleY

        if pushDownBaseY <= 0:
            return

        # 3) Push down existing NON-ADLIB lyrics active at this chunk
        existingLyricBoxes = []

        if hasattr(self.parent, "getActiveLyricBoxesAtChunk"):
            existingLyricBoxes = self.parent.getActiveLyricBoxesAtChunk(startChunk, excludeLyricId=self.lyricId) or []
        elif hasattr(self.parent, "activeLyricIds"):
            for lid in list(self.parent.activeLyricIds):
                lb = self.parent.lyrics.get(lid)
                if lb:
                    existingLyricBoxes.append(lb)

        for lb in existingLyricBoxes:
            if lb is self:
                continue

            if getattr(lb, "isAdLib", False):
                continue

            if getattr(self, "isAdLib", False):
                continue

            oldBaseY = lb.getBaseYAt(startChunk) if hasattr(lb, "getBaseYAt") else endYBase
            if oldBaseY is None:
                continue

            lb.animatePosition(
                startY=oldBaseY,
                endY=oldBaseY + pushDownBaseY,
                startChunk=startChunk,
                endChunk=endChunk
            )

        self.animations.sort(key=lambda a: a["startChunk"])
    
    def resetAnimCursor(self):
        self._animCursor = 0
        self._heldBaseY = None     
        self._lastChunkIndex = None
     
    def createAdLibDisplay(self):
        """Creates a visual representation of an ad-lib lyric (top-right aligned) with member name + lyric text."""
        self.textItems = []
        self.textItemOffsets = []
        self.totalHeight = 0

        padY = self._pxY(5)
        lineGapY = self._pxY(2)
        marginX = self._pxX(10)
        marginY = self._pxY(10)

        scaleX = getattr(self.parent, "scaleX", 1.0)
        scaleY = getattr(self.parent, "scaleY", 1.0)
        offX = getattr(self.parent, "viewportOffsetX", 0)
        offY = getattr(self.parent, "viewportOffsetY", 0)

        baseW = getattr(self.parent, "baseWidth", 1920)
        baseH = getattr(self.parent, "baseHeight", 1080)

        # Store base anchor for resize-safe positioning
        self.baseAnchorX = baseW - 10
        self.baseAnchorY = 10

        # Convert to canvas coords
        anchorX = offX + int(self.baseAnchorX * scaleX) - marginX
        anchorY = offY + int(self.baseAnchorY * scaleY) + marginY

        # Store origin (canvas space)
        self.originX = anchorX
        self.originY = anchorY

        # --- Build member display (allow multiple) ---
        members = getattr(self, "memberNames", []) or []
        if isinstance(members, str):
            members = [members]
        memberDisplay = "/".join(members) if members else ""

        # --- Pick the displayed lyric string ---
        lines = []

        # koreanLyric stays RAW (it is saved back to JSON, pause markers included); only drawing strips them.
        k = stripForDisplay(getattr(self, "koreanLyric", "") or "").strip()
        r = (getattr(self, "romanization", "") or "").strip()
        e = (getattr(self, "englishTrans", "") or "").strip()

        if k:
            lines.append(("korean", k))
        if r:
            lines.append(("roman", r))
        if e:
            lines.append(("english", e))

        currentY = anchorY

        # 1) Member name line (bold)
        if memberDisplay:
            nameId = self.canvas.create_text(
                anchorX, currentY,
                text=memberDisplay,
                font=self.boldFont,
                fill=self.memberColors[0],
                anchor="ne",
                state="normal"
            )
            self.canvas.addtag_withtag("lyrics", nameId)
            self.textItems.append(nameId)
            self._storeOffset(nameId, anchorX, currentY)

            nameHeight = self._getItemHeight(nameId)
            currentY += nameHeight + lineGapY

        # 2) Add each lyric line (stacked)
        lineHeights = []
        for kind, text in lines:
            if not text:
                continue

            for line in str(text).split("\n"):
                if not line.strip():
                    continue

                # --- KOREAN ---
                if kind == "korean":
                    self._createColorCodedText(
                        anchorX,
                        currentY,
                        line,
                        self.boldFont,          # Korean is always bold
                        self.memberColors,
                        anchor="ne"
                    )
                    lastId = self.textItems[-1]
                    h = self._getItemHeight(lastId)

                # --- ROMANIZATION ---
                elif kind == "roman":
                    tid = self.canvas.create_text(
                        anchorX,
                        currentY,
                        text=straightQuotes(line),
                        font=self.font,         # normal font
                        fill="grey",
                        anchor="ne",
                        state="normal"
                    )
                    self.canvas.addtag_withtag("lyrics", tid)
                    self.textItems.append(tid)
                    self._storeOffset(tid, anchorX, currentY)
                    h = self._getItemHeight(tid)

                # --- ENGLISH ---
                elif kind == "english":
                    # THIS is the key rule:
                    # If language is Korean → English is bold
                    # If language is English → English uses englishFont
                    fontToUse = self.boldFont if self.language in ("Korean", "Japanese") else self.englishFont

                    tid = self.canvas.create_text(
                        anchorX,
                        currentY,
                        text=straightQuotes(line),
                        font=fontToUse,
                        fill=self.memberColors[0],
                        anchor="ne",
                        state="normal"
                    )
                    self.canvas.addtag_withtag("lyrics", tid)
                    self.textItems.append(tid)
                    self._storeOffset(tid, anchorX, currentY)
                    h = self._getItemHeight(tid)

                else:
                    continue

                lineHeights.append(h)
                currentY += h + lineGapY
                
        # Measure lyric height in canvas units
        textHeightCanvas = sum(lineHeights) + lineGapY * max(0, len(lineHeights) - 1)

        # Total height (canvas units) used by normal on-screen checks
        # Include member name line if present
        totalCanvas = textHeightCanvas + padY
        if memberDisplay:
            totalCanvas += nameHeight + lineGapY
        self.totalHeight = totalCanvas

        # Store BASE height for “offscreen” checks (base units)
        self.adLibTextHeightBase = (totalCanvas / scaleY) if scaleY else totalCanvas

        # ---- IMPORTANT: make offsets bottom-anchored instead of top-anchored ----
        # Right now textItemOffsets were stored with dy measured from the block's TOP.
        # Convert them so dy is measured from the block's BOTTOM (i.e., extend upward).
        self.textItemOffsets = [
            (itemId, dx, dy - totalCanvas) for (itemId, dx, dy) in self.textItemOffsets
        ]

        # Animate: bottom -> beyond top
        cushionBase = 20
        startYBase = (getattr(self.parent, "viewHeightBase", None) or baseH) + cushionBase          # bottom starts below screen
        endYBase   = -cushionBase                 # bottom goes above top

        self.animateAdLibPosition(
            startY=startYBase,
            endY=endYBase,
            startChunk=self.startChunk,
            durationChunks=self.adLibDuration
        )
        
        # print(f"Ad-lib animation for {memberDisplay}: {self.animations}")
        
    def setAdLibPosition(self, baseY):
        scaleX = getattr(self.parent, "scaleX", 1.0)
        scaleY = getattr(self.parent, "scaleY", 1.0)
        offX = getattr(self.parent, "viewportOffsetX", 0)
        offY = getattr(self.parent, "viewportOffsetY", 0)

        marginX = self._pxX(10)
        marginY = self._pxY(10)

        baseW = getattr(self.parent, "baseWidth", 1920)
        baseAnchorX = getattr(self, "baseAnchorX", baseW - 10)

        originX = offX + int(baseAnchorX * scaleX) - marginX
        originY = offY + int(baseY * scaleY) + marginY   # baseY is now the BOTTOM

        for itemId, dx, dy in self.textItemOffsets:
            self.canvas.coords(itemId, originX + dx, originY + dy)
            
    def animateAdLibPosition(self, startY, endY, startChunk, durationChunks):
        """
        Animate ad-lib in BASE Y coords: startY -> endY over durationChunks (chunk indices).
        Stores frames in BASE units for resize safety.
        """
        startChunk = int(startChunk)
        durationChunks = max(1, int(durationChunks))

        anim = {
            "startChunk": startChunk,
            "endChunk": startChunk + durationChunks,
            "frames": {}
        }

        # Precompute frames (inclusive)
        for i in range(durationChunks + 1):
            chunk = startChunk + i
            t = i / durationChunks
            baseY = startY + t * (endY - startY)
            anim["frames"][chunk] = baseY

        self.animations.append(anim)

        # Keep animations ordered so getBaseYAt cursor works
        self.animations.sort(key=lambda a: a["startChunk"])
        self._animCursor = 0
        self._heldBaseY = None
    
    def rebuildAdLibAnimation(self):
        # Clear any existing animations
        self.animations = []
        if hasattr(self, "resetAnimCursor"):
            self.resetAnimCursor()

        baseH = getattr(self.parent, "baseHeight", 1080)
        cushionBase = 20

        # Make sure adLibTextHeightBase is available (base units)
        if getattr(self, "adLibTextHeightBase", None) is None:
            scaleY = getattr(self.parent, "scaleY", 1.0) or 1.0
            heightCanvas = getattr(self, "totalHeight", 0)
            self.adLibTextHeightBase = heightCanvas / scaleY

        # Bottom-anchored animation (bottom starts below screen; ends above top)
        startYBase = (getattr(self.parent, "viewHeightBase", None) or baseH) + cushionBase
        endYBase = -cushionBase

        self.adLibStartYBase = startYBase
        self.adLibEndYBase = endYBase

        self.animateAdLibPosition(
            startY=startYBase,
            endY=endYBase,
            startChunk=self.startChunk,
            durationChunks=self.adLibDuration
        )
    
    def updateAdLibForChunk(self, chunkIndex):
        baseY = self.getBaseYAt(chunkIndex)
        if baseY is None:
            self.setVisible(False)
            return

        textHeightBase = getattr(self, "adLibTextHeightBase", 0)  # base-units height
        baseH = getattr(self.parent, "baseHeight", 1080)          # base-units screen height
        cushionBase = 20

        # baseY is the BOTTOM of the adlib block (base units)
        topY = baseY - textHeightBase

        # Offscreen checks (base units)
        if baseY < -cushionBase:                  # bottom passed above top
            self.setVisible(False)
            return
        if topY > baseH + cushionBase:            # top still below bottom (hasn't entered yet)
            self.setVisible(False)
            return

        self.setVisible(True)

        scaleX = getattr(self.parent, "scaleX", 1.0)
        scaleY = getattr(self.parent, "scaleY", 1.0)
        offX = getattr(self.parent, "viewportOffsetX", 0)
        offY = getattr(self.parent, "viewportOffsetY", 0)

        marginX = self._pxX(10)
        marginY = self._pxY(10)

        baseW = getattr(self.parent, "baseWidth", 1920)
        baseAnchorX = getattr(self, "baseAnchorX", baseW - 10)

        originX = offX + int(baseAnchorX * scaleX) - marginX
        originY = offY + int(baseY * scaleY) + marginY  # baseY is bottom

        for itemId, dx, dy in self.textItemOffsets:
            self.canvas.coords(itemId, originX + dx, originY + dy)
    
    def _pxX(self, basePx):
        return max(1, int(basePx * getattr(self.parent, "scaleX", 1.0)))

    def _pxY(self, basePx):
        return max(1, int(basePx * getattr(self.parent, "scaleY", 1.0)))

    def _px(self, basePx):
        s = min(getattr(self.parent, "scaleX", 1.0), getattr(self.parent, "scaleY", 1.0))
        return max(1, int(basePx * s))
    
    def _bboxOfItems(self, itemIds):
        """Return a combined bbox (x1,y1,x2,y2) for a list of canvas items."""
        boxes = []
        for iid in itemIds:
            b = self.canvas.bbox(iid)
            if b:
                boxes.append(b)
        if not boxes:
            return None
        x1 = min(b[0] for b in boxes)
        y1 = min(b[1] for b in boxes)
        x2 = max(b[2] for b in boxes)
        y2 = max(b[3] for b in boxes)
        return (x1, y1, x2, y2)

    def createLyricDisplay(self):
        """Create a visual representation of the lyric box on the canvas."""
        self.originX, self.originY = self._anchorXY()
        x = self.originX
        y = self.originY

        padX = self._pxX(10)
        padY = self._pxY(10)
        
        innerGapY = self._pxY(5)
        textPhotoGapX = self._pxX(20)
        photoOverlapY = self._pxY(10)

        # Reset
        self.totalHeight = 0
        self.textItems = []
        self.textOnlyItems = [] 
        self.textItemOffsets = []
        self.photoItemIds = []
        self._photoRefByItemId = {}
        self.karaokeTokens = []
        self._litCount = None   # fresh items: repaint on the next updateKaraokeForChunk
        self._karaokeSegments = self._karaokeLayout()
        self._plainBase = 0   # offset of the current line in the sung text with markers stripped

        # Start content inside the padded card
        contentX = x + padX
        contentY = y + padY

        # --- Photos column ---
        self.photoY = contentY
        if self.memberPhotos:
            photoHeight = self.memberPhotos[0].height()
            photoWidth = self.memberPhotos[0].width()

            textX = contentX + photoWidth + textPhotoGapX

            for i, photo in enumerate(self.memberPhotos):
                photoId = self.canvas.create_image(
                    contentX, self.photoY,
                    image=photo,
                    anchor="nw",
                    state="normal",
                    tags="lyrics"
                )
                self.photoItemIds.append(photoId)
                self._photoRefByItemId[photoId] = photo

                self.textItems.append(photoId)
                self._storeOffset(photoId, contentX, self.photoY)

                if i < len(self.memberPhotos) - 1 or len(self.memberPhotos) == 1:
                    self.photoY += photoHeight - photoOverlapY
        else:
            textX = contentX

        # --- Member name (top line) ---
        curY = contentY

        if isinstance(self.memberNames, list) and len(self.memberNames) > 1:
            nameIds = []
            nameX = textX
            for i, name in enumerate(self.memberNames):
                partId = self.canvas.create_text(
                    nameX, curY,
                    text=name,
                    font=self.boldFont,
                    fill=self.memberColors[i],
                    anchor="nw",
                    state="normal"
                )
                self.canvas.addtag_withtag("lyrics", partId)
                nameIds.append(partId)
                self.textItems.append(partId)
                self.textOnlyItems.append(partId) 
                self._storeOffset(partId, nameX, curY)

                nameX += self._getItemWidth(partId) + self._pxX(5)

            nameHeight = self._getItemHeight(nameIds[0]) if nameIds else 0
        else:
            singleName = (self.memberNames[0] if self.memberNames else "") if isinstance(self.memberNames, list) else self.memberNames
            nameId = self.canvas.create_text(
                textX, curY,
                text=singleName,
                font=self.boldFont,
                fill="#000000" if self.cycleColors else self.memberColors[0],
                anchor="nw",
                state="normal"
            )
            self.canvas.addtag_withtag("lyrics", nameId)
            self.textItems.append(nameId)
            self.textOnlyItems.append(nameId) 
            self._storeOffset(nameId, textX, curY)
            nameHeight = self._getItemHeight(nameId)

        curY += nameHeight + innerGapY

        # --- Korean/Japanese + Romanization ---
        if self.language in ("Korean", "Japanese"):
            for line in stripForDisplay(self.koreanLyric or "").split("\n"):
                if line.strip():
                    self._createColorCodedText(textX, curY, line, self.boldFont, self.memberColors, karaoke=True)

                    lastId = self.textItems[-1] if self.textItems else None
                    lineHeight = self._getItemHeight(lastId) if lastId else 0
                    curY += lineHeight + innerGapY
                self._plainBase += len(stripAll(line)) + 1

            for line in (self.romanization or "").split("\n"):
                if line.strip():
                    lineId = self.canvas.create_text(
                        textX, curY,
                        text=straightQuotes(line),
                        font=self.font,
                        fill="grey",
                        anchor="nw",
                        state="normal"
                    )
                    self.canvas.addtag_withtag("lyrics", lineId)
                    self.textItems.append(lineId)
                    self.textOnlyItems.append(lineId) 
                    self._storeOffset(lineId, textX, curY)

                    lineHeight = self._getItemHeight(lineId)
                    curY += lineHeight + innerGapY

        # --- English translation (always) ---
        englishIsSung = self.language not in ("Korean", "Japanese")
        if englishIsSung:
            self._plainBase = 0
        for line in (self.englishTrans or "").split("\n"):
            if line.strip():
                fontToUse = self.boldFont if self.language in ("Korean", "Japanese") else self.englishFont
                self._createColorCodedText(textX, curY, line, fontToUse, self.memberColors, karaoke=englishIsSung)

                lastId = self.textItems[-1] if self.textItems else None
                lineHeight = self._getItemHeight(lastId) if lastId else 0
                curY += lineHeight + innerGapY
            if englishIsSung:
                self._plainBase += len(stripAll(line)) + 1

        # ---- Background card (rounded white rect behind everything) ----
        bbox = self._bboxOfItems(self.textOnlyItems)
        if not bbox:
            self.totalHeight = 0
            return
        x1, y1, x2, y2 = bbox

        # Expand bbox by padding so there's a 5px margin around the content
        bgX1 = x1 - padX
        bgY1 = y1 - padY
        bgX2 = x2 + padX
        bgY2 = y2 + padY

        if getattr(self, "cardBgId", None):
            try:
                self.canvas.delete(self.cardBgId)
            except Exception:
                pass
            self.cardBgId = None

        bgId = self.canvas.create_rectangle(
            bgX1, bgY1, bgX2, bgY2,
            fill="white",
            outline="",
            state="normal",
            tags=("lyrics_card_bg",)
        )
        
        self.cardBgId = bgId
        
        # Put background behind everything
        planeId = getattr(self.parent, "lyricsBackgroundId", None)
        if planeId:
            self.canvas.tag_raise(bgId, planeId)   # bg above plane

        # Now lift ALL lyric items (photos + text) above bg
        for iid in self.textItems:
            self.canvas.tag_raise(iid, bgId)

        # IMPORTANT: include bg in movement/visibility/offset bookkeeping
        self.textItems.insert(0, bgId)

        # Total height should include the background card
        self.totalHeight = (bgY2 - bgY1)
          
    def _karaokeOn(self):
        """The app-wide karaoke switch (Lyrics menu / K key). Off draws every lyric as one plain text, with no per-word
        canvas items and no per-frame recolouring - the point of the switch is a lighter app over a music video."""
        return getattr(self.parent, "karaokeEnabled", True)

    def setKaraokeEnabled(self, enabled):
        """Redraw this card for the new switch state (per-word items on, plain text off). Cards with no karaoke timing
        and ad-libs look the same either way, so they are left alone."""
        if self.karaokeTiming is not None and not self.isAdLib:
            self.rebuildForResize()

    def setKaraokeTiming(self, span, timing):
        """Attach a span + word timing and redraw the card with per-word items. The box is built before the timing
        exists (song load), so without this redraw it would show no karaoke until the window was next resized."""
        self.karaokeSpan = span
        changed = timing is not self.karaokeTiming
        self.karaokeTiming = timing
        if timing is not None and changed and not self.isAdLib:
            self.rebuildForResize()

    def _karaokeLayout(self):
        """[(plainStart, plainEnd, unitIndex or None)] over the sung text with every marker stripped (see
        core.line_timing.karaokeUnits: a kana-only word is one unit per syllable, any other word one unit, gaps None).
        Also sets self._karaokeStarts, the start chunk of each unit. None when the lyric has no timing or its pieces do
        not reassemble to the text (then it draws as before)."""
        timing = self.karaokeTiming
        if not timing or self.isAdLib or not self._karaokeOn():
            return None
        sung = self.koreanLyric if self.language in ("Korean", "Japanese") else self.englishTrans
        plain = stripAll(sung or "")
        segments, starts = karaokeUnits(timing)
        if "".join(plain[a:b] for a, b, _ in segments) != plain:
            return None
        self._karaokeStarts = starts
        return segments

    def _measureFont(self, font):
        if font not in self._measureFonts:
            self._measureFonts[font] = tkfont.Font(root=self.canvas, font=font)
        return self._measureFonts[font]

    def _karaokeColor(self, colorIndex, lit):
        """Member colour when lit; the same colour blended toward white when not."""
        color = self.memberColors[min(colorIndex, len(self.memberColors) - 1)]
        if lit:
            return color
        r, g, b = (v // 257 for v in self.canvas.winfo_rgb(color))
        mix = lambda v: int(v + (255 - v) * 0.65)
        return f"#{mix(r):02x}{mix(g):02x}{mix(b):02x}"

    def _createKaraokeText(self, x, y, text, font, colors, anchor):
        """One canvas item per word and per gap of this line (colour still changes at each '|'), so TK4 can recolour
        a word with itemconfig. Each item sits at font.measure(text before it), not at the sum of item widths, so
        kerning cannot drift. Returns False (nothing drawn) when this line cannot be mapped onto the timing."""
        segments = self._karaokeSegments
        if not segments:
            return False
        plain, bars = [], []
        for ch in stripForDisplay(text):
            if ch == "|":
                bars.append(len(plain))
            else:
                plain.append(ch)
        plain = "".join(plain)
        base = self._plainBase
        if not segments or segments[-1][1] < base + len(plain):
            return False

        cuts = {0, len(plain)} | {b for b in bars if 0 < b < len(plain)}
        for a, b, _ in segments:
            for c in (a - base, b - base):
                if 0 < c < len(plain):
                    cuts.add(c)
        cuts = sorted(cuts)
        measure = self._measureFont(font)
        ranks = {}
        colorIndex = 0
        for a, b in zip(cuts, cuts[1:]):
            unitIndex = next((w for sa, sb, w in segments if sa <= base + a < sb), None)
            if self.cycleColors:
                if unitIndex is not None:                  # gaps keep the colour of the word before them
                    colorIndex = ranks.setdefault(unitIndex, len(ranks)) % len(self.memberColors)
            else:
                colorIndex = sum(1 for bar in bars if bar <= a)
            itemX = x + measure.measure(plain[:a])
            textId = self.canvas.create_text(
                itemX, y, text=plain[a:b], font=font,
                fill=self._karaokeColor(colorIndex, True), anchor=anchor, state="normal")
            self.canvas.addtag_withtag("lyrics", textId)
            self.textItems.append(textId)
            self.textOnlyItems.append(textId)
            self._storeOffset(textId, itemX, y)
            self.karaokeTokens.append({"id": textId, "unit": unitIndex, "color": colorIndex})
        return True

    def updateKaraokeForChunk(self, chunk):
        """Light every unit (a word, or a syllable of a kana word) whose start is <= `chunk` and dim the rest. A pure function of the chunk (a seek or an
        exported frame needs no history); while the chunk only moves forward just the newly started words are
        recoloured, usually none per frame. No-op for a card without karaoke tokens."""
        self._lastKaraokeChunk = chunk
        if not self.karaokeTokens or not self.karaokeTiming:
            return
        order = getattr(self, "_karaokeOrder", None)
        if order is None or order[0] is not self._karaokeStarts:
            starts = sorted((start, unit) for unit, start in enumerate(self._karaokeStarts))
            order = self._karaokeOrder = (self._karaokeStarts, [s for s, _ in starts], [u for _, u in starts])
            self._litCount = None
        _, startChunks, wordsByStart = order
        count = bisect.bisect_right(startChunks, chunk)
        previous = self._litCount
        if count == previous:
            return
        self._litCount = count
        if previous is None or count < previous:
            self.paintKaraoke(set(wordsByStart[:count]))
            return
        newlyLit = set(wordsByStart[previous:count])
        for token in self.karaokeTokens:
            if token["unit"] in newlyLit:
                self.canvas.itemconfig(token["id"], fill=self._karaokeColor(token["color"], True))

    def paintKaraoke(self, litUnits=None):
        """Colour every word token lit or dim: `litUnits` = set of word indexes that are lit (None = all lit, today's
        look). Gaps and punctuation (word None) always stay lit."""
        for token in self.karaokeTokens:
            lit = litUnits is None or token["unit"] is None or token["unit"] in litUnits
            self.canvas.itemconfig(token["id"], fill=self._karaokeColor(token["color"], lit))

    def _createColorCodedText(self, x, y, text, font, colors, anchor="nw", karaoke=False):
        """
        Create multi-colored text where color changes at each '|'.
        All positions are stored as RELATIVE offsets from lyric box origin.
        """
        if karaoke and self._createKaraokeText(x, y, text, font, colors, anchor):
            return
        if self.cycleColors:
            self._createCycledText(x, y, stripForDisplay(text).replace("|", ""), font, colors, anchor)
            return
        parts = stripForDisplay(text).split("|")  # Split text at '|' (the invisible pause marker never draws)
        textX = x
        colorIndex = 0  # Start with the first member's color

        for part in parts:
            if not part:
                # Still advance color even if empty segment
                print(f"Color bug with {part}")
                if colorIndex < len(colors) - 1:
                    colorIndex += 1
                continue
            
            textId = self.canvas.create_text(
                textX, y, text=part, font=font, 
                fill=colors[colorIndex], anchor=anchor, state="normal"
            )
            self.canvas.addtag_withtag("lyrics", textId)
            self.textItems.append(textId)
            self.textOnlyItems.append(textId)
            self._storeOffset(textId, textX, y)
            
            textX += self._getItemWidth(textId)  # Move x position for next part
            # Cycle to next color if available
            if colorIndex < len(colors) - 1:
                colorIndex += 1
    
    def _createCycledText(self, x, y, text, font, colors, anchor):
        """Plain (non-karaoke) drawing of an "All" line: one item per word, each in the next member colour. Each item
        sits at font.measure(text before it), like the karaoke items."""
        measure = self._measureFont(font)
        position, word = 0, 0
        for piece in re.split(r"(\s+)", text):
            if piece and not piece.isspace():
                itemX = x + measure.measure(text[:position])
                textId = self.canvas.create_text(itemX, y, text=piece, font=font, fill=colors[word % len(colors)],
                                                 anchor=anchor, state="normal")
                self.canvas.addtag_withtag("lyrics", textId)
                self.textItems.append(textId)
                self.textOnlyItems.append(textId)
                self._storeOffset(textId, itemX, y)
                word += 1
            position += len(piece)

    def _getItemHeight(self, itemId):
        """Calculate the height of a canvas item."""
        bbox = self.canvas.bbox(itemId)
        if bbox:
            return bbox[3] - bbox[1]  # Height = bottom - top
        return 0
    
    def _getItemWidth(self, itemId):
        """Calculate the width of a canvas item."""
        bbox = self.canvas.bbox(itemId)
        return (bbox[2] - bbox[0]) if bbox else 0
    
    def setPosition(self, baseY):
        scaleY = getattr(self.parent, "scaleY", 1.0) or 1.0
        offY = getattr(self.parent, "viewportOffsetY", 0)

        anchorX, _ = self._anchorXY()  # recompute after resize
        newOriginX = anchorX
        newOriginY = offY + (baseY * scaleY)

        # delta in canvas pixels
        lastX = getattr(self, "_lastOriginX", None)
        lastY = getattr(self, "_lastOriginY", None)
        dxMove = 0 if lastX is None else (newOriginX - lastX)
        dyMove = 0 if lastY is None else (newOriginY - lastY)

        self.originX = newOriginX
        self.originY = newOriginY

        # move text/images via offsets
        for itemId, dx, dy in self.textItemOffsets:
            self.canvas.coords(itemId, self.originX + dx, self.originY + dy)

        # move the card polygon by delta
        if getattr(self, "cardBgId", None):
            self.canvas.move(self.cardBgId, dxMove, dyMove)
            
        self._fitBackgroundToText()

        self._lastOriginX = newOriginX
        self._lastOriginY = newOriginY
         
    def show(self):
        """Make the lyric box visible on the canvas (idempotent)."""
        # Actually show
        for item in self.textItems:
            self.canvas.itemconfig(item, state="normal")

        self.isVisible = True

        # Defer layering: mark dirty, let parent do it once
        if hasattr(self.parent, "lyricsLayerDirty"):
            self.parent.lyricsLayerDirty = True
            
    def hide(self):
        """Hide the lyric box from the canvas (idempotent)."""
        for item in self.textItems:
            self.canvas.itemconfig(item, state="hidden")

        self.isVisible = False
    
    def getBaseYAt(self, chunkIndex):
        """
        Returns baseY if the lyric should be drawn at chunkIndex, else None.
        Contract: animate for a segment, then hold last endY until next segment.
        """
        anims = self.animations
        if not anims:
            return None

        # advance cursor while next animation has started
        while self._animCursor + 1 < len(anims) and anims[self._animCursor + 1]["startChunk"] <= chunkIndex:
            self._animCursor += 1

        anim = anims[self._animCursor]
        frames = anim["frames"]

        if chunkIndex in frames:
            self._heldBaseY = frames[chunkIndex]
            return self._heldBaseY

        # hold at last known value for this anim (usually endChunk frame)
        endChunk = anim["endChunk"]

        if endChunk in frames and chunkIndex > endChunk:
            self._heldBaseY = frames[endChunk]
            return self._heldBaseY

        return self._heldBaseY 
    
    def _fitBackgroundToText(self):
        if not getattr(self, "cardBgId", None):
            return
        if not self.textOnlyItems:
            return

        bbox = self._bboxOfItems(self.textOnlyItems)
        if not bbox:
            return
        x1, y1, x2, y2 = bbox

        padX = self._pxX(10)
        padY = self._pxY(10)

        self.canvas.coords(
            self.cardBgId,
            x1 - padX, y1 - padY,
            x2 + padX, y2 + padY
        )
                    
    def animatePosition(self, startY, endY, startChunk, endChunk):
        """Precompute animation frames and store them per chunkIndex for smoother playback."""
        duration = endChunk - startChunk
        # Should never happen but just so it doesn't crash
        if duration <= 0:
            print(f"Duration for lyric from {startChunk} to {endChunk} is negative: {duration} ms")
            duration = 1
        
        anim = {
            "startChunk": startChunk,
            "endChunk": endChunk,
            "frames": {}
        }
        # Precompute baseY per chunk (inclusive)
        for chunk in range(startChunk, endChunk + 1):
            progress = (chunk - startChunk) / duration
            baseY = startY + progress * (endY - startY)
            anim["frames"][chunk] = baseY
            
        self.animations.append(anim)

        # Keep animations in chronological order so getBaseYAt's cursor is valid
        self.animations.sort(key=lambda a: a["startChunk"])
    
    def rebuildForResize(self):
        # preserve visibility
        wasVisible = self.isVisible

        # delete old canvas items
        for item in getattr(self, "textItems", []):
            try:
                self.canvas.delete(item)
            except Exception:
                pass

        self.textItems = []
        self.textItemOffsets = []
        self.photoItemIds = []
        self._photoRefByItemId = {}
        self.textOnlyItems = []
        self._lastOriginX = None
        self._lastOriginY = None
         
        self.cardBgId = None
        
        self.totalHeight = 0
        self.photoY = 0
        
        self.recalculateFontSize(baseFontPx=self.baseFontSizePx)

        # reload photos at new scale (loadMemberPhotos uses parent.scaleX/scaleY)
        self.memberPhotos = self.resizeMemberImages(self.circleImages)

        # recreate UI items
        if self.isAdLib:
            self.createAdLibDisplay()
        else:
            self.createLyricDisplay()  
        
        # fresh items are all lit: repaint the karaoke state now rather than on the next frame (a resize while paused
        # would otherwise show every word lit until playback moves)
        if self.karaokeTokens and self._lastKaraokeChunk is not None:
            self.updateKaraokeForChunk(self._lastKaraokeChunk)

        # restore visibility
        # print(f"WAS {self.memberNames} visibile? {wasVisible}")
        if wasVisible:
            self.show()
        else:
            self.hide()  
            
    def destroy(self):
        """Permanently remove this lyric box from the canvas (idempotent)."""
        # Delete any canvas items we created
        for item in getattr(self, "textItems", []):
            try:
                self.canvas.delete(item)
            except Exception:
                pass

        # Clear refs so nothing holds old images/items
        self.textItems = []
        self.textItemOffsets = []
        self.photoItemIds = []
        self._photoRefByItemId = {}
        self.isVisible = False
    