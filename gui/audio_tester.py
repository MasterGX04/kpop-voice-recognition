import os, traceback, hashlib, sys, math
from gui.platform_utils import MOD_KEY, MOD_NAME, REDO_SEQUENCES
from gui.thumbnail_functions import ThumbnailManager
import time
import numpy as np
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk, messagebox
from gui.platform_utils import askInteger
import cv2
import threading
from gui.lyrics_editor import LyricsEditor
from pydub import AudioSegment
from gui.TrackItem import TrackItem
from collections import defaultdict, Counter
import pygame
from gui.VideoTrack import VideoTrackItem
from gui.navigation_arrows import NavigationArrows
import json, copy
import codecs
from gui.lyrics_box import LyricBox
from gui.zoom_functions import ZoomManager, ProgressBarHandle
from core.util_functions import (
    ensureReadableOnBackground, getCached720pVideo, ModalGuard,
    ensureAudioForPlayback, CHUNK_DURATION_MS, findLabelIndexBySpan,
)
from gui.label_overlay import LabelOverlayController
from gui.label_lanes import LabelLaneRenderer
from gui.lyric_tooltip import LyricTooltip
from gui.lyric_chooser import LyricChooser
from gui.lyrics_box import LYRIC_LEAD_CHUNKS
from core.label_lyric_link import buildLabelLyricIndex, lyricPreview, orphanedByRemoving, INFERRED, COVERED
from gui.label_delete_dialog import askDeleteLabel, DELETE_BOTH
from gui.cut_clip_manager import CutClipManager
from gui.history_manager import HistoryManager
from gui.add_labels_menu import AddLabelsMenu
from gui.line_distribution_panel import LineDistributionPanel
from core import song_stats
from core.playback_clock import PlaybackClock

def resourcePath(*parts: str) -> str:
    # When packaged (PyInstaller), sys._MEIPASS points to the temp extracted dir
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(base, *parts)

def getOrCreateMenubar(root: tk.Tk) -> tk.Menu:
        """
        Returns the existing menubar if root already has one, otherwise creates it.
        """
        existing = root.cget("menu")
        if existing:
            try:
                return root.nametowidget(existing)
            except Exception:
                pass

        menubar = tk.Menu(root)
        root.config(menu=menubar)
        return menubar

def normalizeLabel(label):
            # supports [member, start, end] or [member, start, end, isBacking, isAdLib]
            member, start, end = label[0], int(label[1]), int(label[2])
            isBacking = bool(label[3]) if len(label) > 3 else False
            isAdLib  = bool(label[4]) if len(label) > 4 else False
            if end < start:
                start, end = end, start  # or raise, depending on your UI constraints
            return [member, start, end, isBacking, isAdLib]

def labelKey(label):
    # identity key (your compromise rule)
    labelKey = (label[0], int(label[1]))

    return  labelKey # (member, start)\
        
def dedupeLabelsByKey(labels):
        # overwrite strategy: last one wins (or choose max end, your call)
        byKey = {}
        for lbl in labels:
            nl = normalizeLabel(lbl)
            k = labelKey(nl)
            if k not in byKey or nl[2] > byKey[k][2]:
                byKey[k] = nl
        out = list(byKey.values())
        out.sort(key=lambda l: (l[1], l[2], l[0]))
        return out
    
def getVideoDurationMs(videoPath: str) -> int:
    cap = cv2.VideoCapture(videoPath)
    if not cap.isOpened():
        return None

    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()

    if fps <= 0 or frames <= 0:
        return None

    return int((frames / fps) * 1000)

def isMatchingMusicVideoMs(videoMs: int, audioMs: int, toleranceMs=750) -> bool:
    return abs(videoMs - audioMs) <= toleranceMs

class VoiceDetectionApp:
    def __init__(
            self, *, root, members, modelPath, 
            images, testSongPath, vocalsOnlyPath, vocalsLeadPath, 
            vocalsBackingPath, videoPath, selectedGroup, songDir
        ):
        self.root = root
        
        self.initChunkIndexInTitle(self.root)
        self.members = members
        self.images = images
        
        self.allMembers = list(members)
        self.allImages = dict(images)
        self.visibleMemberNames = set(m["name"] for m in members)

        self.playbackThread = None
        self.labels = []
        self.selectedMarker = None
        self.songName = os.path.splitext(os.path.basename(testSongPath))[0]
        self.bannedNames = ["Gang Vocal", "Cut"]
        self.uiHidden = False
        self.isExportingVideo = False
        self.exportStopEvent = threading.Event()
        self.root.bind_all("<Escape>", self._onCancelExport) 
        self.songDir = songDir
        self.originalSongPath = testSongPath
        
        # names for leading and backing vocal files
        cachedMix, _ = ensureAudioForPlayback(testSongPath)
        cachedVocals, _ = ensureAudioForPlayback(vocalsOnlyPath)
        self._buildActiveLyricIds = []
        self.lyricsLayerDirty = False
        self.lyricsSuppressed = False
        self.karaokeEnabled = True   # Lyrics > Karaoke Highlight / K; read by every LyricBox
        self.slotHeightBase = 0

        self.testSongPath = cachedMix
        self.vocalsOnlyPath = cachedVocals
        self.vocalsLeadPath = vocalsLeadPath
        self.vocalsBackingPath = vocalsBackingPath
            
        self.selectedGroup = selectedGroup
        # Which audio file pyame should currently play
        self.currentAudioPath = self.testSongPath
        self.audioMode = "mix" # Or vocals
        self.leadEnabled = True      # default: lead on
        self.backEnabled = False     # default: backing off
        self.panMode = "split"

        self.baseWidth = 1920
        self.baseHeight = 1080
        
        self.scaleX = 1.0
        self.scaleY = 1.0
        
        self.viewportOffsetX = 0
        self.viewportOffsetY = 0
        
        if os.path.exists(self.testSongPath):
            self.audio = AudioSegment.from_file(self.testSongPath)
        else:
            print("Test song path does not exist:", self.testSongPath)
        self.chunk_duration = CHUNK_DURATION_MS
        self.totalDurationMs = len(self.audio)
        self.chunks = [self.audio[i:i + self.chunk_duration] for i in range(0, len(self.audio), int(self.chunk_duration))]
        self.detectionResults = []
        self.currentChunkIndex = 0  # Track current playback position
        self.clock = PlaybackClock()
        self.previousX = 0
        self.isProcessed = False
        self.isManualUpdate = False
        self.skipNextAutoUpdate = False
        self.labelMarkers = {}
        self.lyrics = {}
        pygame.mixer.init()
        
        self.currentVolume = 0.8 
        pygame.mixer.music.set_volume(self.currentVolume)
            
        self.startPoints = []
        self.endPoints = []            
            
        self.startPointMarkers = {}
        self.openStartChunk = None
        self.endPointMarkers = {}
        self.markerIdToLabelKey = {}  # canvas markerId -> (member, startChunk, endChunk) or None if unsaved/stray
        self._keybindDisableDepth = 0  # nesting depth for disableRootKeybinds/enableRootKeybinds
        self._resizeAfterId = None  # debounce timer for onCanvasResize
        self._pendingResizeEvent = None
        self._menuBusyActive = False  # whether a menubar dropdown "browsing session" currently holds videoTrackItem busy
        self._menuCloseAfterId = None  # debounce timer for _pauseVideoWhileMenuOpen's onUnmap
        
        self.canvasFrame = tk.Frame(root, bd=0, highlightthickness=0, relief="flat")
        self.canvasFrame.pack(fill="both", expand=True)

        self.canvas = tk.Canvas(
            self.canvasFrame,
            bg="white",
            highlightthickness=0,  
            bd=0,
            relief="flat"
        )
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self.onCanvasResize)
        
        self.memberImages = {}
        self.slotMap = {}
        self.memberImageIds = {}
        self.progressBarWidth = int(1280 * 0.75)
        self.testOrVideo = "Video"

        self.timeDisplayVar = tk.StringVar(value="00:00:000") # Display time iin MM:SS:milliseconds
        self.zoomManager = ZoomManager(self.canvas, self, None, self.totalDurationMs, self.chunk_duration, pygame)
        self.progressBarCanvas = tk.Canvas(self.canvas, width=self.progressBarWidth, height=20, bg="black")
        self.progressBarCanvas.place(relx=0.5, rely=0.9, anchor="center")
        self.navigationArrows = NavigationArrows(self.canvas, self, self.progressBarCanvas)
        
        self.initStatusMessage()
        self.currentSectionIndex = 0
        self.progressBarCanvas.place(relx=0.5, rely=0.9, anchor="center") # creates horizontal scale widget
        
        self.zoomManager.progressBar = self.progressBarCanvas
        self.zoomManager.enableScrollZoom(self.root)   # otherwise wheel zoom only starts after a menu open/close
        self.lineDistPanel = LineDistributionPanel(self, parent=self.canvas)
        self.lineDistPanel.hide()
        
        self.timeDisplayLabel = tk.Label(self.canvas, textvariable=self.timeDisplayVar, bg="black", fg="white", font=("Arial", 12))
        self.timeDisplayLabel.place(relx=0.5, rely=0.95, anchor="center")
        
        self.progressBarCanvas.bind("<ButtonPress-1>", self.onProgressBarClick)
        self.progressBarCanvas.bind("<B1-Motion>", self.onDragHandle)    
        self.progressBarCanvas.bind("<ButtonRelease-1>", self.onProgressBarRelease)
        
        self.progressBarHandle = ProgressBarHandle(self.progressBarCanvas, self, self.progressBarWidth, self.chunk_duration)
        self.includeBacking = True

        def get720pVideo(videoPath):
            try:
                return getCached720pVideo(videoPath)
            except Exception as e:
                messagebox.showerror(f"Error processing video for 720p cache: {e}", parent=self.root)
                return None
        
        # Initialize VideoTrack
        safeVideoPath = None
        isMusicVideo = False
        # 1) User-provided video takes priority
        if videoPath and os.path.exists(videoPath):
            self.videoPath = videoPath
            safeVideoPath = get720pVideo(videoPath)
        
        # 2) Song-named fallback
        if not safeVideoPath:
            candidate = os.path.join(self.songDir, f"{self.songName}.mp4")
            if os.path.exists(candidate):
                safeVideoPath = get720pVideo(candidate)
                self.videoPath = candidate

        # 3) Final fallback
        if not safeVideoPath:
            print("No valid video found, using default looping background.")
            safeVideoPath = resourcePath("looping_background.mp4")
            self.videoPath = safeVideoPath
            isMusicVideo = False
        else:
            videoMs = getVideoDurationMs(safeVideoPath)
            audioMs = self.totalDurationMs  # <-- from len(self.audio)

            if videoMs is None:
                print("Could not read video duration, treating as background.")
                isMusicVideo = False
            else:
                isMusicVideo = isMatchingMusicVideoMs(videoMs, audioMs)

                if not isMusicVideo:
                    print(
                        f"Video/audio length mismatch "
                        f"(video={videoMs}ms, audio={audioMs}ms). "
                        f"Using looping background behavior."
                    )
                    
        print(f"Original videoPath: {self.videoPath}")

        self.videoTrackItem = VideoTrackItem(
            self.canvas,
            self,
            safeVideoPath,
            scale=100,
            scaleX=self.scaleX,
            baseHeight=720,
            isMusicVideo=isMusicVideo
        )
        # Voice detection results
        memberList = [member['name'] for member in members] + ['Gang Vocal']
        # print(f"Member list: {memberList}")
        if os.path.exists(modelPath):
            os.makedirs("./predictions", exist_ok=True)
            try:
                from ml.model_predictor import predict_song_selective
                model2Path = f"./models/{self.selectedGroup}_muq_head_phase2.pt"
                labels = predict_song_selective(
                    group_name=self.selectedGroup, 
                    song_name=self.songName, 
                    encoder_path="OpenMuQ/MuQ-large-msd-iter",
                    head1_path=modelPath,
                    head2_path=model2Path,
                    member_names=memberList
                )
                labels40 = labels["labels_40ms"]
            except Exception as e:
                print("❌ Error while running predict_40ms:")
                print(f"   {e}")                  # short message
                traceback.print_exc()             # full stack trace
                labels40 = []                     # fallback so UI does not crash
        else:
            labels40 = []

        self.voiceDetectionResults = labels40
        print("Detection results:", labels40[280:460])
        
        self.labelOverlay = LabelOverlayController(
            root=self.root,
            canvas=self.canvas,
            getLabelsFn=self.getLabels,
            members=self.members
        )
            
        self.labels = self.loadSavedLabels() # Store labels (member, start, end)
        if self.labels == [] and len(labels40) > 0:
            self.labels = self.createLabelsFromPredictions(labels40)

        self.root.after_idle(self.startLayout)
            
        self.labelLaneRenderer = LabelLaneRenderer(
            canvas=self.canvas,
            zoomManager=self.zoomManager,
            progressBarCanvas=self.progressBarCanvas,
            getLabelsFn=lambda: self.labels,
            getMemberColorFn=self.getMemberColor,  # you already have this
            maxLanes=6
        )
        self.hoveredLaneBar = None   # the label bar under the pointer, {"member","start","end",...}; None when off the bars
        self.laneTooltip = LyricTooltip(self.root)
        self.labelLaneRenderer.setBarHandlers(
            enter=self.onLaneBarEnter, move=self.onLaneBarMove, leave=self.onLaneBarLeave,
            doubleClick=self.onLaneBarDoubleClick, redraw=self._onLaneRedraw)
        self.clipManager = CutClipManager(self.chunk_duration, jumpCallback=self.jumpToMs)
        self.clipManager.rebuild(self.labels, len(self.chunks))
        self.lyricsEditor = LyricsEditor(self)
        self.lastChunkSeen = -1
        self.root.after(100, self.drawTimeMarkers)
        
        self.startEvents = {}
        self.activeLyricIds = set()
        def handleLyrics():
            if not self.canvas.winfo_exists():
                return  # window was closed before this queued step ran
            self.loadLyricsFromFile()
            self.rebuildLyricsAnimations()

        self.root.after(50, handleLyrics)
        
        if len(self.voiceDetectionResults) > 0:
            self.evaluateVoiceDetectionAccuracy()
        
        # undo/redo stack for convenience
        self.history_manager = HistoryManager(
            apply_callback=self.applyLabelsState,
            get_file_path_callback=self._getHistoryFilePath,
            max_history=50, # Change this limit if you want more/less history
            get_lyrics_callback=lambda: self.lyricsEditor.snapshotEntries()
        )
        
        self.lastKeyPressTime = 0
        self.enableRootKeybinds()
        self.canvas.focus_set() 
        self.cropVideoVar = tk.BooleanVar(value=False)
        self.karaokeVar = tk.BooleanVar(value=self.karaokeEnabled)
        self.setupMenubar(self.root)
        
        # Dragging state
        self.selectedLabel = None
        self.isDraggingMarker = False
        self.isPendingDrag = False
        self.pendingDrag = False
        self.dragStartXY = None
        self.dragThreshold = 4 # px
        
        self.dragStartLabels = None # Snapshot before drag starts
        
        # Splitting labels into two parts status
        self.splitGapActive = False
        self.splitGapStartChunk = None
        
        # Temporary marker shown when setting the start of a gap-split
        self.splitGapMarkerId = None
        
        self.root.protocol("WM_DELETE_WINDOW", self.onClose)
        
        self.root.bind("<Control-h>", self.toggleUIElements)
        self.root.bind("<Control-s>", self.resetLabels)
        self.root.bind(f"<{MOD_KEY}-Shift-B>", self.changeMode)
        self.root.bind(f"<{MOD_KEY}-b>", lambda e: self.cropVideoVar.set(
            not self.cropVideoVar.get()
        ) or self.toggleVideoCrop())
        
        # self.root.after(75, self.enforceCanvasLayering)
        self.thumbnailManager = ThumbnailManager(self, menubar=self.menubar)
        
        self.loadVocalPresence()
    # end init

    # Read-only views of self.clock for the many existing readers.
    @property
    def playbackOffset(self):
        return self.clock.offsetMs

    @property
    def isPaused(self):
        return self.clock.isPaused

    # Only VideoTrackItem's export path still writes this (see PLAYBACK_CLOCK_PLAN.md).
    @isPaused.setter
    def isPaused(self, value):
        self.clock._paused = value

    @property
    def isPlaying(self):
        return self.clock.isPlaying

    def onClose(self):
        """Cleanly stop audio/video playback when this window is closed."""
        self.clock.stop()
        self.isManualUpdate = True
        ModalGuard.close("voice_app")
        if self.isExportingVideo:
            self._onCancelExport()  # Ensure export is stopped if window is closed during export
        
        # Stop music if it's playing
        try:
            if pygame.mixer.get_init():
                # pygame 2.x has unload(); this is what actually releases the file handle
                try:
                    pygame.mixer.music.unload()
                except Exception:
                    # unload may not exist on very old pygame
                    pass

                # Quit mixer to be extra sure no handle remains
                try:
                    pygame.mixer.quit()
                except Exception:
                    pass
        except Exception as e:
            print("Error stopping/closing mixer on close:", e)

        # Stop video if present
        if hasattr(self, "videoTrackItem") and self.videoTrackItem:
            try:
                self.videoTrackItem.pause()
                self.videoTrackItem.stop()
            except Exception as e:
                print("Error stopping video on close:", e)
        
        # Destroy just this window (the UI window), not the whole app
        ModalGuard.close("lyrics_menu")
        ModalGuard.close("labels_menu")
        self.root.destroy()
    
    def loadVocalPresence(self):
        """
        Loads precomputed 40ms vocal presence JSON and stores it in:
            self.vocalPresence  (np.ndarray, dtype=bool)

        Uses:
            ./training_data/{group}/{songName}_vocals_40ms_activity.json
        """
        if not hasattr(self, "selectedGroup") or not hasattr(self, "songName"):
            print("[VocalPresence] Missing selectedGroup or songName.")
            self.vocalPresence = None
            return

        jsonPath = os.path.join(
            ".",
            "training_data",
            self.selectedGroup,
            f"{self.songName}_vocals_40ms_activity.json"
        )

        if not os.path.isfile(jsonPath):
            print(f"[VocalPresence] JSON not found: {os.path.abspath(jsonPath)}")
            self.vocalPresence = None
            return

        try:
            with open(jsonPath, "r", encoding="utf-8") as f:
                data = json.load(f)

            if "isSilence" not in data:
                print("[VocalPresence] 'isSilence' not found in JSON.")
                self.vocalPresence = None
                return

            # Convert to boolean numpy array
            self.vocalPresence = np.array(data["isSilence"], dtype=bool)

            print(f"[VocalPresence] Loaded {len(self.vocalPresence)} chunks.")

        except Exception as e:
            print(f"[VocalPresence] Failed to load JSON: {e}")
            self.vocalPresence = None
    
    def initStatusMessage(self):
        self._statusVisible = False
        self.statusMessageId = self.canvas.create_text(
            10, self.canvas.winfo_height() - 20,
            anchor="sw",
            text="",
            fill="#cccccc",
            font=("Helvetica", 12),
            state="hidden"
        )
        self._statusClearJob = None

        # keep it pinned on resize
        def _reposition(_=None):
            h = self.canvas.winfo_height()
            if h <= 2:
                return
            self.canvas.coords(self.statusMessageId, 10, h - 10)

        self.canvas.bind("<Configure>", _reposition, add="+")
        self.root.after(0, _reposition)
        
    def showStatus(self, message, level="info", timeout=2000):
        """
        Show a non-intrusive status message on the canvas.
        level: info | warn | error
        """
        color = {
            "info": "#cfd8dc",
            "warn": "#ffcc80",
            "error": "#ef9a9a"
        }.get(level, "#cfd8dc")
        
        self._statusVisible = True

        self.canvas.itemconfig(
            self.statusMessageId,
            text=message,
            fill=color,
            state="normal"
        )

        # cancel previous clear
        if self._statusClearJob:
            try:
                self.root.after_cancel(self._statusClearJob)
            except Exception:
                pass

        # auto-clear
        self._statusClearJob = self.root.after(timeout, self._clearStatus)

    def _clearStatus(self):
        self._statusVisible = False
        self.canvas.itemconfig(self.statusMessageId, state="hidden")
        self._statusClearJob = None
    
    def resetLabels(self, event):
        self.labels = []
        self.selectedLabel = None
        self.startPoints = []
        self.endPoints = []
        self.startPointMarkers = {}
        self.endPointMarkers = {}
        self.labels = self.loadSavedLabels()
        self.onLabelsChanged()
        for trackItem in self.memberImages.values():
            if trackItem:
                trackItem.initializeTimeline(includeBacking=self.includeBacking)
        
        self.initializePositions()
    
    def _getHistoryFilePath(self):
        fileNameWithoutExtension = self.songName
        return f"./saved_labels/{self.selectedGroup}/{fileNameWithoutExtension}_history.json"
    
    def toggleVideoCrop(self):
        enabled = self.cropVideoVar.get()
        if hasattr(self, "videoTrackItem"):
            self.videoTrackItem.toggleCrop(enabled)
          
    def setPredictedPointsFromMask(self, binaryMask, minSingingLength=3):
        """
        Use a binaryMask (0=silence, 1=singing) to populate self.labels, self.startPoints, and self.endPoints.
        """
        inSegment = False
        start = None
        
        for i, val in enumerate(binaryMask):
            if val == 1:
                if not inSegment:
                    # Only start a new segment if not already inside one
                    if not self.endPoints or i > self.endPoints[-1]:
                        inSegment = True
                        start = i
            else:
                if inSegment:
                    # Only end a segment if inside one
                    end = i - 1
                    if start is not None and end >= start:
                        segmentLength = end - start + 1
                        if segmentLength >= minSingingLength:
                            self.startPoints.append(start)
                            self.endPoints.append(end)
                    inSegment = False
                    start = None

        # Handle case where last segment reaches the very end
        if inSegment and start is not None:
            end = len(binaryMask) - 1
            if end >= start:
                segmentLength = end - start + 1
                if segmentLength >= minSingingLength:
                    self.startPoints.append(start)
                    self.endPoints.append(end)

        self.updateLabelMarkersDict()
        self.drawTimeMarkers()
        self.canvas.update()
        self.root.update_idletasks()   
        
    def setUIHidden(self, hidden: bool):
        """
        Explicitly set UI visibility state.
        hidden=True  -> UI hidden
        hidden=False -> UI visible
        """
        self.uiHidden = hidden
        newState = "hidden" if hidden else "normal"
        
        if hidden: 
            self.setPanelVisibility(not hidden)
            
        # --- Navigation arrows ---
        self.navigationArrows.updateArrows(self.progressBarCanvas)
        for arrow in self.navigationArrows.arrows.values():
            self.canvas.itemconfig(arrow, state=newState)

        # --- Progress bar handle ---
        self.canvas.itemconfig(self.progressBarHandle.handle, state=newState)

        # --- Progress bar canvas ---
        if hidden:
            self.progressBarCanvas.place_forget()
        else:
            self.progressBarCanvas.place(relx=0.5, rely=0.9, anchor="center")

        # --- Label lane renderer ---
        if hidden:
            self.labelLaneRenderer.hide()
        else:
            self.labelLaneRenderer.show()
        
        self.labelLaneRenderer.drawSection(
            self.currentSectionIndex,
            self.progressBarWidth
        )

        # --- Time markers ---
        self.canvas.itemconfig("time_marker", state=newState)

        # --- Time display label ---
        if hidden:
            self.timeDisplayLabel.place_forget()
        else:
            self.timeDisplayLabel.place(relx=0.5, rely=0.95, anchor="center")

        # --- Zoom UI ---
        self.zoomManager.setVisibility(hidden)

        # --- Label markers ---
        if hidden:
            self.clearAllMarkers()
        else:
            self.updateLabelMarkersDict()
            
        # --- Status message ---
        self.canvas.itemconfig(
            self.statusMessageId,
            state="normal" if self._statusVisible else "hidden"
        )
    
    def toggleUIElements(self, event=None):
        self.setUIHidden(not self.uiHidden)
    
    def startLayout(self):
        if not self.canvas.winfo_exists():
            return  # window was closed before this queued step ran
        if not self.memberImages:
            self.initializeMemberImages()
         # If labels exist, immediately filter/rebuild after base layout is valid
        if self.labels:
            self.refreshVisibleMembersFromLabels()
        
        self.initializePositions()
        self.slotHeightPx = int(round(self.slotHeightBase * self.scaleY))
        for t in self.memberImages.values():
            t.rescalePositionTimeline(self.scaleY)
        self.updateElementPositions()
        self.lineDistPanel.update()

        # Establish self.lyricsBackgroundId/self.targetLyricsX here (not only inside the
        # 120ms-debounced _applyCanvasResize()) - handleLyrics() loads lyrics via a flat 50ms
        # after() timer, which otherwise wins the race against the resize debounce every time
        # and crashes in LyricBox._baseAnchor() with "no attribute 'targetLyricsX'". This is
        # idempotent (addBackgroundImage() deletes any previous rectangle first) so the later,
        # accurately-sized call from _applyCanvasResize() still happens and just recomputes it.
        self.addBackgroundImage()

        self.enforceCanvasLayering()
    
    def startExportVideo(self, event=None):
        print("Video record function called!")
        if self.isExportingVideo:
            return
        
        if self.thumbnailManager.thumbnailMode:
            self.thumbnailManager.exitThumbnailMode()
        
        videoPath = self.videoPath

        originalAudioPath = self.originalSongPath
        
        savedChunk = int(self.currentChunkIndex)
        savedSection = int(self.currentSectionIndex)
        savedUIHidden = bool(self.uiHidden)
        
        self.isExportingVideo = True
        
        def _logExportError(msg: str):
            os.makedirs("./logs", exist_ok=True)
            with open("./logs/export_debug.log", "a", encoding="utf-8") as f:
                f.write(f"\n--- {time.strftime('%Y-%m-%d %H:%M:%S')} ---\n")
                f.write(msg + "\n")
                
        try:
            # If you want UI hidden during export, do it deterministically:
            self.setUIHidden(True)

            # IMPORTANT: ensure export starts from current chunk
            # (processVideoAndSave will use self.currentChunkIndex after the change above)
            self.videoTrackItem.processVideoAndSave(
                songName=self.songName,
                originalAudioPath=originalAudioPath,
                originalVideoPath=videoPath,
                fpsCap=(0 if self.videoTrackItem.isMusicVideo else 24),
            )
        except Exception:
            tb = traceback.format_exc()
            _logExportError(tb)
            messagebox.showerror(
                "Export Error",
                "Export crashed. Full traceback saved to ./logs/export_debug.log",
                parent=self.root
            )
            
        finally:
            self.isExportingVideo = False

            # restore UI + position exactly
            self.setUIHidden(savedUIHidden)
            self.currentSectionIndex = savedSection
            self.seekToChunk(savedChunk)
     
    def _onCancelExport(self, event=None):
        if getattr(self, "isExportingVideo", False):
            print("🛑 Export cancel requested...")
            self.exportStopEvent.set()
            self.setUIHidden(False)
        
    def _finishExportVideo(self):
        self.isExportingVideo = False
        self.exportStopEvent.clear()
        self.activeLyricIds.clear()
        self.enableRootKeybinds()
        self.toggleUIElements()
        
    def getActiveMemberNames(self):
        activeNames = set()

        for label in self.labels:
            if len(label) < 3:
                continue

            memberName = label[0]
            startChunk = int(label[1])
            endChunk = int(label[2])

            if memberName in self.bannedNames:
                continue

            if endChunk >= startChunk:
                activeNames.add(memberName)

        return activeNames
    
    def rebuildVisibleMemberLayout(self):
        visibleNamesInOrder = [
            m["name"] for m in self.allMembers
            if m["name"] in self.memberImages
        ]

        self.slotMap = {}

        if not visibleNamesInOrder:
            self.layoutStartSlot = 0
            return

        # Dense internal slots for swap logic
        self.layoutStartSlot = self.getLayoutStartSlot(len(visibleNamesInOrder))
        self.slotBaseYs = self.buildSlotBaseYs(len(visibleNamesInOrder), self.slotHeightBase)

        for denseSlot, memberName in enumerate(visibleNamesInOrder):
            self.slotMap[memberName] = denseSlot

            trackItem = self.memberImages[memberName]
            trackItem.currentSlotIndex = denseSlot

            y = self.slotBaseYs[denseSlot]
            self.canvas.coords(trackItem.imageId, 0, y)

            if hasattr(trackItem, "progressBarCanvasImage") and trackItem.progressBarCanvasImage:
                self.canvas.coords(trackItem.progressBarCanvasImage, 0, trackItem.getProgressBarY())

            if len(trackItem.positionTimeline) != len(self.chunks):
                trackItem.positionTimeline = [None] * len(self.chunks)

            if len(trackItem.timeline) != len(self.chunks):
                trackItem.timeline = [0.0] * len(self.chunks)

        self.initializePositions()
        # initializePositions() (re)seeds positionTimeline/basePositionTimeline
        # in BASE (unscaled 1920x1080-ish) space via slotBaseYs/slotHeightBase.
        # Without converting to screen space here (same as startLayout() and
        # _applyCanvasResize() do), updateElementPositions() below places each
        # portrait - already resized down to the actual window scale - at its
        # full base-space Y coordinate, leaving a gap between members equal to
        # however much smaller the current window is than the 1920x1080 base.
        self.slotHeightPx = int(round(self.slotHeightBase * self.scaleY))
        for t in self.memberImages.values():
            t.rescalePositionTimeline(self.scaleY)
        self.updateElementPositions()

    def refreshVisibleMembersFromLabels(self):
        """
        Keep memberImages in sync with who currently has labels in this song.

        When the visible set actually changes (a member's first label was
        just added, e.g. via the Add Labels menu, or their last one was
        removed/deleted), rebuild from scratch via initializeMemberImages()
        rather than incrementally patching a TrackItem in/out at whatever
        scale was last computed: initializeMemberImages() is what derives
        _memberScale/slotHeightBase from the CURRENT member count, so a
        subgroup song's images correctly re-max their size whether the
        visible count just grew or shrank, instead of staying stuck at
        whatever scale happened to be set the first time the song loaded.
        """
        newVisibleNames = self.getActiveMemberNames()
        oldVisibleNames = set(self.memberImages.keys())

        if newVisibleNames == oldVisibleNames:
            for trackItem in self.memberImages.values():
                trackItem.initializeTimeline(includeBacking=self.includeBacking)
            return

        # initializeMemberImages() assumes memberImages starts empty (it only
        # ever ran once, at first load) - it resets the dicts without
        # deleting the canvas items they were tracking. Since we're calling
        # it again here with a possibly non-empty memberImages, clean up the
        # old canvas items first (same teardown countBacking() already does
        # before its own startLayout() call) or the previous layout's images
        # leak as orphaned items on the canvas.
        for trackItem in self.memberImages.values():
            for attr in ("imageId", "timerTextId", "progressBarCanvasImage"):
                itemId = getattr(trackItem, attr, None)
                if itemId:
                    try:
                        self.canvas.delete(itemId)
                    except Exception:
                        pass
        self.memberImages = {}
        self.memberImageIds = {}
        self.slotMap = {}

        self.initializeMemberImages()
        self.rebuildVisibleMemberLayout()
                        
    def createThumbnail(self):
        basePath = os.path.dirname(self.testSongPath)
        thumbnailImagePath = os.path.join(basePath, "background.jpg")
        
        try:
            thumbnailImage = Image.open(thumbnailImagePath)
            thumbnailImage = thumbnailImage.resize((1280, 720), Image.Resampling.LANCZOS)
            thumbnailTk = ImageTk.PhotoImage(thumbnailImage)
            
            self.thumbnailId = self.canvas.create_image(0, 0, anchor="nw", image=thumbnailTk)
            self.canvas.tag_lower(self.thumbnailId)
            self.thumbnailTk = thumbnailTk    
        except FileNotFoundError:
            print(f"Error: {thumbnailImagePath} not found.")    
    
    def enforceCanvasLayering(self):
        c = self.canvas

        # Single source of truth for the whole canvas's stacking order, bottom
        # to top: "layer_video" (raw video frames) sits under everything, so a
        # freshly recreated "lyrics_bg" always stays visually above it instead
        # of relying on VideoTrack re-lowering itself every frame. "member"
        # (portraits/progress bars/timer text) stays above "lyrics_bg" so the
        # same recreate (e.g. countBacking()'s teardown+rebuild) never covers
        # them either.
        order = [
            "layer_video",
            "lyrics_bg",
            "member",
            "lyrics_card_bg",
            "lyrics",
            "time_marker",
            "label_bar",
            "marker",
        ]

        # Safely raise nav arrows on the progress bar canvas (if they exist there)
        try:
            if self.progressBarCanvas.find_withtag("nav_arrow"):
                self.progressBarCanvas.tag_raise("nav_arrow")
        except Exception:
            pass

        # Safely enforce layering on main canvas
        for below, above in zip(order, order[1:]):
            if c.find_withtag(below) and c.find_withtag(above):
                c.tag_raise(above, below)
            
    def setThumbnail(self, event=None):
        # safe toggle instead of deleting canvas items
        self.thumbnailManager.toggleThumbnailMode()
        
    def changeMode(self, event):
        if self.testOrVideo == "Test":
            self.testOrVideo = "Video"
            print("Mode switched to Video!")
        elif self.testOrVideo == "Video":
            self.testOrVideo = "Test"
            print("Mode switched to Test!")
    
    def addBackgroundImage(self):
        # Remove previous background if it exists
        if hasattr(self, "lyricsBackgroundId") and self.lyricsBackgroundId:
            self.canvas.delete(self.lyricsBackgroundId)
            self.lyricsBackgroundId = None

        # Same positioning as before
        x = 750 * self.scaleX
        y = 0

        # Figure out how big the plane should be
        canvasW = self.canvas.winfo_width() or int(self.baseWidth * self.scaleX)
        canvasH = self.canvas.winfo_height() or int(self.baseHeight * self.scaleY)

        # Fill from x to the right edge, and from top to bottom
        x2 = canvasW
        y2 = canvasH

        # Create the light gray plane
        self.lyricsBackgroundId = self.canvas.create_rectangle(
            x, y, x2, y2,
            fill="#f6f6f6",
            outline="",
            tags="lyrics_bg"
        )

        # Raise to top (same behavior you had)
        self.syncLyricBoxToBackground()
        self.enforceCanvasLayering()
        
    def syncLyricBoxToBackground(self):
        def getLyricsBackgroundLeftX():
            bgId = getattr(self, "lyricsBackgroundId", None)
            if not bgId:
                return None

            bbox = self.canvas.bbox(bgId)  # (x1, y1, x2, y2) or None
            if not bbox:
                return None

            x1, _, _, _ = bbox
            return x1

        leftX = getLyricsBackgroundLeftX()
        #print(f"Left x for white: {leftX}")

        padding = int(10 * self.scaleX)  # optional, tweak to taste
        targetCanvasX = leftX + padding
        
        offX = getattr(self, "viewportOffsetX", 0)
        scaleX = getattr(self, "scaleX", 1.0)
        if scaleX <= 0:
            scaleX = 1.0
    
        targetBaseX = int(round((targetCanvasX - offX) / scaleX))

        self.targetLyricsX = targetBaseX
    
    def increaseVolume(self, event=None):
        """Increase the pygame volume by 10%."""
        self.currentVolume = min(1.0, self.currentVolume + 0.05)
        pygame.mixer.music.set_volume(self.currentVolume)
        self.showStatus(f"🔊 Volume: {int(self.currentVolume * 100)}%", level="info")

    def decreaseVolume(self, event=None):
        """Decrease the pygame volume by 10%."""
        self.currentVolume = max(0.0, self.currentVolume - 0.05)
        pygame.mixer.music.set_volume(self.currentVolume)
        self.showStatus(f"🔉 Volume: {int(self.currentVolume * 100)}%", level="info")
    
    def evaluateVoiceDetectionAccuracy(self):
        if not hasattr(self, "labels") or not self.labels:
            print("No labels available for evaluation.")
            return None
        
        if not hasattr(self, "voiceDetectionResults") or not self.voiceDetectionResults:
            print("⚠️ No predictions available in self.voiceDetectionResults.")
            return None
        
        numChunks = len(self.voiceDetectionResults)
        groundTruth = [set() for _ in range(numChunks)] # List of sets of true singers per chunk
        
        # Create ground truth chunk-level label array
        for label in self.labels:
            if len(label) < 3: continue
            member, start, end = label[:3]
            for i in range(start, end + 1):
                if 0 <= i < numChunks:
                    groundTruth[i].add(member)
                    
        # Evaluate predictions
        correct = total = 0
        
        # For member-specific stats
        memberTP = defaultdict(int)
        memberFP = defaultdict(int)
        memberFN = defaultdict(int)
        
        for i in range(numChunks):
            frameRoles = self.voiceDetectionResults[i]
            # union of all heads for accuracy
            main_names = frameRoles.get("main", []) or []
            harm_names = frameRoles.get("harmony", []) or []
            adlib_names = frameRoles.get("adlib", []) or []
            
            predicted = set()
            for m in main_names:
                predicted.add(m)
            for m in harm_names:
                predicted.add(m)
            for m in adlib_names:
                predicted.add(m)
            
            actual = groundTruth[i]
 
            # Update metrics
            correct += len(predicted & actual)
            total += len(predicted | actual)
            
            for member in predicted:
                if member in actual:
                    memberTP[member] += 1
                else:
                    memberFP[member] += 1
            
            for member in actual:
                if member not in predicted:
                    memberFN[member] += 1
            
        accuracy = correct / total if total > 0 else 0
        print(f"\nOverall Accuracy: {accuracy:.4f}")
        
        print("Member-wise Metrics:")
        for member in sorted(set(memberTP.keys()) | set(memberFN.keys())):
            tp = memberTP[member]
            fp = memberFP[member]
            fn = memberFN[member]

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

            print(f"  {member:10s} - Precision: {precision:.3f}, Recall: {recall:.3f}, F1: {f1:.3f}")

        return accuracy

    def selectMarker(self, chunkIndex, markerType):
        print(f"Marker selected at {chunkIndex} with type {markerType}")
        self.setSelectedMarker(chunkIndex, markerType)
       
    def deleteLabelAndMarkers(self, label):
        """
        Given a full label [member, startChunk, endChunk, isBacking, isAdlib],
        delete ONE start marker instance + ONE end marker instance for that label,
        update arrays, and update JSON.
        """
        member, startChunk, endChunk, _, _ = label
        labelKey = (member, startChunk, endChunk)

        def _deleteOneMarkerAtChunk(markerDict, chunk):
            """
            Remove and delete exactly one canvas markerId from markerDict[chunk] (multiset-safe).
            Prefers the id actually bound to this label so, when several
            labels stack at the same chunk, deleting one doesn't erase a
            different member's marker instead.
            Returns the deleted markerId or None.
            """
            ids = self._getMarkerIdsAtChunk(markerDict, chunk)
            if not ids:
                return None

            markerId = None
            for candidate in ids:
                if self.markerIdToLabelKey.get(candidate) == labelKey:
                    markerId = candidate
                    break

            if markerId is None:
                # No exact match found (shouldn't normally happen) - fall
                # back to removing any one instance.
                markerId = ids.pop()
            else:
                ids.remove(markerId)
            self._setMarkerIdsAtChunk(markerDict, chunk, ids)

            self.markerIdToLabelKey.pop(markerId, None)

            # remove overlay tracking for that one id
            if getattr(self, "labelOverlay", None):
                if hasattr(self.labelOverlay, "forgetMarker"):
                    self.labelOverlay.forgetMarker(markerId)

            # delete actual canvas item
            try:
                self.canvas.delete(markerId)
            except tk.TclError:
                pass

            return markerId

        # --- Remove exactly one start marker instance ---
        _deleteOneMarkerAtChunk(self.startPointMarkers, startChunk)
        if startChunk in self.startPoints:
            # remove ONE occurrence
            self.startPoints.remove(startChunk)

        # --- Remove exactly one end marker instance ---
        _deleteOneMarkerAtChunk(self.endPointMarkers, endChunk)
        if endChunk in self.endPoints:
            self.endPoints.remove(endChunk)

        # --- Update internal labels list (remove exactly this label) ---
        removed = False
        newLabels = []
        for l in self.labels:
            if (not removed) and (l[0] == member and l[1] == startChunk and l[2] == endChunk):
                removed = True
                continue
            newLabels.append(l)
        self.labels = newLabels
        self.onLabelsChanged()

        # --- Rebuild marker timeline dict from labels (recommended) ---
        self.updateLabelMarkersDict()

        # --- Save updated labels back to JSON ---
        labelFilePath = f"./saved_labels/{self.selectedGroup}/{self.songName}_labels.json"
        try:
            sortedLabels = sorted(self.labels, key=lambda lab: lab[1])
            with open(labelFilePath, "w") as file:
                json.dump(sortedLabels, file, indent=4)
        except Exception as e:
            print(f"Error updating labels in {labelFilePath}: {e}")

        # Optional: refresh timelines now that labels changed
        for trackItem in self.memberImages.values():
            trackItem.initializeTimeline(includeBacking=self.includeBacking)
      
    def askLabelDeleteChoice(self, label, parent=None):
        """Before deleting `label`: if lyric cards would be orphaned by it, ask what to do with them.
        Returns None to cancel, else {"deleteLyrics": [lyricIds to delete with the label]} (empty = label only).
        A label no lyric depends on is deleted without asking."""
        index = findLabelIndexBySpan(self.labels, label[1], label[2], member=label[0])
        if index is None:
            return {"deleteLyrics": []}
        entries = self.lyricsEditor._loadLyricsJsonList()
        orphans = orphanedByRemoving(self.labels, entries, index)
        if not orphans:
            return {"deleteLyrics": []}
        previews = [lyricPreview(entries[m["entryIndex"]], 60) for m in orphans]
        choice = askDeleteLabel(parent or self.root, f"{label[0]} {label[1]}–{label[2]}", previews)
        if choice is None:
            return None
        return {"deleteLyrics": [m["lyricId"] for m in orphans] if choice == DELETE_BOTH else []}

    def lyricsForLabelDeleteUndo(self, choice):
        """Lyric entries to store in the undo step of a label delete that also deletes lyrics (else None)."""
        return self.lyricsEditor.snapshotEntries() if choice["deleteLyrics"] else None

    def deleteLyricsWithLabel(self, choice):
        """Second half of "delete label and lyric": call after the label is gone and its undo step was pushed with
        lyricsForLabelDeleteUndo, so one undo brings back both."""
        for lyricId in choice["deleteLyrics"]:
            self.lyricsEditor.deleteLyricEntry(lyricId, recordUndo=False)

    def deleteSelectedMarker(self, event=None):
        """
        Delete the selected marker.

        Rules:
        - If a label is currently selected (self.selectedLabel), delete that label and its boundary markers.
        - Otherwise, delete ONLY the selected markerId (stray / not tied to selectedLabel).
        """
        if not self.selectedMarker:
            return

        markerId   = self.selectedMarker.get("id")          # MUST be a single canvas id (int)
        chunkIndex = self.selectedMarker.get("chunkIndex")
        markerType = self.selectedMarker.get("type")

        if markerId is None:
            return

        # A label with lyrics on it asks first; cancelling leaves everything (selection included) as it was.
        choice = {"deleteLyrics": []}
        if self.selectedLabel is not None:
            choice = self.askLabelDeleteChoice(self.selectedLabel)
            if choice is None:
                return

        # ---- Overlay cleanup (always by markerId) ----
        self.labelOverlay.hide()
        self.labelOverlay.forgetMarker(markerId)

        # ---- Case 1: a label is selected -> delete whole label ----
        if self.selectedLabel is not None:
            # Capture state before modifying labels/markers
            unsaved_starts, unsaved_ends = self.getUnsavedPoints()
            self.history_manager.pushUndoState(
                labels=self.labels,
                unsaved_starts=unsaved_starts,
                unsaved_ends=unsaved_ends,
                description="delete label",
                lyrics=self.lyricsForLabelDeleteUndo(choice),
            )

            self.deleteLabelAndMarkers(self.selectedLabel)
            self.deleteLyricsWithLabel(choice)

            self.selectedMarker = None
            self.selectedLabel = None
            self.originalLabel = None
            return

        # ---- Case 2: no selectedLabel -> delete ONLY stray markerId ----
        # Capture state before modifying marker lists
        unsaved_starts, unsaved_ends = self.getUnsavedPoints()
        self.history_manager.pushUndoState(
            labels=self.labels,
            unsaved_starts=unsaved_starts,
            unsaved_ends=unsaved_ends,
            description="delete stray marker"
        )

        # Remove markerId from the chunk's id list (multiset-safe)
        if markerType == "start":
            ids = self._getMarkerIdsAtChunk(self.startPointMarkers, chunkIndex)
            if markerId in ids:
                ids.remove(markerId)
            self._setMarkerIdsAtChunk(self.startPointMarkers, chunkIndex, ids)

            if chunkIndex in self.startPoints:
                self.startPoints.remove(chunkIndex)

            if getattr(self, "openStartChunk", None) == chunkIndex:
                self.openStartChunk = None

        elif markerType == "end":
            ids = self._getMarkerIdsAtChunk(self.endPointMarkers, chunkIndex)
            if markerId in ids:
                ids.remove(markerId)
            self._setMarkerIdsAtChunk(self.endPointMarkers, chunkIndex, ids)

            if chunkIndex in self.endPoints:
                self.endPoints.remove(chunkIndex)

        # Delete the actual canvas item
        try:
            self.canvas.delete(markerId)
        except tk.TclError:
            pass

        self.markerIdToLabelKey.pop(markerId, None)
        self.restackMarkersAtChunk(chunkIndex)

        # Clear selection
        self.selectedMarker = None
        self.selectedLabel = None
        self.originalLabel = None

    def resetMarkerColor(self):
        """
        Reset the color of the previously selected marker, if any.
        """
        if not self.selectedMarker:
            return

        markerId = self.selectedMarker.get("id")
        markerType = self.selectedMarker.get("type")

        if markerId is not None:
            try:
                labelKey = self.markerIdToLabelKey.get(markerId)
                self.canvas.itemconfig(markerId, fill=self._markerColor(markerType, labelKey))
            except tk.TclError:
                # marker might have been deleted/redrawn
                pass

        self.selectedMarker = None
    
    def _getClickedMarkerId(self, event):
        # Don't use find_closest by itself; it can "select" something even if you clicked empty space.
        # Use a small hitbox around the cursor.
        hit = self.canvas.find_overlapping(event.x-3, event.y-3, event.x+3, event.y+3)
        if not hit:
            return None
        # Prefer topmost item
        return hit[-1]
    
    def onMarkerClick(self, event):
        """
        Detect if a marker is clicked and darken its color.
        """
        self.resetMarkerColor()
        self.isDraggingMarker = False
        self.pendingDrag = False
        self.dragStartXY = (event.x, event.y)
        self.dragStartLabels = None
        self.selectedMarker = None
       
        clickedId = self._getClickedMarkerId(event)
        if clickedId is None:
            self.selectedMarker = None
            self.selectedLabel = None
            self.originalLabel = None
            return
        
        # --- START markers ---
        for chunkIndex, markerVal in self.startPointMarkers.items():
            ids = markerVal if isinstance(markerVal, list) else [markerVal]
            if clickedId in ids:
                self.setSelectedMarker(chunkIndex, "start", markerId=clickedId)
                self.prepareLabelUpdate(chunkIndex, "start", markerId=clickedId)
                self.pendingDrag = True
                self.dragStartLabels = copy.deepcopy(self.labels)
                return

        # --- END markers ---
        for chunkIndex, markerVal in self.endPointMarkers.items():
            ids = markerVal if isinstance(markerVal, list) else [markerVal]
            if clickedId in ids:
                self.setSelectedMarker(chunkIndex, "end", markerId=clickedId)
                self.prepareLabelUpdate(chunkIndex, "end", markerId=clickedId)
                self.pendingDrag = True
                self.dragStartLabels = copy.deepcopy(self.labels)
                return
            
        self.selectedMarker = None 
        self.originalLabel = None
        self.isDraggingMarker = False
        
    def onMarkerMotion(self, event):
        # Not interacting with a marker → ignore
        if not self.pendingDrag or not self.selectedMarker or not self.dragStartXY:
            return

        dx = event.x - self.dragStartXY[0]
        dy = event.y - self.dragStartXY[1]
        if not self.isDraggingMarker:
            if (dx*dx + dy*dy) < (self.dragThreshold * self.dragThreshold):
                return
            self.isDraggingMarker = True  # <-- becomes a real drag only after threshold

        # Now run your existing drag logic
        self.onMarkerDrag(event)
        
    def onMarkerDrag(self, event):
        """
        Drag the currently selected marker horizontally and update its chunk index.
        The progress bar handle + chunk counter follow the drag.
        """
        if not self.isDraggingMarker or not self.selectedMarker:
            return
        
        markerType = self.selectedMarker['type']
        oldChunkIndex = self.selectedMarker['chunkIndex']
        chunksInView = self.zoomManager.currentChunksInView
        markerSectionIndex = oldChunkIndex // chunksInView
        
        # Progress bar geometry (in canvas coordinates)
        barX = self.progressBarCanvas.winfo_x()
        barY = self.progressBarCanvas.winfo_y()
        barWidth = self.progressBarWidth
        
        # Constrain x within progress bar region
        x = max(barX, min(event.x, barX + barWidth))
        
        # Convert x to chunk offset within current section
        relative = (x - barX) / float(barWidth)
        chunkOffset = int(round(relative * (chunksInView - 1)))
        newChunkIndex = markerSectionIndex * chunksInView + chunkOffset
        
        # Clamp to valid range 
        newChunkIndex = max(0, min(len(self.chunks) - 1, newChunkIndex))
        
        # Enforce start <= end to avoid inverted labels
        if self.selectedLabel:
            startIdx, endIdx = self.selectedLabel[1], self.selectedLabel[2]
            if markerType == "start":
                # Don't let start go past end-1
                newChunkIndex = min(newChunkIndex, endIdx - 1) if endIdx > 0 else 0
            elif markerType == "end":
                # Don't let end go before start + 1
                newChunkIndex = max(newChunkIndex, startIdx + 1)
                
        if newChunkIndex == oldChunkIndex:
            # No effective movement
            return

        if markerType == "start":
            pointsList = self.startPoints
            markerDict = self.startPointMarkers
        else:
            pointsList = self.endPoints
            markerDict = self.endPointMarkers

        if oldChunkIndex in pointsList:
            pointsList.remove(oldChunkIndex)
        pointsList.append(newChunkIndex)

        self.selectedMarker["chunkIndex"] = newChunkIndex

        markerId = self.selectedMarker.get("id")
        oldLabelKey = self.markerIdToLabelKey.get(markerId)

        if self.selectedLabel:
            for label in self.labels:
                if label == self.selectedLabel:
                    if markerType == "start":
                        label[1] = newChunkIndex
                    else:
                        label[2] = newChunkIndex
                    self.selectedLabel = label  # keep ref up-to-date
                    break

        newLabelKey = self._labelKey(self.selectedLabel) if self.selectedLabel else None

        # Both boundary markers of this label (not just the one dragged) must
        # keep pointing at its current identity, or the untouched boundary
        # marker would stop resolving to its label on the next click.
        if oldLabelKey is not None and newLabelKey != oldLabelKey:
            for mid, lk in list(self.markerIdToLabelKey.items()):
                if lk == oldLabelKey:
                    self.markerIdToLabelKey[mid] = newLabelKey

        # --- Update timeMarkers only for old & new sections ---
        oldSection = oldChunkIndex // chunksInView
        newSection = newChunkIndex // chunksInView

        if hasattr(self, "labelMarkers"):
            # Remove tuple from oldSection
            if oldSection in self.labelMarkers:
                try:
                    self.labelMarkers[oldSection].remove((markerType, oldChunkIndex, oldLabelKey))
                    if not self.labelMarkers[oldSection]:
                        del self.labelMarkers[oldSection]
                except ValueError:
                    pass  # out of sync? ignore

                # Add tuple to newSection
            self.labelMarkers.setdefault(newSection, []).append((markerType, newChunkIndex, newLabelKey))

        # --- Move the actual canvas line to the new X (before stacking) ---
        if markerId is not None:
            # Compute new X for newChunkIndex
            relativeX = barX + (newChunkIndex % chunksInView / chunksInView) * barWidth
            x_new = self.canvas.canvasx(relativeX)
            baseY = barY
            height = 20

            # Temporarily place at base position
            self.canvas.coords(
                markerId,
                x_new, baseY - height,
                x_new, baseY
            )

            # Update dict entries (multiset-safe: only this one id moves;
            # any other markers still at oldChunkIndex, or already sitting
            # at newChunkIndex, must stay tracked instead of being wiped out).
            oldIds = self._getMarkerIdsAtChunk(markerDict, oldChunkIndex)
            if markerId in oldIds:
                oldIds.remove(markerId)
            self._setMarkerIdsAtChunk(markerDict, oldChunkIndex, oldIds)

            newIds = self._getMarkerIdsAtChunk(markerDict, newChunkIndex)
            newIds.append(markerId)
            self._setMarkerIdsAtChunk(markerDict, newChunkIndex, newIds)
        else:
            # Fallback: if marker not found, you *could* regenerate via updateLabelMarkers,
            # but this should normally not happen.
            print(f"Warning: canvas maifrker for {markerType} at {oldChunkIndex} not found.")
        
        # --- Re-stack only at the old and new chunks ---
        self.restackMarkersAtChunk(oldChunkIndex)
        self.restackMarkersAtChunk(newChunkIndex)
        
        # --- Sync the rest of the UI (chunk index, time, progress handle, video) ---
        self.selectedMarker["chunkIndex"] = newChunkIndex
        self.currentChunkIndex = newChunkIndex
        self.updateChunkIndexDisplay(newChunkIndex)

        newTimeMs = newChunkIndex * self.chunk_duration
    
        # --- Sync the rest of the UI (chunk index, time, progress handle, video) ---
        self.currentChunkIndex = newChunkIndex
        self.updateChunkIndexDisplay(newChunkIndex)
        newTimeMs = newChunkIndex * self.chunk_duration

        # Make the handle follow the drag and show time
        self.currentSectionIndex = markerSectionIndex
        self.updateDisplayedTime(newTimeMs)
        self.updateProgressBarHandle(newTimeMs)

        self.clock.suspendForScrub()
        self.clock.seekTo(newTimeMs, resync=False)
        if hasattr(self, "videoTrackItem"):
            self.videoTrackItem.seek(newTimeMs, resync=False)

        self.labelOverlay.updateBoundaryMarker(markerId, chunkIndex=newChunkIndex)
        self.isManualUpdate = True
        
    def labelIndexForBar(self, bar):
        """Index in self.labels of the label a lane bar draws (matched by member + span; labels have no id)."""
        return findLabelIndexBySpan(self.labels, bar["start"], bar["end"], member=bar["member"])

    def lyricsOnBar(self, bar):
        """[(match, entry)] for the lyrics sitting on a lane bar's label (core.label_lyric_link), time order. Reads the
        lyrics file, so it always agrees with what undo/edit just saved."""
        index = self.labelIndexForBar(bar)
        if index is None:
            return []
        entries = self.lyricsEditor._loadLyricsJsonList()
        return [(m, entries[m["entryIndex"]]) for m in buildLabelLyricIndex(self.labels, entries).get(index, [])]

    def _laneTooltipRows(self, found):
        rows = []
        for match, entry in found:
            names = entry.get("memberName")
            names = names if isinstance(names, list) else ([names] if names else [])
            note = {INFERRED: "(inferred)", COVERED: "(part of this card)"}.get(match["kind"])
            if entry.get("isAdLib"):
                note = ("ad-lib " + note) if note else "ad-lib"
            rows.append({
                "name": "/".join(names),
                "nameColor": self.getMemberColor(names[0], forLyrics=True) if names else None,
                "text": lyricPreview(entry) or "(empty)",
                "note": note,
            })
        return rows

    def _showLaneTooltip(self, event, bar):
        found = self.lyricsOnBar(bar)
        secs = round((bar["end"] - bar["start"]) * self.chunk_duration / 1000, 2)
        self.laneTooltip.show(
            event, header=f"{bar['member']}  {bar['start']}–{bar['end']}  ·  {secs:.2f}s",
            rows=self._laneTooltipRows(found), emptyText=None if found else "No lyric linked")

    def onLaneBarEnter(self, event, bar):
        self.hoveredLaneBar = bar
        self._showLaneTooltip(event, bar)

    def onLaneBarMove(self, event, bar):
        self.laneTooltip.move(event)

    def onLaneBarLeave(self, event, bar):
        if self.hoveredLaneBar is bar:
            self.hoveredLaneBar = None
        self.laneTooltip.hide()

    def _onLaneRedraw(self):
        self.hoveredLaneBar = None
        self.laneTooltip.hide()

    def onLaneBarDoubleClick(self, event, bar):
        """Double-click a label bar: edit its lyric (a chooser when several sit on it), or add one when there is none.
        A card that merely runs on over this row from an earlier one (the later labels of a pause-split singer) is not
        this row's to edit: it does not count, so a lyric added here starts a new part instead of replacing it."""
        if self.isExportingVideo:
            return
        self.laneTooltip.hide()
        found = [(m, entry) for m, entry in self.lyricsOnBar(bar) if not m.get("continuation")]
        if not found:
            self.addLyricForBar(bar)
        elif len(found) == 1:
            self.editLyricForBar(bar, *found[0])
        else:
            LyricChooser(
                self.root, self._laneTooltipRows(found),
                header=f"{bar['member']} {bar['start']}–{bar['end']} has {len(found)} lyrics",
                onPick=lambda i: self.editLyricForBar(bar, *found[i]),
                onAddNew=lambda: self.addLyricForBar(bar),
                at=(event.x_root, event.y_root))

    @staticmethod
    def _linkSnapshotForBar(bar):
        return {"member": bar["member"], "startChunk": bar["start"], "endChunk": bar["end"]}

    def addLyricForBar(self, bar):
        """New lyric on a label: same prefill as the Add Labels menu's "Add Lyrics" button."""
        self.lyricsEditor.addLyricBox(
            startChunk=max(0, bar["start"] - LYRIC_LEAD_CHUNKS), memberName=bar["member"],
            linkedLabel=self._linkSnapshotForBar(bar))

    def editLyricForBar(self, bar, match, entry):
        """Edit a lyric found on a label. A lyric that was only inferred to belong here (no link, or a link to a label
        that has since moved) is linked to this label when saved; a hand-linked one, or a card merely running over this
        row, keeps its own link."""
        link = self._linkSnapshotForBar(bar) if match["kind"] == INFERRED else None
        self.lyricsEditor.openLyricsEditor(mode="edit", existingLyricId=entry["lyricId"], linkedLabel=link)

    def _movedLabelSpans(self, preMoveLabels):
        """(member, oldStart, oldEnd, newStart, newEnd) of the selected label if a drag/keyboard move changed its span
        (old span from preMoveLabels, captured before the move), else None."""
        if not self.selectedLabel or not preMoveLabels:
            return None

        idx = None
        for i, lab in enumerate(self.labels):
            if lab is self.selectedLabel:
                idx = i
                break
        if idx is None or idx >= len(preMoveLabels):
            return None

        oldLabel = preMoveLabels[idx]
        member, oldStart, oldEnd = oldLabel[0], oldLabel[1], oldLabel[2]
        newStart, newEnd = self.selectedLabel[1], self.selectedLabel[2]
        if oldStart == newStart and oldEnd == newEnd:
            return None
        return member, oldStart, oldEnd, newStart, newEnd

    def _lyricsToSnapshotForMove(self, preMoveLabels):
        """Lyric entries to store with a move's undo step: only when the move will rewrite lyrics linked to the label
        (see _resyncLinkedLyricsForSelectedLabel), so undoing the move puts their links and start chunks back too."""
        moved = self._movedLabelSpans(preMoveLabels)
        if moved is None or not self.lyricsEditor.hasLinkedLyrics(moved[0], moved[1], moved[2]):
            return None
        return self.lyricsEditor.snapshotEntries()

    def _resyncLinkedLyricsForSelectedLabel(self, preMoveLabels):
        """
        After a marker drag/keyboard-move commits, check whether the moved label's
        OLD span (from preMoveLabels, captured before the move) differs from its
        current span, and if so, let any lyrics linked to it resync.
        """
        moved = self._movedLabelSpans(preMoveLabels)
        if moved is not None:
            self.lyricsEditor.resyncLinkedLyrics(*moved)

    def onMarkerRelease(self, event):
        """
        When the user releases the mouse after dragging a marker,
        we save labels once to JSON to avoid per-frame lag.
        """
        # If we never crossed threshold, it's a click-select only
        if self.pendingDrag and not self.isDraggingMarker:
            self.pendingDrag = False
            self.dragStartXY = None
            # keep selection, but do NOT save JSON/undo/etc.
            return

        if not self.isDraggingMarker:
            return
        
        self.pendingDrag = False
        self.isDraggingMarker = False
        self.dragStartXY = None

        if self.clock.isScrubbing:
            dropMs = self.clock.currentMs()
            self._restartAudioAtTime(dropMs)
            if hasattr(self, "videoTrackItem"):
                self.videoTrackItem.seek(dropMs)
            self.playWithSavedResults(dropMs)

        # only save if marker corresponds to an actual label
        if self.selectedLabel:
            # record previous state into undo stack
            if self.dragStartLabels is not None:
                # Grab the floating markers right before we save the state
                unsaved_starts, unsaved_ends = self.getUnsavedPoints()
                
                # Push everything to the HistoryManager
                self.history_manager.pushUndoState(
                    labels=self.dragStartLabels,
                    unsaved_starts=unsaved_starts,
                    unsaved_ends=unsaved_ends,
                    description="marker drag",
                    lyrics=self._lyricsToSnapshotForMove(self.dragStartLabels),
                )
                
                labelMember = self.selectedLabel[0]
                trackItem = self.memberImages.get(labelMember)
                if trackItem:
                    trackItem.initializeTimeline(includeBacking=self.includeBacking)
                self._resyncLinkedLyricsForSelectedLabel(self.dragStartLabels)
                self.dragStartLabels = None

            # now save the new labels to JSON, update timelines, etc.
            self.updateLabelInJSON()

    # | IMPORTANT HISTORY FUNCTIONS |
    
    def getUnsavedPoints(self):
        """
        Calculates which start and end points exist in the arrays but aren't tied to a label yet.
        Returns two lists: unsaved_starts, unsaved_ends.
        """
        start_counts = Counter(self.startPoints)
        end_counts = Counter(self.endPoints)

        # Subtract the points that are currently committed to labels
        for label in self.labels:
            if len(label) >= 3:
                start = label[1]
                end = label[2]
                
                if start_counts[start] > 0:
                    start_counts[start] -= 1
                if end_counts[end] > 0:
                    end_counts[end] -= 1

        # Expand the remaining counts back into flat lists
        unsaved_starts = list(start_counts.elements())
        unsaved_ends = list(end_counts.elements())
        return unsaved_starts, unsaved_ends

    def prepareLabelUpdate(self, chunkIndex, markerType, markerId=None):
        """
        Check if the selected marker belongs to a saved label and prepare for updates.

        When multiple labels share the same boundary chunk (e.g. two members
        starting/ending at the same time), markerId disambiguates which
        specific label was actually clicked/dragged via markerIdToLabelKey,
        instead of blindly matching the first label in self.labels that
        happens to share this chunkIndex.
        """
        if markerId is not None and markerId in self.markerIdToLabelKey:
            labelKey = self.markerIdToLabelKey[markerId]
            label = self._findLabelByKey(labelKey)
            self.selectedLabel = label
            self.originalLabel = label.copy() if label is not None else None
            return

        # Fallback: no known markerId/labelKey association, match by chunk.
        for label in self.labels:
            _, start, end = label[:3]
            if (markerType == "start" and start == chunkIndex) or (markerType == "end" and end == chunkIndex):
                self.selectedLabel = label
                self.originalLabel = label.copy()
                return
        self.selectedLabel = None
        self.originalLabel = None
    # end
    
    def updateLabelInJSON(self, event=None):
        """
        Save updated labels to JSON file
        """
        if not self.selectedLabel:
            return
        
        print("Labels have been updated!")
        labelFilePath = f"./saved_labels/{self.selectedGroup}/{self.songName}_labels.json"
        
        try:
            self.labels = dedupeLabelsByKey(self.labels)  # critical
            self.clipManager.rebuild(self.labels, len(self.chunks)) 
            with open(labelFilePath, "w") as file:
                json.dump(self.labels, file, separators=(",", ":"))

            self.onLabelsChanged()

        except Exception as e:
            print(f"Error saving labels to {labelFilePath}: {e}")
             
    def restackMarkersAtChunk(self, chunkIndex):
        """
        Reposition markers at a single chunkIndex so that overlapping
        start/end markers are 'stacked' vertically instead of sitting on top
        of each other.

        This is O(1): only touches that one chunk, no full redraw.
        """  
        chunksInView = self.zoomManager.currentChunksInView
        if chunksInView <= 0:
            return
        
        if chunkIndex < 0 or chunkIndex >= len(self.chunks):
            return
        
        def _asIdList(v):
            if not v:
                return []
            if isinstance(v, (list, tuple)):
                return list(v)
            return [v]  # single id
        
        startIds = _asIdList(self.startPointMarkers.get(chunkIndex))
        endIds = _asIdList(self.endPointMarkers.get(chunkIndex))

        if not startIds and not endIds:
            return
        
        # Compute x position for this chunk
        barX = self.progressBarCanvas.winfo_x()
        barY = self.progressBarCanvas.winfo_y()
        barWidth = self.progressBarWidth
        
        relativeX = barX + ((chunkIndex % chunksInView) / chunksInView) * barWidth
        x = self.canvas.canvasx(relativeX)
        
        baseY = barY
        height = 20
        stackOffset = 20
        
        allIdsInOrder = startIds + endIds
        
        for stackIndex, markerId in enumerate(allIdsInOrder):
            yTop = baseY - height - (stackIndex * stackOffset)
            yBot = baseY - (stackIndex * stackOffset)
            self.canvas.coords(markerId, x, yTop, x, yBot)
     
    def _labelKey(self, label):
        """Stable identity for a label: (member, startChunk, endChunk)."""
        return (label[0], label[1], label[2])

    def _findLabelByKey(self, labelKey):
        """Find the live label object matching a (member, startChunk, endChunk) key."""
        if labelKey is None:
            return None
        for label in self.labels:
            if self._labelKey(label) == labelKey:
                return label
        return None

    def _getMarkerIdsAtChunk(self, markerDict, chunkIndex):
        v = markerDict.get(chunkIndex)
        if v is None:
            return []
        if isinstance(v, list):
            return v
        return [v]  # backward compatibility if old code stored an int
    
    def _setMarkerIdsAtChunk(self, markerDict, chunkIndex, ids):
        if not ids:
            markerDict.pop(chunkIndex, None)
        else:
            markerDict[chunkIndex] = ids
    
    def _replaceOneOccurrence(self, pointsList, oldValue, newValue):
        """
        Replace ONE occurrence of oldValue with newValue in pointsList.
        If oldValue isn't found (shouldn't happen, but stay resilient), append newValue.
        This preserves the multiset counts without deleting "other" points.
        """
        try:
            i = pointsList.index(oldValue)  # O(n), fine at your scale
            pointsList[i] = newValue
        except ValueError:
            pointsList.append(newValue)
    
    # | MOVE MARKER FUNCTIONS |
    def moveMarkerLeft(self, event):
        """Move the selected marker left by one chunkIndex."""
        self.initiateKeyboardMove(-1)

    def moveMarkerRight(self, event):
        """Move the selected marker right by one chunkIndex."""
        self.initiateKeyboardMove(1)

    def initiateKeyboardMove(self, direction):
        # Capture the state BEFORE the first move in a rapid sequence
        if not getattr(self, "_moveTimer", None):
            unsaved_starts, unsaved_ends = self.getUnsavedPoints()
            self._preMoveState = {
                "labels": copy.deepcopy(self.labels),
                "unsaved_starts": unsaved_starts,
                "unsaved_ends": unsaved_ends
            }

        # Cancel any pending save timer if you are holding down the key
        if getattr(self, "_moveTimer", None):
            self.root.after_cancel(self._moveTimer)

        # Move the marker visually and update arrays (skip JSON save for now)
        self.moveMarker(direction, skip_save=True)

        # Wait 400ms after the last key press to commit the state to history and JSON
        self._moveTimer = self.root.after(400, self.commitKeyboardMove)

    def commitKeyboardMove(self):
        self._moveTimer = None

        # Push the original pre-move state to history
        if getattr(self, "_preMoveState", None):
            preMoveLabels = self._preMoveState["labels"]
            self.history_manager.pushUndoState(
                labels=preMoveLabels,
                unsaved_starts=self._preMoveState["unsaved_starts"],
                unsaved_ends=self._preMoveState["unsaved_ends"],
                description="keyboard marker move",
                lyrics=self._lyricsToSnapshotForMove(preMoveLabels),
            )
            self._preMoveState = None
            self._resyncLinkedLyricsForSelectedLabel(preMoveLabels)

        # Save the new final state to JSON
        self.updateLabelInJSON()
                        
    def moveMarker(self, direction, skip_save=False):
        """
        Move the selected marker left (-1) or right (+1) by one chunkIndex.
        """
        def calculateX(chunkIndex):
            chunksInView = self.zoomManager.currentChunksInView
            return (
                self.progressBarCanvas.winfo_x() + 
                (chunkIndex % chunksInView / chunksInView) * self.progressBarWidth
            )
        # end calculateX 
        
        if not self.selectedMarker:
            # print("No marker selected.")
            return
        
        self.labelOverlay.hide()
        oldChunkIndex = self.selectedMarker["chunkIndex"]
        markerType = self.selectedMarker["type"]
        
        chunksInView = self.zoomManager.currentChunksInView
        markerSectionIndex = oldChunkIndex // chunksInView
        
        visibleSectionIndex = self.currentSectionIndex
        
        # If marker isn't in the current drawn section, jump UI first
        if markerSectionIndex != visibleSectionIndex:
            # Remember which label this marker belongs to (if any) so that,
            # once the jump redraws fresh canvas ids, we reconnect to the
            # SAME marker instead of an arbitrary one stacked at this chunk.
            desiredLabelKey = self._labelKey(self.selectedLabel) if self.selectedLabel else None

            self.jumpToSection(markerSectionIndex)

            # after redraw, canvas ids changed; refresh markerId from dict
            if markerType == "start":
                ids = self._getMarkerIdsAtChunk(self.startPointMarkers, oldChunkIndex)
            else:
                ids = self._getMarkerIdsAtChunk(self.endPointMarkers, oldChunkIndex)

            newId = None
            if desiredLabelKey is not None:
                for candidate in ids:
                    if self.markerIdToLabelKey.get(candidate) == desiredLabelKey:
                        newId = candidate
                        break
            if newId is None:
                # Stray marker (or no stronger identity to match on) -
                # fall back to the topmost/last-drawn id.
                newId = ids[-1] if ids else None

            self.selectedMarker["id"] = newId

            if self.selectedMarker["id"] is None:
                print("Marker exists logically but isn't drawable in this section right now.")
                return
          
        markerId = self.selectedMarker.get("id")  
        newChunkIndex = oldChunkIndex + direction
        # print(f"Old chunk index: {chunkIndex}, New: {newChunkIndex}")
        if newChunkIndex < 0 or newChunkIndex >= len(self.chunks):
            print("Cannot move marker beyond bounds.")
            return
        
        if self.selectedLabel:
            startIdx, endIdx = self.selectedLabel[1], self.selectedLabel[2]
            if markerType == "start":
                newChunkIndex = min(newChunkIndex, endIdx - 1)
            else:
                newChunkIndex = max(newChunkIndex, startIdx + 1)

        if newChunkIndex == oldChunkIndex:
            return

        if markerType == "start" and getattr(self, "openStartChunk", None) == oldChunkIndex:
            self.openStartChunk = newChunkIndex

        oldLabelKey = self.markerIdToLabelKey.get(markerId)

        y = self.progressBarCanvas.winfo_y()
        
        # Find markerId if missing (fallback, keeps code resilient)
        if markerId is None:
            if markerType == "start":
                fallbackIds = self._getMarkerIdsAtChunk(self.startPointMarkers, oldChunkIndex)
            else:
                fallbackIds = self._getMarkerIdsAtChunk(self.endPointMarkers, oldChunkIndex)
            markerId = fallbackIds[-1] if fallbackIds else None

        if markerId is None:
            print(f"Warning: {markerType} marker at chunkIndex {oldChunkIndex} not found.")
            return
        
        # ---- Update canvas item position WITHOUT deleting it ----
        xNew = calculateX(newChunkIndex)
        self.canvas.coords(markerId, xNew, y - 20, xNew, y)
        
        # --- Remove old marker + index from the appropriate structures -
        if markerType == "start":
            # remove markerId from old chunk list
            oldIds = self._getMarkerIdsAtChunk(self.startPointMarkers, oldChunkIndex)
            if markerId in oldIds:
                oldIds.remove(markerId)
            self._setMarkerIdsAtChunk(self.startPointMarkers, oldChunkIndex, oldIds)

            # add markerId to new chunk list
            newIds = self._getMarkerIdsAtChunk(self.startPointMarkers, newChunkIndex)
            newIds.append(markerId)
            self._setMarkerIdsAtChunk(self.startPointMarkers, newChunkIndex, newIds)

            # multiset list update: remove ONE occurrence, add ONE occurrence
            self._replaceOneOccurrence(self.startPoints, oldChunkIndex, newChunkIndex)
            
        elif markerType == "end":
            oldIds = self._getMarkerIdsAtChunk(self.endPointMarkers, oldChunkIndex)
            if markerId in oldIds:
                oldIds.remove(markerId)
            self._setMarkerIdsAtChunk(self.endPointMarkers, oldChunkIndex, oldIds)

            newIds = self._getMarkerIdsAtChunk(self.endPointMarkers, newChunkIndex)
            newIds.append(markerId)
            self._setMarkerIdsAtChunk(self.endPointMarkers, newChunkIndex, newIds)

            self._replaceOneOccurrence(self.endPoints, oldChunkIndex, newChunkIndex)
        # Update label in self.labels if applicable
        if self.selectedLabel:
            # Update the label directly in self.labels if it's stored as a list
            for label in self.labels:
                if label == self.selectedLabel:
                    if markerType == "start":
                        label[1] = newChunkIndex  # Update the start index
                    elif markerType == "end":
                        label[2] = newChunkIndex  # Update the end index
                    # self.upsertLabel(label, self.selectedLabel)
                    self.selectedLabel = label  # Update the reference to the modified label
                    break

        newLabelKey = self._labelKey(self.selectedLabel) if self.selectedLabel else None

        # Keep every marker tied to this label (both boundaries) pointing at
        # its current identity, not just the one that moved.
        if oldLabelKey is not None and newLabelKey != oldLabelKey:
            for mid, lk in list(self.markerIdToLabelKey.items()):
                if lk == oldLabelKey:
                    self.markerIdToLabelKey[mid] = newLabelKey

        # Keep labelMarkers (the per-section tuple list drawLabelMarkers
        # rebuilds the canvas from) in sync, or a later jumpToSection/zoom
        # will redraw this marker back at its stale old position.
        oldSection = oldChunkIndex // chunksInView
        newSection = newChunkIndex // chunksInView
        if hasattr(self, "labelMarkers"):
            if oldSection in self.labelMarkers:
                try:
                    self.labelMarkers[oldSection].remove((markerType, oldChunkIndex, oldLabelKey))
                    if not self.labelMarkers[oldSection]:
                        del self.labelMarkers[oldSection]
                except ValueError:
                    pass
            self.labelMarkers.setdefault(newSection, []).append((markerType, newChunkIndex, newLabelKey))

        # Restack locally at old and new chunk Positions
        self.restackMarkersAtChunk(oldChunkIndex)
        self.restackMarkersAtChunk(newChunkIndex)    
        
        # Update selectedMarker state
        self.selectedMarker["chunkIndex"] = newChunkIndex
        self.selectedMarker["id"] = markerId
        
        # Not actually working
        self.labelOverlay.updateBoundaryMarker(markerId, chunkIndex=newChunkIndex)
        
        if hasattr(self, "labelLaneRenderer") and self.labelLaneRenderer:
            self.labelLaneRenderer.drawSection(self.currentSectionIndex, self.progressBarWidth)
            
        if not skip_save:
            self.updateLabelInJSON()
    
    def jumpToSection(self, sectionIndex: int):
        sectionIndex = max(0, sectionIndex)
        
        self.currentSectionIndex = sectionIndex
        self.progressBarHandle.currentSectionIndex = sectionIndex

        # Redraw only what depends on the section
        self.drawLabelMarkers(sectionIndex)
        self.drawTimeMarkers()

    def _pauseVideoWhileMenuOpen(self, menu):
        """
        Root cause of "Edit/View (or any menubar dropdown) crashes the app
        during playback": while a native menubar menu is posted on Windows,
        Tk enters a nested Win32 message loop for it. VideoTrackItem's
        render loop keeps mutating the SAME PhotoImage backing the main
        canvas (~every 33ms, via _renderTick's after() callback) the whole
        time that menu is open and sitting on top of that canvas - mutating
        a Tk photo image from inside that nested loop is a known source of
        Tcl/Tk-level corruption on Windows, not something a Python
        try/except can catch. Disabling the whole menubar during playback
        would dodge it, but the actual fix is the same uiBusy pause already
        used for heavy modal dialogs (see VideoTrackItem.setUiBusy) - just
        keyed to this menu's own post/unpost lifecycle instead.

        postcommand fires right before the menu is posted. <Unmap> fires
        when a command is selected or Escape is pressed, but NOT reliably
        when the menu is dismissed by clicking outside it - relying on
        <Unmap> as the only way back to "not busy" left it stuck busy
        forever for that dismissal path (a looping background video would
        finish its current cycle, decode thread hits `if self.uiBusy:
        continue`, and never reads another frame again). Sliding the mouse
        across adjacent top-level cascades (Edit -> View) is a second way
        to get an unbalanced post/unmap count even when <Unmap> DOES fire,
        since Tk doesn't fire it exactly once per cascade crossed.

        So recovery here does NOT depend on <Unmap> firing at all: every
        postcommand (re)arms a short hard-ceiling timer that clears busy on
        its own regardless of how the menu ends up dismissed. <Unmap>, when
        it does fire, just reschedules that same timer sooner for snappier
        resume. Either way busy clears within ~1.2s of the last time any
        cascade was posted - bounded, and only calls setUiBusy(True) once
        per browsing session (guarded by _menuBusyActive) no matter how many
        cascades get crossed in between.
        """
        def onPost():
            self._cancelPendingMenuClose()

            if not getattr(self, "_menuBusyActive", False):
                self._menuBusyActive = True
                if hasattr(self, "videoTrackItem"):
                    self.videoTrackItem.setUiBusy(True)

            # Hard ceiling: fires even if this open is never followed by an
            # <Unmap> at all (e.g. dismissed by clicking outside the menu).
            self._menuCloseAfterId = self.root.after(1200, self._forceMenuBusyClear)

        def onUnmap(_event=None):
            self._cancelPendingMenuClose()
            # Faster resume for the case <Unmap> actually does fire (a
            # command was chosen, or Escape closed it).
            self._menuCloseAfterId = self.root.after(150, self._forceMenuBusyClear)

        menu.configure(postcommand=onPost)
        menu.bind("<Unmap>", onUnmap)

    def _cancelPendingMenuClose(self):
        if getattr(self, "_menuCloseAfterId", None):
            try:
                self.root.after_cancel(self._menuCloseAfterId)
            except Exception:
                pass
            self._menuCloseAfterId = None

    def _forceMenuBusyClear(self):
        self._menuCloseAfterId = None
        if getattr(self, "_menuBusyActive", False):
            self._menuBusyActive = False
            if hasattr(self, "videoTrackItem"):
                self.videoTrackItem.setUiBusy(False)

    def setupMenubar(self, root: tk.Tk):
        # This replaces addControls entirely (no bottom frame!)
        self.menubar = getOrCreateMenubar(root)

        def keyEntry(label, key):
            # macOS turns a menu accelerator into a live shortcut that fires even while typing in a
            # dialog, so there the key is only shown in the label; the Tk bindings still handle it.
            if sys.platform == "darwin":
                return {"label": f"{label}   ({key})"}
            return {"label": label, "accelerator": key}

        def newMenu():
            m = tk.Menu(self.menubar, tearoff=0)
            self._pauseVideoWhileMenuOpen(m)
            return m

        # =========================
        # RECORD MENU (DEDICATED)
        # =========================
        recordMenu = newMenu()

        recordMenu.add_command(
            **keyEntry("Start Recording / Export…", f"{MOD_NAME}+G"),
            command=self.startExportVideo
        )

        # Optional future-proof items (safe to keep commented for now)
        # recordMenu.add_separator()
        # recordMenu.add_command(label="Open Finished Videos Folder", command=self.openFinishedVideosFolder)
        # recordMenu.add_command(label="Record Settings…", command=self.openRecordSettings)

        self.menubar.add_cascade(label="Record", menu=recordMenu)
        # =========================
        # EDIT MENU (MOST IMPORTANT)
        # =========================
        # --- Editing / Labels menu ---
        self.editingEnabledVar = tk.BooleanVar(value=getattr(self.clipManager, "enabled", True))
        labelsMenu = newMenu()

        editMenu = newMenu()

        editMenu.add_command(
            **keyEntry("Undo", f"{MOD_NAME}+Z"),
            command=self.undo
        )
        editMenu.add_command(
            **keyEntry("Redo", "Command+Shift+Z" if sys.platform == "darwin" else "Ctrl+Y"),
            command=self.redo
        )

        editMenu.add_separator()

        editMenu.add_checkbutton(
            label="Enable Editing",
            onvalue=True,
            offvalue=False,
            variable=self.editingEnabledVar,
            command=lambda: (
                self.clipManager.toggleEnabled(),
                self.updateChunkIndexDisplay(self.currentChunkIndex)
            )
        )

        self.menubar.add_cascade(label="Edit", menu=editMenu)

        labelsMenu.add_separator()

        labelsMenu.add_command(
            **keyEntry("Set Start Point", "Q"),
            command=self.addStartPoint
        )
        labelsMenu.add_command(
            **keyEntry("Set End Point", "W"),
            command=self.addEndPoint
        )
        labelsMenu.add_command(
            **keyEntry("Add Labels…", "E"),
            command=lambda: self.showAddLabelsMenu(event=None)
        )
        
        labelsMenu.add_command(
            **keyEntry("Toggle Pie Chart", "P"),
            command=self.togglePanelVisibility
        )

        self.menubar.add_cascade(label="Labels", menu=labelsMenu)

        # =========================
        # PLAYBACK MENU
        # =========================
        playbackMenu = newMenu()

        playbackMenu.add_command(
            **keyEntry("Play / Pause", "Space"),
            command=self.togglePlayPause
        )
        playbackMenu.add_command(
            **keyEntry("Toggle Audio Mode", "V"),
            command=self.toggleAudioMode
        )

        self.menubar.add_cascade(label="Playback", menu=playbackMenu)

        # =========================
        # VIEW MENU
        # =========================
        viewMenu = newMenu()

        viewMenu.add_command(
            **keyEntry("Toggle UI", "Control+H" if sys.platform == "darwin" else "Ctrl+H"),
            command=self.toggleUIElements
        )
        
        viewMenu.add_separator()

        viewMenu.add_checkbutton(
            **keyEntry("Remove Black Bars (Crop Letterbox)", f"{MOD_NAME}+B"),
            variable=self.cropVideoVar,
            onvalue=True,
            offvalue=False,
            command=self.toggleVideoCrop
        )

        self.menubar.add_cascade(label="View", menu=viewMenu)
        
        # --- Lyrics menu ---
        lyricsMenu = newMenu()
        lyricsMenu.add_command(
            **keyEntry("Open Lyrics Menu…", "L"),
            command=self.lyricsEditor.openLyricsEditorMenu
        )
        lyricsMenu.add_separator()
        lyricsMenu.add_checkbutton(
            **keyEntry("Karaoke Highlight", "K"),
            variable=self.karaokeVar,
            onvalue=True,
            offvalue=False,
            command=self.toggleKaraoke
        )
        self.menubar.add_cascade(label="Lyrics", menu=lyricsMenu)

        # --- Vocab menu (Kanji/Hanja vocab + SRS compile & review - core.vocab_sync) ---
        vocabMenu = newMenu()
        vocabMenu.add_command(label="Compile This Song's Vocab", command=self.compileThisSongVocab)
        vocabMenu.add_command(label="Compile All Songs' Vocab", command=self.compileAllSongsVocab)
        vocabMenu.add_separator()
        vocabMenu.add_command(label="Review Vocab…", command=self.openVocabReview)
        self.menubar.add_cascade(label="Vocab", menu=vocabMenu)

        # --- Tools menu (your “count backing” + reset positions) ---
        toolsMenu = newMenu()
        toolsMenu.add_command(label=f"Reset Positions: {MOD_NAME}-R", command=lambda: self.countBacking(switch=False))
        toolsMenu.add_command(label="Count Backing", command=lambda: self.countBacking(switch=True))
        self.menubar.add_cascade(label="Tools", menu=toolsMenu)
        
        self.updateChunkIndexDisplay(self.currentChunkIndex)

    def compileThisSongVocab(self):
        """Scan just the currently open song's lyrics into the vocab/SRS DB (core.vocab_sync)."""
        from core.vocab_sync import scanSongForVocab

        # A full scan is now sub-second in practice (see compileAllSongsVocab's comment for why
        # it used to take 60-85s and looked hung) - this busy-cursor swap is just a cheap, no-risk
        # visual cue for the rare slow first run, not a fix in itself.
        self.root.config(cursor="watch")
        self.root.update_idletasks()
        try:
            result = scanSongForVocab(self.selectedGroup, self.songName)
        finally:
            self.root.config(cursor="")
        messagebox.showinfo(
            "Compile Vocab",
            f"Japanese words added: {result['jaAdded']}\n"
            f"Korean words added: {result['koAdded']}\n"
            f"Occurrences linked: {result['occurrencesLinked']}",
            parent=self.root,
        )

    def compileAllSongsVocab(self):
        """
        Scan every song under saved_labels/ into the vocab/SRS DB (core.vocab_sync).

        This used to take 64-85s and freeze the whole app for that entire time (Tkinter runs this
        synchronously on the main thread, so nothing could repaint or respond) - traced to
        core.vocab_sync opening a fresh SQLite connection, re-running the full schema script, and
        committing individually for every single word/occurrence (~4,262 times for this library).
        Fixed at the DB layer (core.vocab_db/vocab_store_ja/vocab_store_ko/vocab_sync now share one
        connection and commit once per scan) - measured 64.5s -> 4.7s for a fresh compile and
        85.7s -> 0.4s for a re-scan, so a background thread/progress bar isn't needed here anymore.
        """
        from core.vocab_sync import scanAllSongsForVocab

        self.root.config(cursor="watch")
        self.root.update_idletasks()
        try:
            summary = scanAllSongsForVocab()
        finally:
            self.root.config(cursor="")
        totalJa = sum(r["jaAdded"] for r in summary.values())
        totalKo = sum(r["koAdded"] for r in summary.values())
        totalOcc = sum(r["occurrencesLinked"] for r in summary.values())
        messagebox.showinfo(
            "Compile All Songs' Vocab",
            f"Songs scanned: {len(summary)}\n"
            f"Japanese words added: {totalJa}\n"
            f"Korean words added: {totalKo}\n"
            f"Occurrences linked: {totalOcc}",
            parent=self.root,
        )

    def openVocabReview(self):
        from gui.vocab_review_launcher import openVocabReviewWindow

        openVocabReviewWindow(self.root)

    def initChunkIndexInTitle(self, root: tk.Tk):
        self._titleRoot = root
        self._baseTitle = root.title() or "Line Distribution Creator"
        self.menubar = None

    def updateChunkIndexDisplay(self, chunkIndex):
        # Call this whenever currentChunkIndex changes
        editing = "ON" if getattr(self.clipManager, "enabled", True) else "OFF"
        self._titleRoot.title(f"{self._baseTitle} |  Chunk {chunkIndex}  |  Editing {editing}")
    
    def refreshLyricsLayout(self):
        # 1) Rebuild each lyric box’s canvas items at the new scale
        for lyricBox in self.lyrics.values():
            lyricBox.rebuildForResize()
        
        self.rebuildLyricsAnimations()
        self.resetLyricsToChunk(self.currentChunkIndex)
        self.renderLyrics(self.currentChunkIndex)
    
    def _execute_history_action(self, action_type):
        """
        Internal helper to execute either an 'undo' or 'redo' operation.
        Automatically gathers the current state (labels & unsaved points)
        and passes them to the history manager.
        """
        unsaved_starts, unsaved_ends = self.getUnsavedPoints()
        
        if action_type == "undo":
            self.history_manager.undo(
                current_labels=self.labels,
                current_unsaved_starts=unsaved_starts,
                current_unsaved_ends=unsaved_ends
            )
        elif action_type == "redo":
            self.history_manager.redo(
                current_labels=self.labels,
                current_unsaved_starts=unsaved_starts,
                current_unsaved_ends=unsaved_ends
            )

    def undo(self, event=None):
        """
        Tkinter command / shortcut handler for Undo.
        """
        if getattr(self, "_keybindDisableDepth", 0) > 0:
            return  # a dialog is open
        self._execute_history_action("undo")

    def redo(self, event=None):
        """
        Tkinter command / shortcut handler for Redo.
        """
        if getattr(self, "_keybindDisableDepth", 0) > 0:
            return  # a dialog is open
        self._execute_history_action("redo")
        
    def onCanvasResize(self, event):
        """
        Debounce the actual resize work.

        Tk fires <Configure> continuously while a window is being dragged,
        maximized, or moved to a monitor with a different DPI/resolution -
        often dozens of times for a single user gesture. The real handler
        below does real work per call (rescales every member image, rebuilds
        the lyrics layout, resizes the video, redraws markers, ...), so
        running it on every intermediate event compounds into seconds of
        synchronous main-thread work and is what made shrinking/maximizing
        the window (or moving it across monitors) feel like it "messes with
        things" - only the settled final size actually needs to be applied.
        """
        if event.width <= 1 or event.height <= 1:
            return

        self._pendingResizeEvent = event
        if getattr(self, "_resizeAfterId", None):
            self.root.after_cancel(self._resizeAfterId)
        self._resizeAfterId = self.root.after(120, self._applyCanvasResize)

    def _applyCanvasResize(self):
        self._resizeAfterId = None
        event = getattr(self, "_pendingResizeEvent", None)
        if event is None:
            return

        aspectRatio = self.baseWidth / self.baseHeight
        newWidth = int(self.canvas.winfo_width() * 0.75)
        self.progressBarWidth = newWidth
        
        if event.width / event.height > aspectRatio:
            # Width is too large, adjust based on height
            newHeight = event.height
            newWidth = int(newHeight * aspectRatio)
        else:
            # Height is too large, adjust based on width
            newWidth = event.width
            newHeight = int(newWidth / aspectRatio)
        
        self.viewportOffsetX = int((event.width  - newWidth) / 2)
        # Lyrics start at the very top like the portraits and video do. When the window is taller than 16:9 (Mac
        # full screen) the spare height goes at the bottom, and lyrics/adlibs use all of it.
        self.viewportOffsetY = 0
        
        self.scaleX = newWidth / self.baseWidth
        self.scaleY = newHeight / self.baseHeight
        self.viewHeightBase = event.height / self.scaleY  # visible height in layout units (>= baseHeight)
        
        # 1) Rescale member timelines (vertical animation positions)
        self.slotHeightPx = int(round(self.slotHeightBase * self.scaleY))
        for trackItem in self.memberImages.values():
            trackItem.rescalePositionTimeline(self.scaleY)
        
        self.addBackgroundImage()
        self.progressBarCanvas.config(width=self.progressBarWidth)
        self.navigationArrows.updateArrows(self.progressBarCanvas)
        self.updateElementPositions()
        
        # Reset lyrics layout for new scale
        if hasattr(self, "lyrics") and self.lyrics:
            self.refreshLyricsLayout()
        
        self.progressBarHandle.progressBarWidth = newWidth
        self.updateLabelMarkersDict()
        self.root.after(50, self.drawTimeMarkers)
        
        if hasattr(self, "videoTrackItem"):
            # The video must COVER the left panel (x = 0 .. 750 * scaleX, full canvas height), not just fit the
            # 16:9 layout box: in a window that is taller/narrower than 16:9 (most Mac screens), a 16:9-sized
            # video stops short of the bottom and leaves dead space. So take the larger of:
            #   - the layout height, - the real canvas height, - the height whose width reaches x = 750 * scaleX
            #     (the video is centred on x = 300 * scaleX, so its width must be >= 900 * scaleX).
            vt = self.videoTrackItem
            videoAspect = vt.newWidth / max(vt.newHeight, 1)
            coverHeight = max(newHeight, self.canvas.winfo_height(),
                              int(math.ceil(900 * self.scaleX / max(videoAspect, 0.01))))
            vt.resize(coverHeight)
        self.lineDistPanel.onResize(newWidth, newHeight)
        self.enforceCanvasLayering()
    
    def updateElementPositions(self):
        """Update the position and size of all canvas elements based on the new scale."""
        currentChunk =  self.currentChunkIndex
        
        for member, trackItem in self.memberImages.items():
            # Resize portrait
            effectiveScale = trackItem.scale * min(self.scaleX, self.scaleY)
            trackItem.resizeImages(effectiveScale)
            
            if 0 <= currentChunk < len(trackItem.positionTimeline):
                newY = trackItem.positionTimeline[currentChunk]
                
            imageId = self.memberImageIds[member]
            imageKey = trackItem.currentImageKey
            self.canvas.itemconfig(imageId, image=trackItem.sourceImages[imageKey])
            self.canvas.coords(imageId, 0, newY)
            
    def initializePositions(self):
        """Initializes the positions each member should be at for a specific chunk index"""
        n = len(self.chunks)
        # Reset each member to its base slot state first
        visibleNamesInOrder = [
            m["name"] for m in self.allMembers
            if m["name"] in self.memberImages
        ]

        self.slotMap = {}

        for denseSlot, memberName in enumerate(visibleNamesInOrder):
            trackItem = self.memberImages[memberName]
            self.slotMap[memberName] = denseSlot
            trackItem.currentSlotIndex = denseSlot
            trackItem.animations = []
            trackItem.positionTimeline = [None] * n

            # seed initial base Y
            if n > 0:
                trackItem.positionTimeline[0] = self.slotBaseYs[denseSlot]
                
        # Run swap/animation logic only where it's safe to do so
        for currentChunk in range(n):
            for trackItem in self.memberImages.values():
                if currentChunk < len(self.chunks) - 4:
                    trackItem.checkAndSwap(currentChunk)
                    trackItem.updateAnimations(currentChunk)
                else:
                    base_idx = len(self.chunks) - 5
                    trackItem.positionTimeline[currentChunk] = trackItem.positionTimeline[base_idx]
        
        for trackItem in self.memberImages.values():
            trackItem.basePositionTimeline = trackItem.positionTimeline.copy()
    
    def getLayoutStartSlot(self, numMembers):
        """
        Visual starting slot for the stack.

        Internal slotMap stays dense: 0..n-1
        Visual placement is shifted downward by layoutStartSlot.
        """
        if numMembers >= 6:
            return 0

        if numMembers == 5:
            return 2
        
        if 0 < numMembers < 5:
            return 3

    def buildSlotBaseYs(self, numMembers, slotHeight):
        layoutStartSlot = self.getLayoutStartSlot(numMembers)
        return [(layoutStartSlot + i) * slotHeight for i in range(numMembers)]
    
    def getRenderableMemberNames(self, candidateNames):
        renderable = []
        missing = []

        for name in candidateNames:
            images = self.images.get(name)
            if images and "dark" in images and "light" in images:
                renderable.append(name)
            else:
                missing.append(name)

        if missing:
            print(f"Skipping members with missing images: {missing}")

        return renderable
    
    def getSingingMembers(self):
        """
        Members who actually appear in this song's labels (real members only -
        banned pseudo-members like 'Gang Vocal'/'Cut' are excluded, same as
        the fairness/song-length calculations elsewhere).

        Used so subgroup songs (e.g. a 3-member MISAMO track) lay out and
        scale memberImages as if the group only has those members, instead of
        always assuming the full roster (self.members) is present - which is
        what made every subgroup song render at full-group-sized (tiny) scale.

        Falls back to the full roster when the song has no labels yet, so a
        brand new song still has every member on screen to label against.
        """
        rosterOrder = [m["name"] for m in self.members]
        singing = self.getActiveMemberNames()
        if not singing:
            return rosterOrder
        # Preserve the roster's canonical order instead of label insertion order
        return [name for name in rosterOrder if name in singing]

    def initializeMemberImages(self):
        candidateMembers = self.getSingingMembers()
        groupMembers = self.getRenderableMemberNames(candidateMembers)
        numMembers = len(groupMembers)

        # Empty safety
        if not groupMembers:
            self.memberImages = {}
            self.memberImageIds = {}
            self.slotMap = {}
            self.layoutStartSlot = 0
            self.slotHeightBase = 0
            self.slotBaseYs = []
            print("No renderable members found for this song.")
            return

        canvasHeight = self.baseHeight - 10
        maxScale = 45

        # Internal slots stay dense: 0..n-1
        # Visual offset is handled separately
        self.layoutStartSlot = self.getLayoutStartSlot(numMembers)

        # We still must fit the whole visible vertical span:
        # visual slots are layoutStartSlot .. layoutStartSlot + numMembers - 1
        requiredSlots = self.layoutStartSlot + numMembers

        sampleImg = next(iter(self.images.values()))["dark"]
        imgBaseHeight = sampleImg.height

        maxScaledHeightBase = int(imgBaseHeight * maxScale / 100)
        totalRequiredHeight = requiredSlots * maxScaledHeightBase

        if totalRequiredHeight > canvasHeight:
            scale = (canvasHeight / (imgBaseHeight * requiredSlots)) * 100
            scale = min(scale, maxScale)
        else:
            scale = maxScale

        self._memberScale = scale

        # Reset state
        self.memberImages = {}
        self.memberImageIds = {}
        self.slotMap = {}
        memberTimes = []

        # Build first track to get authoritative rendered height
        firstName = groupMembers[0]
        firstTrack = TrackItem(
            scale=scale,
            sourceImages={
                "dark": self.images[firstName]["dark"],
                "light": self.images[firstName]["light"],
            },
            animations=[],
            parent=self,
            trackMember=firstName,
        )
        firstTrack.initializeTimeline(self.includeBacking)
        firstTrack.resizeImages(scale)

        scaledPixelHeight = firstTrack.sourceImages["dark"].height()
        self.slotBaseYs = self.buildSlotBaseYs(numMembers, scaledPixelHeight)
        self.slotHeightBase = scaledPixelHeight

        # If the true rendered height still exceeds the usable canvas, recompute once
        totalRequiredHeightTrue = requiredSlots * scaledPixelHeight
        if totalRequiredHeightTrue > canvasHeight:
            scale = (canvasHeight / (imgBaseHeight * requiredSlots)) * 100
            scale = min(scale, maxScale)
            self._memberScale = scale

            firstTrack = TrackItem(
                scale=scale,
                sourceImages={
                    "dark": self.images[firstName]["dark"],
                    "light": self.images[firstName]["light"],
                },
                animations=[],
                parent=self,
                trackMember=firstName,
            )
            firstTrack.initializeTimeline(self.includeBacking)
            firstTrack.resizeImages(scale)

            scaledPixelHeight = firstTrack.sourceImages["dark"].height()
            self.slotHeightBase = scaledPixelHeight
            # slotBaseYs was built from the first-pass (too-tall) height above;
            # without rebuilding it here, members render at this smaller,
            # corrected scale but still get placed at the wider first-pass
            # spacing, leaving gaps between them.
            self.slotBaseYs = self.buildSlotBaseYs(numMembers, scaledPixelHeight)

        # Build all members using dense internal slots
        for denseSlot, memberName in enumerate(groupMembers):
            if memberName == firstName:
                trackItem = firstTrack
            else:
                trackItem = TrackItem(
                    scale=scale,
                    sourceImages={
                        "dark": self.images[memberName]["dark"],
                        "light": self.images[memberName]["light"],
                    },
                    animations=[],
                    parent=self,
                    trackMember=memberName,
                )
                trackItem.initializeTimeline(self.includeBacking)
                trackItem.resizeImages(scale)

                h = trackItem.sourceImages["dark"].height()
                if h != scaledPixelHeight:
                    print(f"WARNING: {memberName} resized height {h} != {scaledPixelHeight}")

            # Dense slots for swap logic
            self.slotMap[memberName] = denseSlot
            trackItem.currentSlotIndex = denseSlot

            # Shift visually by layoutStartSlot
            y = self.slotBaseYs[denseSlot]

            imageId = self.canvas.create_image(
                0, y,
                image=trackItem.sourceImages["dark"],
                anchor="nw",
                tags="member"
            )
            trackItem.setImageId(imageId)
            trackItem.initializeProgressBar()

            self.memberImages[memberName] = trackItem
            self.memberImageIds[memberName] = imageId
            memberTimes.append(trackItem.timeline[len(self.chunks) - 1])

        maxTime = max(memberTimes) if memberTimes else 0.0
        for trackItem in self.memberImages.values():
            trackItem.setMaxTime(maxTime)
     
    def updateLabelMarkersDict(self):
        """
        Rebuild labelMarkers from self.labels (source of truth) + stray markers.
        Avoid double-adding stray markers that sit on committed label boundaries.
        """
        if hasattr(self, "uiHidden") and self.uiHidden:
            return
        
        self.labelMarkers = {}
        chunksInView = self.zoomManager.currentChunksInView

        def add(markerType, chunkIndex, labelKey=None):
            sectionIndex = chunkIndex // chunksInView
            self.labelMarkers.setdefault(sectionIndex, []).append((markerType, chunkIndex, labelKey))

        # 1) Committed labels + record their boundaries, keyed by the exact
        # label they belong to so overlapping boundaries stay disambiguated.
        for lab in self.labels:
            if len(lab) < 3:
                continue
            startChunk, endChunk = lab[1], lab[2]
            labelKey = self._labelKey(lab)
            add("start", startChunk, labelKey)
            add("end", endChunk, labelKey)

        # 2) Pending / stray markers: only the counts NOT already accounted
        # for by a committed label (multiset-safe, unlike a plain set lookup,
        # so a stray point sharing a chunk with a committed boundary still
        # gets its own marker drawn instead of silently vanishing).
        unsaved_starts, unsaved_ends = self.getUnsavedPoints()
        for chunkIndex in unsaved_starts:
            add("start", chunkIndex, None)
        for chunkIndex in unsaved_ends:
            add("end", chunkIndex, None)

        self.drawLabelMarkers(self.currentSectionIndex)
        
    def loadSavedLabels(self):
        """Load saved labels from a JSON file and update markers"""
        labelFilePath = f"./saved_labels/{self.selectedGroup}/{self.songName}_labels.json"
        
        if not os.path.exists(labelFilePath):
            print(f"No saved labels found at {labelFilePath}.") 
            return []
        
        # Load json file
        try:
            with open(labelFilePath, "r") as file:
                savedLabels = json.load(file)
                
                for label in savedLabels:
                    start = label[1]
                    end = label[2]
                    self.startPoints.append(start)
                    self.endPoints.append(end)
                    
                # Update startPoints, endPoints, and markers
                self.updateLabelMarkersDict()
                self.drawLabelMarkers(self.currentSectionIndex)
                
                self.canvas.update()
                self.root.update_idletasks()
                return savedLabels
        except Exception as e:
            print(f"Error loading labels from {labelFilePath}: {e}")
            return []
            
    # end loadSavedLabels        
    
    def progressBarValueToTime(self, value):
        """Convert progress bar value to actual song time"""
        visibleDuration = self.zoomManager.currentChunksInView * self.chunk_duration
        return (self.currentSectionIndex * visibleDuration) + (value * self.chunk_duration)
    
    def timeToProgressBarValue(self, timeMs):
        """Convert actual song time to progress bar value."""
        visibleDuration = self.zoomManager.currentChunksInView * self.chunk_duration
        self.currentSectionIndex = timeMs // visibleDuration
        localTimeMs = timeMs % visibleDuration
        return localTimeMs // self.chunk_duration
    
    # Works properly
    def updateProgressBarHandle(self, timeMs): 
        """Update the progress bar handle position based on the current time."""
        visibleDuration = self.zoomManager.currentChunksInView * self.chunk_duration
        totalDuration = len(self.chunks) * self.chunk_duration
        
        if visibleDuration <= 0 or totalDuration <= 0:
            return
            
        eps = 1e-6
        maxTime = max(0.0, totalDuration - eps)
        if timeMs >= maxTime:
            timeMs = maxTime
        elif timeMs < 0:
            timeMs = 0.0
            
        maxSectionIndex = int(maxTime // visibleDuration)
        newPlayheadSection = int(timeMs // visibleDuration)
        if newPlayheadSection > maxSectionIndex:
            newPlayheadSection = maxSectionIndex
        elif newPlayheadSection < 0:
            newPlayheadSection = 0
        
        oldPlayheadSection = self.progressBarHandle.currentSectionIndex
        viewSection = self.currentSectionIndex
        
        # update playhead section always
        self.progressBarHandle.currentSectionIndex = newPlayheadSection

        # "sticky follow": only advance the view if the user was following BEFORE the boundary change
        if newPlayheadSection != oldPlayheadSection:
            if viewSection == oldPlayheadSection:
                self.currentSectionIndex = newPlayheadSection
                self.drawLabelMarkers(self.currentSectionIndex)
                self.drawTimeMarkers()
            else:
                # user browsed away, do not jump view
                pass

        # compute x within the playhead section
        timeInSection = timeMs - (newPlayheadSection * visibleDuration)
        progressRatio = (timeInSection / visibleDuration) if visibleDuration > 0 else 0.0
        x = progressRatio * self.progressBarWidth
        
        if x < 0:
            x = 0.0
        elif x > self.progressBarWidth:
            x = float(self.progressBarWidth)

        # show/hide handle based on whether view matches playhead
        self.progressBarHandle.move(x, self.currentSectionIndex)
        self.previousX = x
    
    # Works properly
    def onDragHandle(self, event):
        """Handle dragging progress bar handle"""
        # Constrict x to bounds of progress bar
        x = max(0, min(event.x, self.progressBarWidth))
        self.progressBarHandle.jump(x, self.currentSectionIndex)
        
        self.clock.suspendForScrub()
        if hasattr(self, "videoTrackItem"):
            self.videoTrackItem.pause()
        
        visibleDuration = self.zoomManager.currentChunksInView * self.chunk_duration
        
        progressRatio = x / self.progressBarWidth
        #print(f"Current progressRatio: {progressRatio }")
        newTimeMs = int(visibleDuration * (self.currentSectionIndex + progressRatio))
        self.currentChunkIndex = min(
            int(newTimeMs / self.chunk_duration),
            len(self.chunks) - 1
        )       
        self.updateChunkIndexDisplay(self.currentChunkIndex)
        self.updateProgressBarHandle(newTimeMs)
        self.updateDisplayedTime(newTimeMs)
        
        if hasattr(self, "videoTrackItem"):
            # Live drag preview, not a resume — audio is intentionally left
            # paused at the pre-drag position until release, so don't let the
            # decode thread resync its pacing to that stale clock (see
            # VideoTrackItem.seek's resync param).
            self.videoTrackItem.seek(newTimeMs, resync=False)

        self.isManualUpdate = True
        
    def updateProgressBar(self):
        """Redraw progress bar based on visible range"""
        playbackTime = self.clock.currentMs()
        self.updateLabelMarkersDict()
        self.updateProgressBarHandle(playbackTime)
                    
    def drawTimeMarkers(self):
        """Draw time markers for current section"""
        if not self.canvas.winfo_exists():
            return  # window was closed before this queued step ran
        if hasattr(self, "uiHidden") and self.uiHidden:
            return  # Skip drawing if UI is hidden
        self.canvas.delete("time_marker")
        
        visibleDuration = self.zoomManager.currentChunksInView * self.chunk_duration
        # Determines start of current section
        startTimeMs = self.currentSectionIndex * visibleDuration
        
        progressBarX = self.progressBarCanvas.winfo_x()
        progressBarY = self.progressBarCanvas.winfo_y()
        progressBarWidth = self.progressBarWidth  # Use the updated width
        markerIntervalMs = visibleDuration // 10  # Interval in milliseconds

        for i in range(11):
            # Calculate x position and time
            x = progressBarX + (i / 10) * progressBarWidth
            timeMs = startTimeMs + (i * markerIntervalMs)
            minutes = timeMs // 60000
            seconds = (timeMs % 60000) // 1000
            milliseconds = round((timeMs % 1000) / 10)

            if milliseconds == 100:  # Handle overflow
                seconds += 1
                milliseconds -= 100
            if seconds == 60:  # Handle minute overflow
                minutes += 1
                seconds = 0

            # Draw the time marker line
            self.canvas.create_line(
                x, progressBarY - (50 * self.scaleY),
                x, progressBarY,
                fill="gray",
                tags="time_marker"
            )
            # Draw the timestamp
            timestamp = f"{seconds:02}:{milliseconds:02}" if minutes == 0 else f"{minutes:01}:{seconds:02}:{milliseconds:02}"
            self.canvas.create_text(
                x,
                progressBarY - (60 * self.scaleY),
                text=timestamp,
                fill="blue",
                font=("Arial", 8),
                tags="time_marker"
            )
            
    def getMemberColor(self, name, forLyrics=False):
        for member in self.members:
            if member['name'] == name:
                base = member["color"]
                if forLyrics:
                    return ensureReadableOnBackground(base, bgHex="#ffffff", minContrast=3.0)
                else:
                    return base
        return None
    # end getMemberColor
    
    def createLabelsFromPredictions(self, detectionResults):
        """
        Build self.labels from a list of per-chunk predictions (multi-head).

        detectionResults: list[dict]
        Each element corresponds to a 40 ms chunk and has:
            {
            "main":    List[str],  # member name or [] for silence
            "harmony": List[str],  # member names (can be empty)
            "adlib":   List[str],  # member names (can be empty)
            }

        Rules:
        - "" (blank main) is treated as silence.
        - For each member and each contiguous segment of activity, create:
            [member, startChunk, endChunk, isLead, isAdlib]
        where:
            isLead  = True  if segment is from the main head
            isAdlib = True  if segment is from the ad-lib head
            harmony = isLead == False and isAdlib == False
        - Avoid double-counting roles: if a member appears in multiple heads
        in the same chunk, we enforce a precedence:
            main > adlib > harmony
        so each member has at most one role per chunk.
        """
        def addNewLabel():
            if endChunk >= segStart:
                isLead = (segRole == "main")
                isAdlib = (segRole == "adlib")
                self.startPoints.append(segStart)
                self.endPoints.append(endChunk)
                labels.append([member, segStart, endChunk, isLead, isAdlib])
                
        if not detectionResults:
            return []
    
        # all known members from self.members
        memberNames = [m['name'] for m in self.members]
        numChunks = len(detectionResults)
        
        self.startPoints = []
        self.endPoints = []
        
        # For each member, we will store a per-chunk role:
        # "main", "harmony", "adlib", or "none"
        memberRoles = {member: ["none"] * numChunks for member in memberNames}
        
        # ---- 1) Fill memberRoles with per-chunk roles (no overlaps per member) ----
        for i, frame in enumerate(detectionResults):
            main_names = set(frame.get("main", []) or []) 
            harm_names = set(frame.get("harmony", []) or [])
            adlib_names = set(frame.get("adlib", []) or [])

            # Prevent cross-head duplicates:

            # If someone shows up in both harmony and adlib (shouldn't normally),
            # prefer adlib over harmony.
            both = harm_names & adlib_names
            if both:
                harm_names -= both  # keep them only in adlib_names

            for member in memberNames:
                role = "none"
                if member in main_names:
                    role = "main"
                elif member in adlib_names:
                    role = "adlib"
                elif member in harm_names:
                    role = "harmony"
                memberRoles[member][i] = role
        
        # ---- 2) Convert per-member roles into contiguous segments with flags ----
        labels = []    
        
        for member in memberNames:
            inSegment = False
            segStart = None
            segRole = None
            
            roles = memberRoles[member]
            
            for i, role in enumerate(roles):
                if role != "none":
                    if not inSegment:
                        # Start new segment
                        inSegment = True
                        segStart = i
                        segRole = role
                    elif role != segRole:
                        # Role changed -> close previous segment, start new one
                        endChunk = i - 1
                        if endChunk >= segStart:
                            isLead = (segRole == "main")
                            isAdlib = (segRole == "adlib")
                            self.startPoints.append(segStart)
                            self.endPoints.append(endChunk)
                            labels.append([member, segStart, endChunk, isLead, isAdlib])
                        
                        segStart = i
                        segRole = role
                else:
                    if inSegment:
                        # Close previous segment
                        endChunk = i - 1
                        addNewLabel()
                        inSegment = False
                        segStart = None
                        segRole = None
                            
        if inSegment and segStart is not None:
            endChunk = numChunks - 1
            addNewLabel()                
               
        # Sort labels by start chunk for consistency
        labels.sort(key=lambda lab: lab[1])
        
        return labels
    
    def onLabelsChanged(self):
        # 1) keep marker state sane
        self._syncPointsFromLabels()
        self._recomputeOpenStartChunk()

        # 2) make sure geometry is valid for x/y math
        self.root.update_idletasks()

        # 3) boundary markers
        self.updateLabelMarkersDict()

        # 4) a label committed for a member not currently on screen (or the
        # last label for a visible member just got removed) should
        # add/remove them and re-max the scale for the new count
        self.refreshVisibleMembersFromLabels()
        
    def showAddLabelsMenu(self, event=None):
        menu = AddLabelsMenu(self)  
        menu.show()
        
    def _getCircleImages(self, selectedMembers):
        circleImages = [
            self.images[member]["circle"]
            for member in selectedMembers
            if member in self.images and "circle" in self.images[member]
        ]
        
        return circleImages

    def rebuildLyricsAnimations(self):
        # Clear runtime structures
        self.startEvents = {}
        self.activeLyricIds = set()

        # Clear all lyric animations/cursors
        for lb in self.lyrics.values():
            lb.animations = []
            if hasattr(lb, "resetAnimCursor"):
                lb.resetAnimCursor()

        # Rebuild startEvents from lyrics dict
        # startEvents[chunk] = [lyricId, ...]
        startEvents = {}
        for lid, lb in self.lyrics.items():
            # A lead-in before the song's first chunk (label at 6 - 11 = -5) still starts at chunk 0: renderLyrics walks
            # chunks from 0, so a negative key would never fire.
            startEvents.setdefault(max(0, lb.startChunk), []).append(lid)
        self.startEvents = startEvents

        # Now rebuild the stacking/push-down logic in chronological order.
        # We simulate “building” from earliest to latest.
        sortedIds = sorted(self.lyrics.keys(), key=lambda lid: self.lyrics[lid].startChunk)
        self._buildActiveLyricIds = []  # ordered list of ids already placed

        def getActiveLyricBoxesAtChunk_builder(_chunk, excludeLyricId=None):
            # during rebuild, “active” means “already inserted before this lyric”
            return [
                self.lyrics[lid]
                for lid in self._buildActiveLyricIds
                if lid != excludeLyricId and lid in self.lyrics and not getattr(self.lyrics[lid], "isAdLib", False)
            ]

        # Temporarily expose the builder method expected by LyricBox.initializeLyricPosition
        self.getActiveLyricBoxesAtChunk = getActiveLyricBoxesAtChunk_builder

        for lid in sortedIds:
            lb = self.lyrics[lid]
            
            if not lb.isAdLib:
                lb.initializeLyricPosition()
                self._buildActiveLyricIds.append(lid)
            else:
                lb.rebuildAdLibAnimation()
    
    def disableRootKeybinds(self):
        """
        Temporarily unbind all root-level keybindings while user is typing.

        Reentrant: the Lyrics Manager, the Lyric Editor form (which can be
        opened FROM WITHIN the Lyrics Manager) and the Add Labels menu each
        call this independently. A plain unbind/bind pair would let the inner
        dialog's close re-enable shortcuts and zoom while the outer dialog is
        still open and modal - a depth counter (mirroring VideoTrackItem's
        setUiBusy) keeps each caller's disable/enable independent so keybinds
        only actually come back once every nested caller has re-enabled them.
        """
        self._keybindDisableDepth = getattr(self, "_keybindDisableDepth", 0) + 1
        if self._keybindDisableDepth > 1:
            return

        self.canvas.unbind("<Button-1>")
        self.canvas.unbind("<KeyPress-a>")
        self.canvas.unbind("<KeyPress-d>")
        self.canvas.unbind("<KeyPress-s>")
        self.canvas.unbind("<KeyPress-q>")
        self.canvas.unbind("<KeyPress-w>")
        self.canvas.unbind("<KeyPress-p>")
        self.canvas.unbind("<KeyPress-l>")
        self.canvas.unbind("<KeyPress-k>")
        self.canvas.unbind("<KeyPress-x>")
        self.canvas.unbind("<KeyPress-v>")
        self.canvas.unbind("<Return>")
        self.canvas.unbind(f"<{MOD_KEY}-z>")
        for sequence in REDO_SEQUENCES:
            self.canvas.unbind(sequence)
        self.canvas.unbind(f"<{MOD_KEY}-r>")
        self.canvas.unbind(f"<{MOD_KEY}-g>")
        # Add these to prevent volume changes while typing
        self.root.unbind("<KeyPress-plus>")
        self.root.unbind("<KeyPress-equal>")
        self.root.unbind("<KeyPress-minus>")
        self.root.unbind_all("<space>")
        self.zoomManager.disableScrollZoom(self.root)

    def enableRootKeybinds(self):
        """
        Rebind all root-level keybindings after a modal dialog is closed.

        Reentrant counterpart to disableRootKeybinds(): only actually rebinds
        once the depth counter drops back to zero, i.e. every nested caller
        (Lyrics Manager + a Lyric Editor form opened from within it, etc.)
        has released its own disable.
        """
        self._keybindDisableDepth = max(0, getattr(self, "_keybindDisableDepth", 0) - 1)
        if self._keybindDisableDepth > 0:
            return

        # Drag / release for markers on the main canvas
        self.canvas.bind("<ButtonPress-1>", self.onMarkerClick)
        self.canvas.bind("<B1-Motion>", self.onMarkerMotion)
        self.canvas.bind("<ButtonRelease-1>", self.onMarkerRelease)
        self.canvas.bind("<Button-3>", self.onLyricRightClick)
        
        self.canvas.bind("<KeyPress-a>", self.moveMarkerLeft)
        self.canvas.bind("<KeyPress-d>", self.moveMarkerRight)
        self.canvas.bind("<Return>", self.updateLabelInJSON)
        self.canvas.bind("<KeyPress-e>", self.showAddLabelsMenu)
        self.canvas.bind("<KeyPress-q>", self.addStartPoint)
        self.canvas.bind("<KeyPress-w>", self.addEndPoint)
        self.canvas.bind("<KeyPress-p>", self.togglePanelVisibility)
        self.canvas.bind("<KeyPress-l>", self.lyricsEditor.openLyricsEditorMenu)
        self.canvas.bind("<KeyPress-k>", self.toggleKaraoke)
        self.root.bind_all("<space>", self.togglePlayPause)
        self.root.bind("<KeyPress-v>", self.toggleAudioMode)
        
        self.canvas.bind("<Shift-L>", lambda e: self.toggleLeadBacking("lead", e))
        self.canvas.bind("<Shift-B>", lambda e: self.toggleLeadBacking("back", e))
        self.canvas.bind("<Shift-P>", self.togglePanMode)
        
        # split current label at current chunk
        self.canvas.bind("<KeyPress-x>", self.handleSplitGapKey)
        self.canvas.bind("<Escape>", self.cancelSplitGap)
        self.canvas.bind(f"<{MOD_KEY}-r>", lambda event: self.countBacking(switch=False))
        self.root.bind(f"<{MOD_KEY}-g>", self.startExportVideo)
        
        self.root.bind("<KeyPress-plus>", self.increaseVolume)
        self.root.bind("<KeyPress-equal>", self.increaseVolume) # Catch the key without shift
        self.root.bind("<KeyPress-minus>", self.decreaseVolume)
        
        # Undo / Redo
        self.canvas.bind(f"<{MOD_KEY}-z>", self.undo)
        for sequence in REDO_SEQUENCES:
            self.canvas.bind(sequence, self.redo)
        self.zoomManager.enableScrollZoom(self.root)
     
    def togglePanelVisibility(self, event=None):
        # visible should be the opposite of hidden
        shouldShow = not self.lineDistPanel._placed
        self.setPanelVisibility(shouldShow)

        if shouldShow:
            self.timeDisplayLabel.place_forget()
        else:
            self.timeDisplayLabel.place(relx=0.5, rely=0.95, anchor="center")


    def setPanelVisibility(self, isVisible: bool):
        if isVisible:
            self.lineDistPanel.show()   # or self.lineDistPanel.show() if you want spin
        else:
            self.lineDistPanel.hide()
        
    def loadLyricsFromFile(self):
        """Loads lyrics from a JSON file and adds them to self.lyrics."""
        lyricsFilePath = f"./saved_labels/{self.selectedGroup}/{self.songName}_lyrics.json"

        if not os.path.exists(lyricsFilePath):
            print(f"Lyrics file not found: {lyricsFilePath}")
            return

        lyricsData = self.lyricsEditor._loadAndMigrateLyricsJsonList()

        for lyric in lyricsData:
            self.lyrics[lyric["lyricId"]] = self.makeLyricBoxFromEntry(lyric)

        self.attachKaraokeTiming(lyricsData)

    def makeLyricBoxFromEntry(self, lyric):
        """A LyricBox for one saved lyrics.json entry (initial load and undo/redo restore)."""
        memberName = lyric["memberName"]
        circleImages = self._getCircleImages(memberName)
        return LyricBox(canvas=self.canvas, parent=self, memberNames=memberName, circleImages=circleImages, koreanLyric=lyric.get("korean", ""), romanization=lyric.get("romanization", ""), englishTrans=lyric.get("english", ""), startChunk=lyric["startChunk"], language=lyric["language"], lyricId=lyric["lyricId"], isAdLib=lyric.get("isAdLib", False), adLibDuration=lyric.get("adLibDuration", 50), linkedLabel=lyric.get("linkedLabel"), splitHyphens=bool(lyric.get("splitHyphens", False)))

    def _lyricIdAtCanvasPoint(self, x, y):
        """Id of the visible lyric box under a canvas point (topmost wins), or None."""
        owner = {item: lid for lid, box in self.lyrics.items() if box.isVisible for item in box.textItems}
        for item in reversed(self.canvas.find_overlapping(x - 2, y - 2, x + 2, y + 2)):
            if item in owner:
                return owner[item]
        return None

    def onLyricRightClick(self, event):
        lyricId = self._lyricIdAtCanvasPoint(event.x, event.y)
        if lyricId is None:
            return
        menu = tk.Menu(self.root, tearoff=0)
        menu.add_command(label="Tap along / edit timing...", command=lambda: self.openTapAlongForLyric(lyricId))
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()

    def openTapAlongForLyric(self, lyricId):
        """Open the tap-along / timing editor (the flashcard window's dialog) for one lyric of this song, in any
        language. It works from the saved files, so a lyric added a moment ago is fine; when the window closes the
        lyric's new timing is reloaded (reloadLyricAfterTap)."""
        from core import line_timing
        from core.label_runs import resolveAllSpans
        from core.lyric_text import stripAll
        from core.song_stats import loadRawLabels
        from gui.vocab_review_launcher import openTapAlongWindow

        entries = self.lyricsEditor._loadAndMigrateLyricsJsonList()
        index = next((i for i, e in enumerate(entries) if e.get("lyricId") == lyricId), None)
        if index is None:
            messagebox.showinfo("Tap along", "This lyric is not saved yet.", parent=self.root)
            return
        span = resolveAllSpans(loadRawLabels(self.selectedGroup, self.songName), entries).get(index)
        if not span or span[1] is None or span[1] <= span[0]:
            messagebox.showinfo(
                "Tap along",
                "This lyric has no audio span to tap along to. Link it to a label (or give it labels for its singer) first.",
                parent=self.root)
            return
        entry = entries[index]
        names = entry.get("memberName")
        singers = names if isinstance(names, list) else ([names] if names else [])
        if self.isPlaying and not self.isPaused:
            self.pause()        # the tap window plays the clip itself
        request = {
            "language": entry.get("language") or "English",
            "occurrence": {
                "group": self.selectedGroup, "song": self.songName, "startChunk": span[0], "endChunk": span[1],
                "lyricLine": stripAll(line_timing.rawLyric(entry)), "singers": singers, "lyricId": lyricId,
            },
        }
        openTapAlongWindow(self.root, request, onClosed=lambda: self.reloadLyricAfterTap(lyricId))

    def reloadLyricAfterTap(self, lyricId):
        """The tap window may have saved a take or edited the lyric's pause markers (it writes the lyrics file): pull
        the lyric's text back into its box (so a later Tk save cannot overwrite the markers), then recompute timing."""
        # The tap window was a separate program: take the keyboard back (the open lyrics menu, else this window)
        (self.root.grab_current() or self.root).focus_force()
        entries = self.lyricsEditor._loadAndMigrateLyricsJsonList()
        entry = next((e for e in entries if e.get("lyricId") == lyricId), None)
        box = self.lyrics.get(lyricId)
        textChanged = False
        if entry is not None and box is not None:
            for attr, key in (("koreanLyric", "korean"), ("englishTrans", "english"), ("romanization", "romanization")):
                value = entry.get(key, "")
                if getattr(box, attr) != value:
                    setattr(box, attr, value)
                    textChanged = True
        self.attachKaraokeTiming(entries)
        if textChanged:
            self.refreshLyricsLayout()
        else:
            self.renderLyrics(self.currentChunkIndex)

    def toggleKaraoke(self, event=None):
        """Turn the per-word karaoke highlight on/off. From the menu the checkbutton has already flipped karaokeVar; from the
        K key (event is set) we flip it here so the menu's tick follows. Off = lyrics drawn as plain text with no
        per-word items and no per-frame recolouring, which is what lags a music video."""
        if event is not None:
            self.karaokeVar.set(not self.karaokeVar.get())
        self.karaokeEnabled = bool(self.karaokeVar.get())
        for box in self.lyrics.values():
            box.setKaraokeEnabled(self.karaokeEnabled)
        self.renderLyrics(self.currentChunkIndex)
        return "break" if event is not None else None

    def attachKaraokeTiming(self, lyricsData):
        """Cache each lyric box's resolved span and word timing (core.line_timing) for the karaoke highlight. Computed
        once per song load from the saved labels + takes, never per frame or on resize. A failure only costs the
        highlight, never the lyrics."""
        try:
            from core import line_timing
            timings = line_timing.timeSong(self.selectedGroup, self.songName, lyricsData)
        except Exception as exc:
            print(f"Karaoke timing unavailable: {exc}")
            timings = {}
        for lyricId, box in self.lyrics.items():
            found = timings.get(lyricId)
            box.setKaraokeTiming(found["span"] if found else None, found["timing"] if found else None)

    def hideAllLyrics(self, lyricsSurpressed=True):
        """Hides all lyric box objects stored in self.lyrics."""
        self.lyricsSuppressed = lyricsSurpressed
        for _, lyricBox in self.lyrics.items():
            lyricBox.hide()
    
    def unsuppressLyricsAndRefresh(self):
        self.lyricsSuppressed = False
        # reset state so activation works
        if hasattr(self, "activeLyricIds"):
            self.activeLyricIds.clear()
        self.lastChunkSeen = self.currentChunkIndex - 1
        self.renderLyrics(self.currentChunkIndex)
           
    def getActiveLyricBoxesAtChunk(self, chunkIndex, excludeLyricId=None):
        boxes = []
        for lid, lb in self.lyrics.items():
            if lid == excludeLyricId:
                # this is usually the new lyric starting now; skip
                continue
            baseY = lb.getBaseYAt(chunkIndex)
            if baseY is not None:
                boxes.append(lb)
        return boxes
            
    def renderLyrics(self, chunkIndex):
        if self.lyricsSuppressed:
            # Keep them hidden even if renderLyrics is being called every tick
            for lb in self.lyrics.values():
                lb.hide()
            self.lyricsLayerDirty = False
            return
        
        # Activate any new lyrics starting now
        last = getattr(self, "lastChunkSeen", -1)
        if chunkIndex > last:
            for c in range(last + 1, chunkIndex + 1):
                for lid in self.startEvents.get(c, []):
                    self.activeLyricIds.add(lid)
            self.lastChunkSeen = chunkIndex
        elif chunkIndex < last:
            # Seeking backwards / restart: safest is rebuild state
            self.lastChunkSeen = chunkIndex
            # optional: full recompute if you allow backwards seeking during export
            # self.rebuildActiveLyrics(chunkIndex)

        scaleY = getattr(self, "scaleY", 1.0)
        offY = getattr(self, "viewportOffsetY", 0)
        canvasH = self.canvas.winfo_height()

        toRemove = []

        for lid in list(self.activeLyricIds):
            lb = self.lyrics.get(lid)
            if not lb:
                toRemove.append(lid)
                continue

            baseY = lb.getBaseYAt(chunkIndex)
            if baseY is None:
                # not started yet or no timeline -> hide but keep active if you want
                lb.hide()
                continue

            canvasY = offY + baseY * scaleY
            top = canvasY
            isAdLib = getattr(lb, "isAdLib", False)
            if isAdLib:
                # Ad-libs are bottom-anchored and travel upwards: canvasY is the BOTTOM of the block
                # (plus the same 10px margin setAdLibPosition adds).
                heightBase = getattr(lb, "adLibTextHeightBase", None)
                if heightBase is None:
                    heightBase = getattr(lb, "totalHeight", 0) / scaleY

                # Stop tracking only once it has finished its trip off the top
                if baseY <= getattr(lb, "adLibEndYBase", -20):
                    lb.hide()
                    toRemove.append(lid)
                    continue

                bottom = canvasY + lb._pxY(10)
                top = bottom - heightBase * scaleY
            else:
                # Normal lyrics: keep your existing behavior
                bottom = canvasY + lb.totalHeight

            onScreen = (bottom > 0) and (top < canvasH)

            if onScreen:
                lb.show()
                if getattr(lb, "isAdLib", False):
                    lb.setAdLibPosition(baseY)
                else:
                    lb.setPosition(baseY)
                    lb.updateKaraokeForChunk(chunkIndex)
            else:
                lb.hide()
                # If it's below screen for good, you can stop tracking it
                if not isAdLib and top >= canvasH and not getattr(self, "isExportingVideo", False):
                    toRemove.append(lid)
        for lid in toRemove:
            self.activeLyricIds.discard(lid)
        
        self.lyricsLayerDirty = False
        self.enforceCanvasLayering()
        
    def updateCanvasForCurrentPosition(self, chunkIndex):
        """Highlight the corresponding member's image if their voice matches the current time."""
        safeChunkIndex = min(max(chunkIndex, 0), len(self.chunks) - 1)
        
        if self.testOrVideo == "Video":
            membersCurrentlySinging = {}  # member -> (isBacking, isAdlib)

            for label in self.labels:
                member, start, end, isBacking, isAdlib = label
                if start <= safeChunkIndex <= end:
                    membersCurrentlySinging[member] = (isBacking, isAdlib)
                    
            # Update canvas for each member
            for member, trackItem in self.memberImages.items():
                imageId = self.memberImageIds[member]
                trackItem.updateAndDrawTimer(safeChunkIndex)
                if safeChunkIndex > trackItem.lastUpdateChunk:
                    trackItem.switchImage("clear")
                    trackItem.currentRole = "none"
                elif member in membersCurrentlySinging:
                    isBacking, isAdlib = membersCurrentlySinging[member]
                    
                    if not isBacking and not isAdlib:
                        trackItem.currentRole = "main"
                    elif isAdlib:
                        trackItem.currentRole = "adlib"
                    else:
                        trackItem.currentRole = "harmony"
                        
                    trackItem.switchImage("light")
                else:
                    trackItem.switchImage("dark")
                    trackItem.currentRole = "none"
                    
                self.canvas.itemconfig(imageId, image=trackItem.sourceImages[trackItem.currentImageKey]) 
            
            self.renderLyrics(safeChunkIndex)
        else:
            # voiceDetectionResults[chunkIndex] is now a dict with heads
            if self.vocalPresence is not None:
                firstMember, trackItem = list(self.memberImages.items())[0]
                imageId = self.memberImageIds[firstMember]
                if self.vocalPresence[safeChunkIndex] == 0:
                    trackItem.switchImage("light")
                    trackItem.currentRole = "main"
                else:
                    trackItem.switchImage("dark")
                    trackItem.currentRole = "none"
                    
                self.canvas.itemconfig(imageId, image=trackItem.sourceImages[trackItem.currentImageKey])
            
        self.canvas.update_idletasks()
    # end
    
    def updateMemberTestingCanvas(self, chunkIndex):
        frameRoles = self.voiceDetectionResults[chunkIndex] if self.voiceDetectionResults else {}
            
            # main is a single name or ""
        main_names = frameRoles.get("main", []) or []
        # harmony/adlib are lists
        harmony_names = frameRoles.get("harmony", []) or []
        adlib_names = frameRoles.get("adlib", []) or []

        # ✅ Update each member's image based on detection
        for member, trackItem in self.memberImages.items():
            imageId = self.memberImageIds[member]
            trackItem.updateAndDrawTimer(chunkIndex)
            
            if member in main_names:
                role = "main"
            elif member in harmony_names:
                role = "harmony"
            elif member in adlib_names:
                role = "adlib"
            else:
                role = "none"
                
            trackItem.currentRole = role
            
            if role == "none":
                trackItem.switchImage("dark")
            else:
                trackItem.switchImage("light")

            self.canvas.itemconfig(imageId, image=trackItem.sourceImages[trackItem.currentImageKey])
    
    def _restartAudioAtTime(self, newTimeMs):
        self.clock.seekTo(newTimeMs)
        self.isManualUpdate = False  # you're done seeking
    
    def onProgressBarClick(self, event):
        self.isManualUpdate = True
    
    # Fix conflict with onDragHandle
    def onProgressBarRelease(self, event):
        """Unset manual update flag when user stops interacting with the progress bar."""
        x = max(0, min(event.x, self.progressBarWidth))  # Constrain x within the canvas bounds
        self.progressBarHandle.jump(x, self.currentSectionIndex)
        # Calculate the new start chunk based on the handle's x position
        visibleDuration = self.zoomManager.currentChunksInView * self.chunk_duration
        progressRatio = x / self.progressBarWidth
        newTimeMs = int(visibleDuration * (self.currentSectionIndex + progressRatio))
        
        # Updates the chunk index
        newChunkIndex = min(
            int(newTimeMs // self.chunk_duration),
            len(self.chunks) - 1
        )
        self.seekToChunk(newChunkIndex)
        self.updateChunkIndexDisplay(self.currentChunkIndex)
        # print(f"Released at {newTimeMs}")
        
        self.updateCurrentTime(newTimeMs)
        # self.updateProgressBarHandle(newTimeMs)
        # Restart playback at the new position => This is normal
        self._restartAudioAtTime(newTimeMs)
        if hasattr(self, "videoTrackItem"):
            self.videoTrackItem.seek(newTimeMs)

        if not self.isPaused:
            self.playWithSavedResults(newTimeMs) # Annoying issue
            # playWithSavedResults() just started/resumed audio (isPlaying is
            # now True) - the video was only seek()'d above, never told to
            # play, so without this it sits frozen on the scrubbed-to frame
            # while audio and the timeline keep moving. This also covers
            # scrubbing before Space/Play has ever been pressed, since
            # isPaused starts False.
            if hasattr(self, "videoTrackItem"):
                self.videoTrackItem.play()
        # Sync music playback with the new chunk index
      
    def resetLyricsToChunk(self, chunkIndex: int):
        # 1) Hide everything immediately (prevents the “stacking on top” visual garbage)
        for lb in self.lyrics.values():
            lb.hide()

        # 2) Reset active set
        self.activeLyricIds = set()

        # 3) Reset each lyric’s animation cursor so getBaseYAt works when time moves backwards
        for lb in self.lyrics.values():
            lb.resetAnimCursor()

        # 4) Rebuild which lyrics should be “active” at this chunk.
        # Rule of thumb: anything with startChunk <= chunkIndex is eligible to be active.
        # (renderLyrics will still hide it if it’s off-screen.)
        for lid, lb in self.lyrics.items():
            if lb.startChunk <= chunkIndex:
                self.activeLyricIds.add(lid)
      
    def resetLyricsToChunkStart(self, chunkIndex: int):
        """Video export's baseline reset (gui/VideoTrack.py _resetExportUiToChunk). The export called this name but it did
        not exist, so every export died with an AttributeError before its first frame; it is the same reset as
        resetLyricsToChunk (canvas items are kept)."""
        self.resetLyricsToChunk(chunkIndex)

    def seekToChunk(self, newChunkIndex):
        # reset per-lyric cursors so getBaseYAt works from scratch at this chunk
        self.currentChunkIndex = newChunkIndex

        self.resetLyricsToChunk(self.currentChunkIndex)

        # render immediately at the new chunk
        self.renderLyrics(self.currentChunkIndex)
        
    def moveBackwardByChunks(self, event):
        """Move backward by five frames."""
        currentTime = int(time.time() * 1000)
        if currentTime - self.lastKeyPressTime < 250: return
        
        self.lastKeyPressTime = currentTime
        
        self._nudgeByMs(-5000)

    def moveForwardByChunks(self, event):
        """Move forward by five seconds."""
        currentTime = int(time.time() * 1000)
        if currentTime - self.lastKeyPressTime < 250: return

        self.lastKeyPressTime = currentTime
        self._nudgeByMs(5000)

    def _nudgeByMs(self, deltaMs):
        newPlaybackTime = max(0, min(self.totalDurationMs, self.clock.currentMs() + deltaMs))
        self.clock.seekTo(newPlaybackTime)
        self.currentChunkIndex = min(int(newPlaybackTime / self.chunk_duration), len(self.chunks) - 1)
        self.updateProgressBar()
        self.updateCanvasForCurrentPosition()
        if hasattr(self, "videoTrackItem") and self.videoTrackItem:
            self.videoTrackItem.seek(newPlaybackTime)
    
    def getLabels(self):
        matchedPoints = []

        sortedStartPoints = sorted(self.startPoints)
        sortedEndPoints = sorted(self.endPoints)

        startCounts = Counter(sortedStartPoints)
        endCounts = Counter(sortedEndPoints)

        # Pairs that exist in real labels (regardless of member)
        realPairs = set()

        # Step 1) Add all real labels (allow same (start,end) with different members)
        for label in self.labels:
            member, labelStart, labelEnd = label[:3]
            isBacking = label[3] if len(label) > 3 else False
            isAdLib = label[4] if len(label) > 4 else False

            matchedPoints.append((member, labelStart, labelEnd, isBacking, isAdLib))
            realPairs.add((labelStart, labelEnd))

            # Consume one start/end marker occurrence per label instance
            if startCounts[labelStart] > 0:
                startCounts[labelStart] -= 1
            if endCounts[labelEnd] > 0:
                endCounts[labelEnd] -= 1

        remainingStarts = sorted([s for s, c in startCounts.items() for _ in range(c)])
        remainingEnds = sorted([e for e, c in endCounts.items() for _ in range(c)])

        # Step 2) Pair leftover markers into placeholder labels (None member)
        endIdx = 0
        for startPoint in remainingStarts:
            while endIdx < len(remainingEnds) and remainingEnds[endIdx] <= startPoint:
                endIdx += 1
            if endIdx >= len(remainingEnds):
                break

            endPoint = remainingEnds[endIdx]
            endIdx += 1

            # IMPORTANT: only prevent placeholders that duplicate an existing real pair
            if (startPoint, endPoint) in realPairs:
                continue

            matchedPoints.append((None, startPoint, endPoint, False, False))
            # no need to track placeholder pairs unless you can generate same placeholder twice

        # Stable sort:
        # - by start
        # - then end
        # - then real labels before placeholders
        matchedPoints.sort(key=lambda x: (x[1], x[2], 1 if x[0] is None else 0))
        return matchedPoints

    # Helper function to check if chunk is in any area
    def isInStartOrEnd(self):
        if self.currentChunkIndex in self.startPoints or self.currentChunkIndex in self.endPoints:
            return True
        
        return False
    # End isInStartOrEnd
    
    def togglePlayPause(self, event=None):
        if getattr(self, "_keybindDisableDepth", 0) > 0:
            return  # a dialog is open
        if self.isPlaying and not self.isPaused:
            self.pause()
        else:
            self.play()
    
    def updateDisplayedTime(self, timeMs):
        """Update time display based on milliseconds"""
        minutes = timeMs // 60000
        seconds = (timeMs % 60000) // 1000
        milliseconds = timeMs % 1000
        self.timeDisplayVar.set(f"{minutes:02}:{seconds:02}.{milliseconds:03}")
    
    def _syncPointsFromLabels(self):
        # Rescue the floating points before we wipe the arrays
        unsaved_starts, unsaved_ends = self.getUnsavedPoints()
        
        self.startPoints = []
        self.endPoints = []
        for lab in self.labels:
            if len(lab) < 3:
                continue
            self.startPoints.append(lab[1])
            self.endPoints.append(lab[2])
            
        self.startPoints.extend(unsaved_starts)
        self.endPoints.extend(unsaved_ends)

        # you just committed, so no “open” marker should remain
        self.openStartChunk = None
    
    def _recomputeOpenStartChunk(self):
        """
        Recompute openStartChunk from current marker lists.
        This keeps the gate sane after deletes/undo/reset/etc.
        """
        if len(self.startPoints) > len(self.endPoints):
            # treat the most recently added start as the open one
            self.openStartChunk = self.startPoints[-1] if self.startPoints else None
        else:
            self.openStartChunk = None

    def addStartPoint(self, event=None):
        """
        Set a new start point at the current chunk index.
        Saves the current state to the undo history prior to adding the point.
        """
        if self.openStartChunk is not None or len(self.startPoints) > len(self.endPoints):
            self.showStatus(
                "You already have an open start point. Add an end point first.",
                level="warn"
            )
            return

        # Grab unsaved points before mutating the arrays
        unsaved_starts, unsaved_ends = self.getUnsavedPoints()
        self.history_manager.pushUndoState(
            labels=self.labels,
            unsaved_starts=unsaved_starts,
            unsaved_ends=unsaved_ends,
            description="add start marker"
        )

        self.startPoints.append(self.currentChunkIndex)
        self.openStartChunk = self.currentChunkIndex
        self.addMarkerToSection(self.currentChunkIndex, "start")

        self.showStatus(
            f"Start point set at chunk {self.currentChunkIndex}.",
            level="info"
        )

    def addEndPoint(self, event=None):
        """
        Set a new end point at the current chunk index.
        Saves the current state to the undo history prior to adding the point.
        """
        if self.openStartChunk is None and len(self.startPoints) <= len(self.endPoints):
            self.showStatus(
                "You need to add a start point before adding an end point.",
                level="warn"
            )
            return

        if self.openStartChunk == self.currentChunkIndex:
            self.showStatus(
                "End point cannot be the same chunk as the start point.",
                level="error"
            )
            return

        # Grab unsaved points before mutating the arrays
        unsaved_starts, unsaved_ends = self.getUnsavedPoints()
        self.history_manager.pushUndoState(
            labels=self.labels,
            unsaved_starts=unsaved_starts,
            unsaved_ends=unsaved_ends,
            description="add end marker"
        )

        self.endPoints.append(self.currentChunkIndex)
        self.addMarkerToSection(self.currentChunkIndex, "end")
        self.openStartChunk = None

        self.showStatus(
            f"End point set at chunk {self.currentChunkIndex}.",
            level="info"
        )
        
    def clearAllMarkers(self):
        """
        Clear all start and end markers from the canvas and reset marker dictionaries.
        """
        self.labelOverlay.hide()
        self.canvas.delete("marker")

        # Reset state
        self.startPointMarkers.clear()
        self.endPointMarkers.clear()
        self.markerIdToLabelKey.clear()

    def _labelKeySortKey(self, labelKey):
        # Stray (unsaved) markers have labelKey=None; sort them after any
        # labeled ones instead of raising a TypeError comparing None to a tuple.
        return (1, "") if labelKey is None else (0, labelKey)

    def _markerColor(self, markerType, labelKey):
        """
        Color a marker by the member it belongs to (when known) so that
        markers stacked at the same chunkIndex are visually distinguishable
        even when they share a start/end time. Falls back to the plain
        green/red default for stray (not-yet-labeled) markers.
        """
        if labelKey is not None:
            member = labelKey[0]
            color = self.labelOverlay.memberColorByName.get(member)
            if color:
                return color
        return self._defaultMarkerColor(markerType)

    def drawLabelMarkers(self, sectionIndex):
        """
        Draw start/end markers for the current section.

        If multiple markers share the same chunkIndex (e.g., start + end at the
        same point, or multiple labels with same boundary), we "stack" them
        vertically so they don't hide each other. Every marker is drawn (no
        stacking cap) so a marker can never become invisible just because
        several others share its chunk.
        """
        self.clearAllMarkers()
        if hasattr(self, "uiHidden") and self.uiHidden:
            return

        if hasattr(self, "labelLaneRenderer") and self.labelLaneRenderer:
            self.labelLaneRenderer.drawSection(sectionIndex, self.progressBarWidth)

        if sectionIndex not in self.labelMarkers:
            return

        # Group markers by chunkIndex for this section
        markersByChunk = {}
        for markerType, chunkIndex, labelKey in self.labelMarkers[sectionIndex]:
            markersByChunk.setdefault(chunkIndex, []).append((markerType, labelKey))

        chunksInView = self.zoomManager.currentChunksInView

        selectedId = self.selectedMarker.get("id") if self.selectedMarker else None

        for chunkIndex, entries in markersByChunk.items():
            relativeX = (
                self.progressBarCanvas.winfo_x()
                + (chunkIndex % chunksInView / chunksInView) * self.progressBarWidth
            )
            x = self.canvas.canvasx(relativeX)
            baseY = self.progressBarCanvas.winfo_y()

            if x < 0 or x > self.canvas.winfo_width():
                continue

            # Stack starts before ends, each group in a stable, deterministic
            # order (by labelKey) so a later incremental restack
            # (restackMarkersAtChunk) lines up with a full redraw instead of
            # shuffling stack positions around.
            starts = sorted(
                (lk for mt, lk in entries if mt == "start"),
                key=self._labelKeySortKey
            )
            ends = sorted(
                (lk for mt, lk in entries if mt == "end"),
                key=self._labelKeySortKey
            )
            orderedEntries = [("start", lk) for lk in starts] + [("end", lk) for lk in ends]

            for stackIndex, (markerType, labelKey) in enumerate(orderedEntries):
                stackOffset = stackIndex * 20
                yTop = baseY - 20 - stackOffset
                yBottom = baseY - stackOffset

                color = self._markerColor(markerType, labelKey)

                markerId = self.canvas.create_line(
                    x, yTop,
                    x, yBottom,
                    fill=color,
                    width=4,
                    arrow=(tk.FIRST if markerType == "start" else tk.LAST),
                    arrowshape=(6, 8, 3),
                    tags=("marker", "start_marker" if markerType == "start" else "end_marker")
                )
                self.canvas.addtag_withtag("ui", markerId)
                self.markerIdToLabelKey[markerId] = labelKey

                # record in multiset dict
                if markerType == "start":
                    ids = self._getMarkerIdsAtChunk(self.startPointMarkers, chunkIndex)
                    ids.append(markerId)
                    self._setMarkerIdsAtChunk(self.startPointMarkers, chunkIndex, ids)
                    self.labelOverlay.bindBoundaryMarker(markerId, chunkIndex, "start")
                else:
                    ids = self._getMarkerIdsAtChunk(self.endPointMarkers, chunkIndex)
                    ids.append(markerId)
                    self._setMarkerIdsAtChunk(self.endPointMarkers, chunkIndex, ids)
                    self.labelOverlay.bindBoundaryMarker(markerId, chunkIndex, "end")

                # apply highlight ONLY if this exact id is selected
                if selectedId is not None and markerId == selectedId:
                    self.canvas.itemconfig(markerId, fill=("turquoise" if markerType == "start" else "pink"))
                    # keep chunk/type consistent after redraw
                    self.selectedMarker["chunkIndex"] = chunkIndex
                    self.selectedMarker["type"] = markerType
    # end drawLabelMarkers
    
    def updateCurrentTime(self, newTimeMs):
        """Update the current time based on the progress bar value."""
        if not self.isManualUpdate: return

        self.clock.seekTo(newTimeMs, resync=False)

        self.skipNextAutoUpdate = True
        self.updateDisplayedTime(newTimeMs)
        self.updateProgressBarHandle(newTimeMs)
        self.updateCanvasForCurrentPosition(int(newTimeMs / self.chunk_duration))
    # end updateCurrentTime
    
    def showSplitGapMarker(self, chunkIndex):
        """
        Draw a temporary purple marker at the given chunk index to indicate
        the start of a split-with-gap.
        """
        # Remove any previous temp marker
        if self.splitGapMarkerId is not None:
            self.canvas.delete(self.splitGapMarkerId)
            self.splitGapMarkerId = None
        
        chunksInView = self.zoomManager.currentChunksInView
        sectionIndex = self.progressBarHandle.currentSectionIndex
        
        # Compute x similar to drawMarkers
        relativeX = (
            self.progressBarCanvas.winfo_x()
            + (chunkIndex % chunksInView / chunksInView) * self.progressBarWidth
        )
        x = self.canvas.canvasx(relativeX)
        y = self.progressBarCanvas.winfo_y()
        
        self.splitGapMarkerId = self.canvas.create_line(
            x, y - 20,
            x, y,
            fill="#c080ff",  # soft purple
            width=3,
            dash=(3, 2)
        )
    
    def clearSplitGapMarker(self):
        """
        Remove the temporary split-gap marker if it exists.
        """
        if self.splitGapMarkerId is not None:
            self.canvas.delete(self.splitGapMarkerId)
            self.splitGapMarkerId = None
    
    def handleSplitGapKey(self, event=None):
        """
        Press X once to mark a spot. Press X again:
          - on the same spot: split the label in two there (first ends and second starts at that chunk)
          - somewhere else: split and leave the stretch in between unlabeled (a breath)
        Esc cancels.
        """
        if not self.splitGapActive:
            self.splitGapActive = True
            self.splitGapStartChunk = self.currentChunkIndex
            self.showSplitGapMarker(self.splitGapStartChunk)
            print(f"[SplitGap] Start set at chunk {self.splitGapStartChunk}. Move to end and press X again, or Esc to cancel.")
            return
        
        # Second X: finish and apply split
        gapStart = self.splitGapStartChunk
        gapEnd = self.currentChunkIndex
        
        # Clear visual marker regardless of outcome
        self.clearSplitGapMarker() 
        
        # Reset mode right away (even if nothing happens)
        self.splitGapActive = False
        self.splitGapStartChunk = None
        
        # Normalize order (user may drag backwards)
        if gapEnd < gapStart:
            gapStart, gapEnd = gapEnd, gapStart
        
        self.performSplitWithGap(gapStart, gapEnd)
        
    def cancelSplitGap(self, event=None):
        """
        Cancel split-gap mode when Esc is pressed.
        """
        if self.splitGapActive:
            print(f"[SplitGap] Canceled (start at chunk {self.splitGapStartChunk} discarded).")
        
        self.splitGapActive = False
        self.splitGapStartChunk = None
        self.clearSplitGapMarker()
        
    def chooseLabelForGap(self, candidates):
        """
        Ask the user which label to split if multiple overlap the gap.
        `candidates` is a list of (index, label) pairs.
        Returns the chosen index in self.labels, or None if canceled.
        """
        if not candidates:
            return None
        
        # Build readable prompt
        lines = []
        for i, (idx, label) in enumerate(candidates):
            member, start, end = label[:3]
            lines.append(f"{i}: {member} [{start} - {end}]")
        
        prompt = "Multiple labels overlap this gap.\n\n" + "\n".join(lines) + \
             "\n\nEnter the number of the label to split (or Cancel):"

        choice = askInteger(
            "Choose label to split",
            prompt,
            minvalue=0,
            maxvalue=len(candidates) - 1
        )
        
        if choice is None:
            print("[SplitGap] User canceled label selection.")
            return None

        chosenIdx = candidates[choice][0]
        return chosenIdx
    
    def performSplitWithGap(self, gapStart, gapEnd):
        """
        Given a gap [gapStart, gapEnd] (inclusive in chunks),
        split one label that fully covers this segment into two labels,
        leaving the gap unlabeled.

        Example:
        label: [Yujin, 0, 100, ...]
        gap:   40..50

        -> [Yujin, 0, 39, ...] and [Yujin, 51, 100, ...]

        If gapStart == gapEnd there is no gap: [Yujin, 0, 100] split at 40
        -> [Yujin, 0, 40] and [Yujin, 40, 100]
        """
        isCut = gapStart == gapEnd
        description = f"split at {gapStart}" if isCut else f"split gap {gapStart}-{gapEnd}"

        # Find labels that fully cover the gap
        candidates = []
        for idx, label in enumerate(self.labels):
            if len(label) < 3:
                continue
            member, start, end = label[:3]
            # a cut must fall inside the label, or one half would be empty
            covers = start < gapStart < end if isCut else (start <= gapStart and end >= gapEnd)
            if covers:
                candidates.append((idx, label))
                
        if not candidates:
            print(f"[SplitGap] No label fully covers gap [{gapStart}, {gapEnd}]. Nothing to split.")
            return
        
        if len(candidates) == 1:
            targetIndex = candidates[0][0]
        else:
            # Ask user which overlapping vocal to modify
            targetIndex = self.chooseLabelForGap(candidates)
            if targetIndex is None:
                return
        
        original = self.labels[targetIndex]
        member, start, end, isBacking, isAdLib = original
        
        # Compute new ranges, leaving a gap
        leftStart = start
        leftEnd = gapStart if isCut else gapStart - 1    # last chunk before the breath
        rightStart = gapEnd if isCut else gapEnd + 1     # first chunk after the breath
        rightEnd = end
        
        newLabels = []
        
        for idx, label in enumerate(self.labels):
            if idx != targetIndex:
                newLabels.append(label)
            else:
                # Replace this label with up to two shorter labels
                if leftEnd >= leftStart:
                    newLabels.append([member, leftStart, leftEnd, isBacking, isAdLib])
                if rightEnd >= rightStart:
                    newLabels.append([member, rightStart, rightEnd, isBacking, isAdLib])
            
        newLabels.sort(key=lambda lab: lab[1])

        print(f"[SplitGap] Split label {original} into:")
        for lab in newLabels:
            if lab[0] == member and (lab[1] >= start and lab[2] <= end):
                print("   ", lab)

        # Capture unsaved points before modifying state
        unsaved_starts, unsaved_ends = self.getUnsavedPoints()
        
        # A lyric linked to the label being split keeps its link: it follows the first half (or the only half left).
        # Its undo step then carries the lyrics too.
        survivor = next((piece for piece in (
            [member, leftStart, leftEnd] if leftEnd >= leftStart else None,
            [member, rightStart, rightEnd] if rightEnd >= rightStart else None) if piece), None)
        linkedLyricsMove = survivor is not None and self.lyricsEditor.hasLinkedLyrics(member, start, end)

        # Save undo snapshot of current state
        self.history_manager.pushUndoState(
            labels=self.labels,
            unsaved_starts=unsaved_starts,
            unsaved_ends=unsaved_ends,
            description=description,
            lyrics=self.lyricsEditor.snapshotEntries() if linkedLyricsMove else None,
        )

        # Construct full state dictionary expected by applyLabelsState
        next_state = {
            "labels": newLabels,
            "unsaved_starts": unsaved_starts,
            "unsaved_ends": unsaved_ends,
            "description": description
        }

        self.applyLabelsState(next_state)

        if linkedLyricsMove:
            _, survivorStart, survivorEnd = survivor
            self.lyricsEditor.resyncLinkedLyrics(member, start, end, survivorStart, survivorEnd)
      
    def applyLabelsState(self, state):
        """
        Replace self.labels with newLabels, rebuild start/end points,
        refresh markers and write labels to JSON.
        """
        # 1. Restore the committed labels
        labelsUnchanged = (self.labels == state.get("labels", []))
        self.labels = copy.deepcopy(state.get("labels", []))
        
        # 2. Extract the floating points from the history snapshot
        historical_unsaved_starts = state.get("unsaved_starts", [])
        historical_unsaved_ends = state.get("unsaved_ends", [])
        
        # 3. CRITICAL FIX: Rebuild the actual arrays your app uses!
        # Combine the committed label boundaries with the historical floating points
        self.startPoints = [l[1] for l in self.labels if len(l) >= 3] + copy.deepcopy(historical_unsaved_starts)
        self.endPoints = [l[2] for l in self.labels if len(l) >= 3] + copy.deepcopy(historical_unsaved_ends)
        
        self._recomputeOpenStartChunk()
        self.onLabelsChanged() 
        
        self.clipManager.rebuild(self.labels, len(self.chunks))       
        self.drawTimeMarkers()

        # Refresh member timelines / positions so everything stays consistent
        for trackItem in self.memberImages.values():
            if trackItem:
                trackItem.initializeTimeline(includeBacking=self.includeBacking)
        self.initializePositions()
        
        # --- THE FIX: RESCALE AND UPDATE CANVAS ELEMENTS ---
        self.slotHeightPx = int(round(self.slotHeightBase * self.scaleY))
        for trackItem in self.memberImages.values():
            trackItem.rescalePositionTimeline(self.scaleY)
            
        self.updateElementPositions()

        # Overwrite the main labels JSON so it matches this state (a lyric-only undo leaves the labels file alone)
        if not labelsUnchanged:
            labelFilePath = f"./saved_labels/{self.selectedGroup}/{self.songName}_labels.json"
            try:
                with open(labelFilePath, "w") as f:
                    json.dump(self.labels, f, separators=(",", ":"))
            except Exception as e:
                print(f"[SplitGap] Error saving labels: {e}")

        # Steps that changed lyrics carry them (see HistoryManager); None = lyrics were not part of this step
        if state.get("lyrics") is not None:
            self.lyricsEditor.restoreEntries(state["lyrics"])
    
    def jumpToMs(self, targetMs):
        if targetMs is None:
            self.pause()
            return
        
        self.clock.seekTo(targetMs)

        if hasattr(self, "videoTrackItem") and self.videoTrackItem:
            self.videoTrackItem.seek(targetMs)
            
        self.syncVisualsToTime(targetMs)
            
    def play(self):
        # Play from saved detection results
        if not self.isPlaying and self.currentChunkIndex >= len(self.chunks) - 1:
            self.clock.seekTo(0, resync=False)
            self.currentChunkIndex = 0
            self.updateProgressBarHandle(0)
            self.updateDisplayedTime(0)

        if self.isPlaying:
            if self.isPaused:
                self.clock.resume()
                if hasattr(self, "videoTrackItem"):
                    self.videoTrackItem.play()
                self.playWithSavedResults(self.clock.currentMs())
            return
        else:  
            if hasattr(self, "videoTrackItem"):
                self.videoTrackItem.seek(self.playbackOffset)
                self.videoTrackItem.play()
            self.playWithSavedResults(self.playbackOffset)
        
    def pause(self):
        if self.isPlaying and not self.isPaused:
            self.clock.pause()
            if hasattr(self, "videoTrackItem"):
                self.videoTrackItem.pause()
     
    def countBacking(self, switch=True):
        """
        Toggle whether backing-only labels should contribute to timelines,
        then rebuild member images + timelines + position timelines.
        """
        if not self.isPlaying:
            return
        if switch:
            self.includeBacking = not getattr(self, "includeBacking", True)
        
        # Clean up  exisitng member UI
        for trackItem in self.memberImages.values():
            # Delete member image
            self.canvas.delete(trackItem.imageId)
            self.canvas.delete(trackItem.timerTextId)
            self.canvas.delete(trackItem.progressBarCanvasImage)
        
        self.memberImages = {}
        self.memberImageIds = {}
        self.slotMap = {}
        
        # Recreate TrackItems and their widgets (images + progress bars)
        self.startLayout()
        self.enforceCanvasLayering()
        
    def forward(self):
        """Skip forward by one second (one chunk)."""
        self.currentChunkIndex = min(len(self.chunks) - 1, self.currentChunkIndex + 1)
        self.updateCanvasForCurrentPosition()
    
    def syncVisualsToTime(self, timeMs: int):
        """
        Force UI state (chunk index, section index, progress bar, labels)
        to reflect a given playback time, without touching audio/video playback.
        """
        if self.isExportingVideo:
            return
        timeMs = max(0, min(timeMs, (len(self.chunks) - 1) * self.chunk_duration))

        newChunkIndex = min(
            int(timeMs // self.chunk_duration),
            len(self.chunks) - 1
        )
        self.seekToChunk(newChunkIndex)

        # These are the SAME calls updateChunk() normally does
        self.updateChunkIndexDisplay(self.currentChunkIndex)
        self.updateProgressBarHandle(timeMs)
        self.updateDisplayedTime(timeMs)
        self.updateCanvasForCurrentPosition(self.currentChunkIndex)
    
    def playWithSavedResults(self, startTimeMs):
        """Replay the audio with saved detection results synced to the audio."""
        if self.isPaused and not self.isManualUpdate: 
            return
        
        if not self.isPlaying or self.isManualUpdate:
            try:
                if not self.isPlaying:
                    self.clock.load(self.currentAudioPath)
                self.clock.start(startTimeMs)
            except pygame.error as e:
                self.showStatus(f"Error loading audio file: {e}")
                self.clock.stop()
                return

            self.currentChunkIndex = min(int(startTimeMs / self.chunk_duration), len(self.chunks) - 1)
            self.isManualUpdate = False
        
        def updateChunk():
            # isPaused must bail here too, WITHOUT rescheduling: playbackOffset
            # is the timestamp of the last real play(start=...) call, and
            # get_pos() is elapsed time since THAT call - their sum is only
            # valid while actively playing unbroken. pause() snapshots the
            # true paused position into playbackOffset directly (so a second
            # pause/resume with no seek in between resumes correctly - see
            # pause()), but get_pos() itself stays frozen at whatever it was
            # when paused (verified empirically), so if this loop kept
            # running it would add that same frozen get_pos() AGAIN on top of
            # the already-corrected playbackOffset every ~chunk_duration ms -
            # a one-time jump-ahead the instant you pause, then held there,
            # making the progress bar handle drift visibly ahead of the real
            # (paused, unmoving) audio. Resuming restarts this loop fresh via
            # play() -> playWithSavedResults() -> updateChunk().
            if not self.isPlaying or self.isPaused or self.isManualUpdate:
                return

            if self.clock.hasEnded():
                self.clock.stop()
                return

            try:
                playbackTime = self.clock.currentMs()
                self.currentChunkIndex = min(
                    int(playbackTime / self.chunk_duration),
                    len(self.chunks) - 1
                )

                # ✅ CLIP SKIP HERE (playback-only)
                if hasattr(self, "clipManager") and self.clipManager.enabled:
                    # Use maybeSkipNext for Skip cut
                    jumped = self.clipManager.maybeSkipNext(self.currentChunkIndex)
                    if jumped:
                        self.root.after(self.chunk_duration, updateChunk)
                        return

                self.syncVisualsToTime(playbackTime)

                # Update UI for voice detection
                if len(self.detectionResults) > 0:
                    for member, trackItem in self.memberImages.items():
                        isVoiceDetected = self.detectionResults[self.currentChunkIndex].get(member, False)
                        if isVoiceDetected:
                            trackItem.currentImageKey = "light"
                        else:
                            trackItem.currentImageKey = "dark"

                        # Update the canvas with the current image
                        imageId = self.memberImageIds[member]
                        self.canvas.itemconfig(imageId, image=trackItem.sourceImages[trackItem.currentImageKey])

                if self.currentChunkIndex >= len(self.chunks):
                    self.pause()
            except Exception as exc:
                # An uncaught exception here (e.g. a canvas item deleted out
                # from under us by a concurrent zoom-triggered redraw) would
                # silently kill this recursive after() chain: audio keeps
                # playing but the timeline/markers/video sync freeze forever
                # with no way to recover short of restarting. Log and keep
                # the loop alive instead - same fix already applied to
                # VideoTrackItem's decode loop for the analogous failure mode.
                print(f"[playWithSavedResults] updateChunk error (continuing): {exc}")

            # Schedule the next chunk update
            self.root.after(self.chunk_duration, updateChunk)

        # Start updating chunks
        updateChunk()
    # end playWIthSavedResults
    
    def getPlaybackTimeMs(self):
        if self.isPlaying:
            return self.clock.currentMs()
        return self.currentChunkIndex * self.chunk_duration
    
    def _submixKey(self, leadOn: bool, backOn: bool, panMode: str) -> str:
        # include source paths in key so changing files changes cache
        leadPath = self.vocalsLeadPath or ""
        backPath = self.vocalsBackingPath or ""
        base = f"{leadPath}|{backPath}|lead={leadOn}|back={backOn}|pan={panMode}"
        return hashlib.sha1(base.encode("utf-8")).hexdigest()
    
    def buildVocalsSubmixPath(self, leadOn: bool, backOn: bool, panMode: str = "mono",
                          cacheDir: str = "cache_audio", targetSr: int = 22050) -> str:
        os.makedirs(cacheDir, exist_ok=True)

        if not leadOn and not backOn:
            return self.vocalsOnlyPath

        key = self._submixKey(leadOn, backOn, panMode)
        # include effective sr in filename so cache stays correct
        # we'll compute it after loading stems
        # outPath = ...

        lead = AudioSegment.from_file(self.vocalsLeadPath) if leadOn else None
        back = AudioSegment.from_file(self.vocalsBackingPath) if backOn else None

        # Decide an effective SR that won't downsample below the weakest stem
        stemSrs = [a.frame_rate for a in (lead, back) if a is not None]
        minStemSr = min(stemSrs) if stemSrs else targetSr
        effectiveSr = max(targetSr, minStemSr)

        outPath = os.path.join(cacheDir, f"submix_{key}_sr{effectiveSr}.mp3")
        if os.path.exists(outPath):
            return outPath

        def norm(a):
            # only resample if needed
            if a.frame_rate != effectiveSr:
                a = a.set_frame_rate(effectiveSr)
            return a.set_sample_width(2)

        if lead: lead = norm(lead)
        if back: back = norm(back)

        maxLen = max(len(x) for x in [lead, back] if x is not None)
        if lead and len(lead) < maxLen:
            lead += AudioSegment.silent(duration=maxLen - len(lead), frame_rate=effectiveSr)
        if back and len(back) < maxLen:
            back += AudioSegment.silent(duration=maxLen - len(back), frame_rate=effectiveSr)

        if panMode == "split":
            mix = AudioSegment.silent(duration=maxLen, frame_rate=effectiveSr).set_channels(2)
            if lead:
                mix = mix.overlay(lead.set_channels(2).pan(-1.0))
            if back:
                mix = mix.overlay(back.set_channels(2).pan(+1.0))
        else:
            if lead and back: 
                mix = lead.overlay(back)
            else:
                mix = lead if lead else back
            mix = mix.set_channels(1)

        mix.export(outPath, format="mp3")
        return outPath

    def switchAudioPathPreserveTime(self, newPath: str, playbackTimeMs: int):
        self.currentAudioPath = newPath
        if self.isPlaying:
            self.clock.switchSource(self.currentAudioPath, playbackTimeMs)

        # UI sync
        self.currentChunkIndex = min(int(playbackTimeMs / self.chunk_duration), len(self.chunks) - 1)
        self.updateChunkIndexDisplay(self.currentChunkIndex)
        self.updateProgressBarHandle(playbackTimeMs)
        self.updateDisplayedTime(playbackTimeMs)
        self.updateCanvasForCurrentPosition(self.currentChunkIndex)
        
    def toggleLeadBacking(self, which: str, event=None):
        """
        which = "lead" or "back"
        Only works when audioMode == "vocals".
        """
        if self.audioMode != "vocals":
            self.showStatus("ℹ️ Lead/back toggles only work in VOCALS mode (press V first).")
            return

        if not self.vocalsLeadPath or not os.path.exists(self.vocalsLeadPath):
            self.showStatus("⚠️ Missing lead-only vocals file; cannot toggle lead/back.")
            return
        if not self.vocalsBackingPath or not os.path.exists(self.vocalsBackingPath):
            self.showStatus("⚠️ Missing backing-only vocals file; cannot toggle lead/back.")
            return

        playbackTime = self.getPlaybackTimeMs()

        if which == "lead":
            self.leadEnabled = not self.leadEnabled
        elif which == "back":
            self.backEnabled = not self.backEnabled
        else:
            return

        # Don't allow both off
        if not self.leadEnabled and not self.backEnabled:
            # if user toggled one off, keep the other on
            if which == "lead":
                self.backEnabled = True
            else:
                self.leadEnabled = True

        submixPath = self.buildVocalsSubmixPath(
            leadOn=self.leadEnabled,
            backOn=self.backEnabled,
            panMode=self.panMode
        )

        self.switchAudioPathPreserveTime(submixPath, playbackTime)

        # Debug message
        mode = []
        if self.leadEnabled: mode.append("LEAD")
        if self.backEnabled: mode.append("BACK")
        self.showStatus(f"🎛️ Vocals submix: {'+'.join(mode)} | pan={self.panMode}")
    
    def togglePanMode(self, event=None):
        if self.audioMode != "vocals":
            self.showStatus("ℹ️ Pan mode only works in VOCALS mode.")
            return
        self.panMode = "split" if self.panMode == "mono" else "mono"
        self.showStatus(f"🎧 Pan mode: {self.panMode}")

        # Rebuild current submix immediately
        playbackTime = self.getPlaybackTimeMs()
        submixPath = self.buildVocalsSubmixPath(self.leadEnabled, self.backEnabled, self.panMode)
        self.switchAudioPathPreserveTime(submixPath, playbackTime)
    
    def toggleAudioMode(self, event=None):
        """
        Toggle between full mix (self.testSongPath) and vocals-only (self.vocalsOnlyPath)
        while preserving playback position. Bound to 'V'.
        """
        # If we don't have a vocals-only file, just bail
        if not os.path.exists(self.vocalsOnlyPath):
            self.showStatus("⚠️ Vocals-only file not found; cannot toggle audio mode.")
            return
        
        playbackTime = self.getPlaybackTimeMs()

        # Toggle mode + path
        if self.currentAudioPath == self.testSongPath:
            self.currentAudioPath = self.vocalsOnlyPath
            self.audioMode = "vocals"
            self.showStatus("🔊 Switched to *vocals-only* audio.")
        else:
            self.currentAudioPath = self.testSongPath
            self.audioMode = "mix"
            self.showStatus("🎵 Switched to *full mix* audio.")

        # Paused counts too: loading now means resume() plays the new source.
        if self.isPlaying:
            try:
                self.clock.switchSource(self.currentAudioPath, playbackTime)
            except pygame.error as e:
                self.showStatus(f"Error switching audio source: {e}")
                return

            # Keep UI in sync
            self.currentChunkIndex = min(
                int(playbackTime / self.chunk_duration),
                len(self.chunks) - 1
            )
            self.updateChunkIndexDisplay(self.currentChunkIndex)
            self.updateProgressBarHandle(playbackTime)
            self.updateDisplayedTime(playbackTime)
            self.updateCanvasForCurrentPosition(self.currentChunkIndex)
    
    def _defaultMarkerColor(self, markerType: str) -> str:
        return "green" if markerType == "start" else "red"

    def _selectedMarkerColor(self, markerType: str) -> str:
        return "turquoise" if markerType == "start" else "pink"
    
    def setSelectedMarker(self, chunkIndex, markerType, markerId=None):
        # 1) Unhighlight old selection
        if self.selectedMarker and self.selectedMarker.get("id") is not None:
            oldId = self.selectedMarker["id"]
            oldType = self.selectedMarker["type"]
            try:
                oldLabelKey = self.markerIdToLabelKey.get(oldId)
                self.canvas.itemconfig(oldId, fill=self._markerColor(oldType, oldLabelKey))
            except tk.TclError:
                # marker might have been deleted/redrawn
                pass

        # 2) Resolve markerId if caller didn't provide it
        if markerId is None:
            if markerType == "start":
                ids = self._getMarkerIdsAtChunk(self.startPointMarkers, chunkIndex)
            else:
                ids = self._getMarkerIdsAtChunk(self.endPointMarkers, chunkIndex)

            markerId = ids[-1] if ids else None

        if markerId is None:
            self.showStatus(f"[WARN] setSelectedMarker: markerId not found for {markerType}@{chunkIndex}")
            self.selectedMarker = None
            return

        # 3) Highlight new selection + store it
        self.canvas.itemconfig(markerId, fill=self._selectedMarkerColor(markerType))
        self.selectedMarker = {"chunkIndex": chunkIndex, "type": markerType, "id": markerId}
        self.canvas.bind("<Delete>", self.deleteSelectedMarker)
        self.canvas.bind("<BackSpace>", self.deleteSelectedMarker)
    
    def addMarkerToSection(self, chunkIndex, markerType):
        """
        Add a single marker to the appropriate sectionIndex key in timeMarkers and update marker dictionaries.
        """
        sectionIndex = chunkIndex // self.zoomManager.currentChunksInView
        if sectionIndex not in self.labelMarkers:
            self.labelMarkers[sectionIndex] = []

        self.labelMarkers[sectionIndex].append((markerType, chunkIndex, None))
        markerId = None

        x = self.progressBarCanvas.winfo_x() + (
            (chunkIndex % self.zoomManager.currentChunksInView)
            / self.zoomManager.currentChunksInView
        ) * self.progressBarWidth
        yTop = self.progressBarCanvas.winfo_y() - 20
        yBottom = self.progressBarCanvas.winfo_y()

        if markerType == "start":
            markerId = self.canvas.create_line(
                x, yTop, x, yBottom,
                fill=self._defaultMarkerColor(markerType),
                width=4,
                arrow=tk.FIRST,
                arrowshape=(6, 8, 3),
                tags=("marker", "start_marker")
            )
            self.labelOverlay.bindBoundaryMarker(markerId, chunkIndex, "start")

            ids = self._getMarkerIdsAtChunk(self.startPointMarkers, chunkIndex)
            ids.append(markerId)
            self._setMarkerIdsAtChunk(self.startPointMarkers, chunkIndex, ids)

        elif markerType == "end":
            markerId = self.canvas.create_line(
                x, yTop, x, yBottom,
                fill=self._defaultMarkerColor(markerType),
                width=4,
                arrow=tk.LAST,
                arrowshape=(6, 8, 3),
                tags=("marker", "end_marker")
            )
            self.labelOverlay.bindBoundaryMarker(markerId, chunkIndex, "end")

            ids = self._getMarkerIdsAtChunk(self.endPointMarkers, chunkIndex)
            ids.append(markerId)
            self._setMarkerIdsAtChunk(self.endPointMarkers, chunkIndex, ids)

        if markerId is not None:
            self.markerIdToLabelKey[markerId] = None
            # Re-stack so a new marker sharing this chunk with existing ones
            # doesn't get drawn directly on top of them.
            self.restackMarkersAtChunk(chunkIndex)

        self.selectedLabel = None
        self.setSelectedMarker(chunkIndex, markerType, markerId=markerId)
        self.restackMarkersAtChunk(chunkIndex)
    
    def upsertLabel(self, updatedLabel, originalLabel=None):    
        updatedLabel = normalizeLabel(updatedLabel)
        updatedK = labelKey(updatedLabel)

        # If the edit changed the start chunk, you must delete the old key
        if originalLabel is not None:
            originalLabel = normalizeLabel(originalLabel)
            originalK = labelKey(originalLabel)
            if originalK != updatedK:
                self.labels = [
                    lbl for lbl in self.labels
                    if labelKey(normalizeLabel(lbl)) != originalK
                ]

        # Now overwrite by updated key
        out = []
        replaced = False
        for lbl in self.labels:
            nl = normalizeLabel(lbl)
            if labelKey(nl) == updatedK:
                out.append(updatedLabel)
                replaced = True
            else:
                out.append(nl)

        if not replaced:
            out.append(updatedLabel)

        self.labels = sorted(out, key=lambda l: (l[1], l[2], l[0]))
    
    def saveLabels(self, selectedGroup: str, clearExisting: bool = False) -> None: 
        # Get file name without extension        
        labelFilePath = f"./saved_labels/{selectedGroup}/{self.songName}_labels.json"
        directory = os.path.dirname(labelFilePath)
        os.makedirs(directory, exist_ok=True)

        existing = []
        if (not clearExisting) and os.path.exists(labelFilePath):
            with open(labelFilePath, "r") as f:
                existing = json.load(f)

        # normalize + dedupe by identity, existing first then overwrite with current session labels
        byKey = {}
        for lbl in existing:
            nl = normalizeLabel(lbl)
            byKey[labelKey(nl)] = nl

        for lbl in self.labels:
            nl = normalizeLabel(lbl)
            byKey[labelKey(nl)] = nl

        combined = list(byKey.values())
        combined.sort(key=lambda l: (l[1], l[2], l[0]))

        self.clipManager.rebuild(self.labels, len(self.chunks))
        with open(labelFilePath, "w") as f:
            json.dump(combined, f, separators=(",", ":"))

        song_stats.invalidateSongStats(selectedGroup, self.songName)

        if hasattr(self, "labelLaneRenderer") and self.labelLaneRenderer:
            self.labelLaneRenderer.drawSection(self.currentSectionIndex, self.progressBarWidth)