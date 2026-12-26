import sys
from PIL import Image

if sys.platform == "win32":
    from gui.video_record_win import captureWindowClientRGBA
else:
    def captureWindowClientRGBA(hwnd: int) -> Image.Image:
        # TODO(mac): replace with a window capture (e.g. mss / ImageGrab of the Tk window rect).
        raise NotImplementedError("Video export is not supported on macOS yet.")
