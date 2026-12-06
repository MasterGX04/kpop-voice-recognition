@echo off
rem Copies everything the Mac needs that GitHub does NOT carry (plus cheap insurance copies) to the hard drive.
rem Re-runnable: robocopy skips files that are already identical, so a second run only copies what changed.
rem   scripts\backup_to_drive.bat          copy for real
rem   scripts\backup_to_drive.bat /L       dry run (lists what would be copied, copies nothing)
rem Close the flashcard app and the lyrics app first so data\vocab_srs.db is not mid-write.
chcp 65001 >nul
setlocal
set "SRC=%~dp0.."
set "DST=G:\Recovered Data\Voice Recognition"
set "OPTS=/E /COPY:DAT /R:1 /W:1 /NP /NDL /MT:8 /XD __pycache__ %1"

if not exist "G:\" (
    echo Drive G: not found - plug it in first.
    pause
    exit /b 1
)

echo === Songs, videos, stems, lyric pages (about 27 GB on the first run) ===
robocopy "%SRC%\training_data" "%DST%\training_data" %OPTS%
if errorlevel 8 goto :fail

echo === Group icons + member images (video overlay; also in git) ===
robocopy "%SRC%\group_icons"   "%DST%\group_icons"   %OPTS%
if errorlevel 8 goto :fail
robocopy "%SRC%\member_images" "%DST%\member_images" %OPTS%
if errorlevel 8 goto :fail

echo === Labels / lyrics / taps (newest copy lives here and in git) ===
robocopy "%SRC%\saved_labels" "%DST%\saved_labels" %OPTS%
if errorlevel 8 goto :fail

echo === Flashcard DB + its backups (NOT in git) ===
robocopy "%SRC%\data" "%DST%\data" "vocab_srs.db*" /COPY:DAT /R:1 /W:1 /NP /NDL %1
if errorlevel 8 goto :fail

echo === Git-ignored derived data the app needs ===
robocopy "%SRC%\data\jmnedict"         "%DST%\data\jmnedict"         %OPTS%
if errorlevel 8 goto :fail
robocopy "%SRC%\data\sentences"        "%DST%\data\sentences"        %OPTS%
if errorlevel 8 goto :fail
robocopy "%SRC%\data\sentence_audio"   "%DST%\data\sentence_audio"   %OPTS%
if errorlevel 8 goto :fail
robocopy "%SRC%\data\connect_sentences" "%DST%\data\connect_sentences" %OPTS%
if errorlevel 8 goto :fail
robocopy "%SRC%\data" "%DST%\data" compressed_words.txt false_friends.json /COPY:DAT /R:1 /W:1 /NP /NDL %1
if errorlevel 8 goto :fail

echo === Secrets + caches (.env holds the Gemini key; keep the drive private) ===
robocopy "%SRC%" "%DST%" .env /COPY:DAT /R:1 /W:1 /NP /NDL %1
if errorlevel 8 goto :fail
robocopy "%SRC%\gemini_cache" "%DST%\gemini_cache" %OPTS%
if errorlevel 8 goto :fail

echo === Root-level media git ignores (looping_background.mp4 is the app's fallback video) ===
robocopy "%SRC%" "%DST%" looping_background.mp4 LineDistribution.mp4 muq_pca_256.npz placeholder.png /COPY:DAT /R:1 /W:1 /NP /NDL %1
if errorlevel 8 goto :fail

echo === Your exported outputs (git ignores these) ===
robocopy "%SRC%\finished_videos"   "%DST%\finished_videos"   %OPTS%
if errorlevel 8 goto :fail
robocopy "%SRC%\thumbnails"        "%DST%\thumbnails"        %OPTS%
if errorlevel 8 goto :fail
robocopy "%SRC%\background_videos" "%DST%\background_videos" %OPTS%
if errorlevel 8 goto :fail

echo.
echo Done. (robocopy exit codes below 8 mean success.)
pause
exit /b 0

:fail
echo.
echo robocopy reported an error (exit code %errorlevel%). Scroll up to see which step failed.
pause
exit /b 1
