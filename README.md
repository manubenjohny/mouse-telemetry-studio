# Mouse Telemetry Studio

A program for looking at, marking and measuring mouse telemetry ECG (DSI Ponemah recordings and other files). It runs on your own computer and shows in your web browser; nothing is sent anywhere.

- Open 24-hour recordings and move through them smoothly, with temperature and activity alongside.
- Mark the waves by keyboard (P start, QRS start, R, QRS end, T end) or let the program mark them.
- Measure RR, heart rate, PR, QRS, QT and QTc for what is on screen, a stretch, or the whole recording; light and dark hours separately.
- Trends over the day, an average beat, a one-page report per mouse, CSV export.
- Arrhythmia screening (pauses, early and ventricular beats, runs, AV block, possible atrial fibrillation), each finding checked against the signal and listed for review.
- Noisy stretches are found and can be left out of the measurements.
- Beat shapes sorted into groups, and models that learn wave positions from your own hand marks, tested before they are offered.
- A Library to organise mice by project, experiment and group (choose a project to see only its recordings), and a Storage view that shows where everything is kept.

This is research software. It is not a medical device, and its automatic marks and arrhythmia findings should be checked by a person.

## Install

Download the file for your computer from the [latest release](../../releases/latest).

**Windows**
1. Unzip `Mouse-Telemetry-Studio-Windows.zip` anywhere (for example your Documents folder).
2. Open the folder and double-click **Mouse Telemetry Studio.exe**.
3. The first time, Windows may show "Windows protected your PC" because the program is not signed: click **More info**, then **Run anyway**.

**Mac (Apple Silicon: M1 or later)**
1. Unzip `Mouse-Telemetry-Studio-macOS-AppleSilicon.zip` and move **Mouse Telemetry Studio** to Applications.
2. The first time, right-click it and choose **Open**, then **Open** again (the program is not signed, so a plain double-click is refused). On recent macOS versions you may instead have to allow it under System Settings, Privacy & Security, "Open Anyway".
3. Intel Macs: run from source (below).

A small window appears saying the program is running, and your browser opens on it. Keep that window open while you work; **Quit** stops the program. Marks are saved as you place them.

To try it without data, choose **Add data, Demo recording**.

## Where your data is kept

The program keeps its own copy of every recording, with its marks and results, in one data folder:

- by default `Mouse Telemetry Studio Data` in your user folder;
- change it in **Library, Storage, Change location** (the program can move everything for you).

Each recording is one self-contained folder, so copying that folder backs up or hands over a mouse. The files you import from are only read, never changed, and are not needed afterwards. Avoid putting the data folder inside OneDrive, Dropbox or iCloud: every mark would be uploaded again.

## Getting started

1. **Add data**: a Ponemah experiment folder, an `.edf` file or a text/CSV file.
2. The program finds the beats, marks the waves and screens for arrhythmias in the background (about 3 minutes for a 24-hour recording).
3. Press **H** in the program for the keys. The most used: arrow keys to move and zoom, **P Q R S T** to place a mark at the cursor, **X** to delete, **C** / **W** to auto-mark the beat / the screen, **E** for the arrhythmia list, **V** for the average beat.
4. **AI** sorts beats by shape and shows how many hand marks are needed before the program can learn from them; **I** / **Shift+I** then mark with what was learned.

## Run from source

Needs Python 3.10 or newer.

```
pip install -r requirements.txt
python mts.py
```

On Windows you can double-click `Start Mouse Telemetry Studio.bat`; on a Mac, `Start Mouse Telemetry Studio.command`. `python -m server.app --lan` makes it reachable from other devices on the same network (there is no login, so only on a trusted network).

Build the standalone app yourself with `pip install pyinstaller` and `python -m PyInstaller mts.spec --noconfirm`. Tests: `python -m tests.test_backend 3`.

## How it is built

A small Python server (`server/`, standard library plus numpy, scipy and scikit-learn) and a plain JavaScript page (`web/`). No database and no internet connection: recordings are stored as flat files with a zoom pyramid, marks as small arrays per recording.

## Licence

MIT. See `LICENSE`.
