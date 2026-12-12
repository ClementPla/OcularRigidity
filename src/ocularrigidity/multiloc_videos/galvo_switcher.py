"""Window to choose which 'B-scan movie' galvo table is installed on the PLEX Elite.

Also tags new MultiRep1BScan folders with the installed table; closing it restores 'Default'.
Standard library only (Windows 7, Python 3.8+).

Usage:  python galvo_switcher.py [SOURCE_DIR TARGET_DIR [OUTPUT_DIR]]
"""

from __future__ import annotations

import datetime
import os
import re
import shutil
import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import font, messagebox, ttk

SOURCE_DIR = Path("/media/clement/THANKYOU/GalvoCreated")
TARGET_DIR = Path("/media/clement/THANKYOU/GalvoTables")
# on the machine: TARGET_DIR = Path(r"C:\Program Files\CZM\PLEX Elite\Config\GalvoTables")
OUTPUT_DIR = Path(r"D:\Temp\Montreal_SCANS")  # PLEX acquisitions: <patient>/<yyyy-mm-dd>/<scan folder>
TABLE_NAME = "B-scan movie.txt"
TABLE_PREFIX = "B-scan movie_"  # dropped from the choice name in the tag
RECENT_S = 60  # an acquisition written less than this ago can be tagged
POLL_MS = 5000
# <id>_MultiRep1BScan[ (tag)](1536x1024x3003)_2026-10-29_05-04-06-PM_OD
ACQ_RE = re.compile(r"^(?P<head>.+_MultiRep1BScan)(?P<tag> \([^()]*\))?(?P<rest>\(\d+x\d+x\d+\)_"
                    r"(?P<day>\d{4}-\d{2}-\d{2})_(?P<h>\d{2})-(?P<m>\d{2})-(?P<s>\d{2})-(?P<ampm>[AP]M)_O[DS])$")
DEFAULT_NAME = "Default"  # choice restored when the window is closed
DEG_PER_MM = 3.49
CUBE_PRIMITIVE = "1"
TITLE = "Galvo table switcher"
# palette
BG, CARD, INK, MUTED, ACCENT, ACCENT_DARK = "#f4f5f7", "#ffffff", "#1f2933", "#6b7280", "#2563eb", "#1d4ed8"
OK, WARN, BAD = ("#e7f6ec", "#1e7b3c"), ("#fff4e5", "#a85d00"), ("#fdecec", "#b42318")  # (fill, text)


def pattern_name(data: bytes) -> str:
    for line in data.splitlines()[:5]:
        if line.startswith(b"PatternName="):
            return line.split(b"=", 1)[1].decode(errors="replace").strip()
    return "?"


def table_tag(choice: Path) -> str:
    return choice.name[len(TABLE_PREFIX):] if choice.name.startswith(TABLE_PREFIX) else choice.name


def acquired_at(m: re.Match) -> float:
    """Epoch of the acquisition time in the folder name (local time, 12 h clock)."""
    h = int(m["h"]) % 12 + (12 if m["ampm"] == "PM" else 0)
    d = datetime.datetime.strptime(m["day"], "%Y-%m-%d").replace(hour=h, minute=int(m["m"]), second=int(m["s"]))
    return d.timestamp()


def describe(data: bytes) -> tuple[str, str, str]:
    """('8 radial, 22.5° apart', '375 (3.9 s)', '1024') from the table rows."""
    lines = data.decode(errors="replace").splitlines()
    try:
        rows = lines[lines.index("TableStart") + 1 : lines.index("TableEnd")]
    except ValueError:
        return ("not a galvo table", "", "")
    blocks = []  # [(Y, rotation), n_frames] of consecutive cube rows
    for row in rows:
        f = row.split(",")
        if len(f) > 6 and f[2] == CUBE_PRIMITIVE:
            key = (float(f[4]), float(f[6]))
            if blocks and blocks[-1][0] == key:
                blocks[-1][1] += 1
            else:
                blocks.append([key, 1])
    if not blocks:
        return ("no B-scan frames", "", "")
    n = len(blocks)
    ys = [b[0][0] for b in blocks]
    rots = [b[0][1] for b in blocks]
    counts = sorted({b[1] for b in blocks})
    if n == 1:
        layout = "1 position"
    elif len(set(rots)) > 1:
        layout = f"{n} radial, {abs(rots[1] - rots[0]):g}° apart"
    else:
        layout = f"{n} parallel over {abs(ys[-1] - ys[0]) / DEG_PER_MM:.1f} mm"
    ascans, frame_s = "?", None
    for i, line in enumerate(lines):
        if line == f"PrimitiveNumber={CUBE_PRIMITIVE}" and i + 1 < len(lines):
            ascans = lines[i + 1].split("=")[-1]
            # frame period = galvo elements of the B-scan primitive / line rate
            n_el = sum(1 for ln in lines[i + 1 : lines.index("PrimitiveEnd", i)] if ln[:1].isdigit())
            rate = next((float(ln.split("=")[1]) for ln in lines if ln.startswith("LineTriggerFreqHz=")), 0)
            frame_s = n_el / rate if rate else None
            break
    if len(counts) == 1:
        frames = f"{counts[0]}" + (f" ({counts[0] * frame_s:.1f} s)" if frame_s else "")
    else:
        frames = f"{sum(b[1] for b in blocks)} total"
    return (layout, frames, ascans)


class App(tk.Tk):
    def __init__(self, source: Path, target: Path, output_folder:Path):
        super().__init__()
        self.source, self.target, self.output_folder = source, target, output_folder
        self.title(TITLE)
        self.configure(bg=BG)
        self.geometry("520x300")
        self.minsize(340, 190)
        self.resizable(True, True)
        self.attributes("-topmost", True)  # stays above PLEX Elite
        icon = Path(__file__).with_name("galvo_switcher.ico")
        if sys.platform == "win32" and icon.is_file():
            self.iconbitmap(str(icon))  # same icon as the desktop shortcut
        self._style()
        self.protocol("WM_DELETE_WINDOW", self.close)

        root = ttk.Frame(self, padding=10)
        root.pack(fill="both", expand=True)

        ttk.Label(root, text="On the machine now", style="Muted.TLabel").pack(anchor="w")
        self.current = tk.Label(root, font=self.bold, anchor="w", padx=8, pady=4)
        self.current.pack(fill="x", pady=(1, 8))

        # bottom rows packed before the list so they stay visible when the window shrinks
        ttk.Label(root, text=f"{source}  →  {target / TABLE_NAME}", style="Path.TLabel").pack(
            side="bottom", anchor="w", pady=(4, 0))
        bar = ttk.Frame(root)
        bar.pack(side="bottom", fill="x")
        ttk.Button(bar, text="Install selected", style="Accent.TButton", command=self.install).pack(side="left")
        ttk.Button(bar, text="Refresh", command=self.refresh).pack(side="left", padx=6)
        ttk.Label(bar, text=f"closing restores '{DEFAULT_NAME}'", style="Muted.TLabel").pack(side="right")
        # Rename the last run done to the current galvo table, so the user can distinguish the files
        run = ttk.Frame(root)
        run.pack(side="bottom", fill="x", pady=(0, 6))
        self.run_label = tk.Label(run, anchor="w", padx=8, pady=3)
        self.run_label.pack(side="left", fill="x", expand=True)
        self.rename_button = ttk.Button(run, text="Tag folder", command=self.rename_folder_from_last_run)
        self.rename_button.pack(side="right", padx=(6, 0))

        ttk.Label(root, text="Choose the table to install", style="Muted.TLabel").pack(anchor="w")
        self.tree = ttk.Treeview(root, columns=("layout", "frames", "ascans"), height=5, selectmode="browse")
        for col, text, width, anchor in (("#0", "Table", 160, "w"), ("layout", "Positions", 150, "w"),
                                         ("frames", "Frames/pos", 95, "center"),
                                         ("ascans", "A-scans", 60, "center")):
            self.tree.heading(col, text=text, anchor=anchor)
            self.tree.column(col, width=width, minwidth=40, anchor=anchor, stretch=True)
        self.tree.tag_configure("installed", foreground=OK[1], font=self.bold)
        self.tree.pack(fill="both", expand=True, pady=(1, 8))
        self.tree.bind("<Double-1>", lambda e: self.install())

        self.refresh()
        self.history = [(0.0, self.installed)]  # (install time, choice): which table each acquisition used
        self.poll()

    def table_at(self, t: float) -> Path | None:
        return [c for since, c in self.history if since <= t][-1]

    def check_last_run(self) -> Path | None:
        """Newest untagged MultiRep1BScan folder of today / yesterday written in the last RECENT_S s."""
        if not self.output_folder.is_dir():
            return None
        today = datetime.date.today()
        days = (str(today), str(today - datetime.timedelta(days=1)))  # acquisitions around midnight
        best, best_t = None, 0.0
        for patient in self.output_folder.iterdir():
            for day in days:
                folder = patient / day
                if not folder.is_dir():
                    continue
                for acq in folder.iterdir():
                    m = ACQ_RE.match(acq.name)
                    if m is None or m["tag"] or not acq.is_dir():
                        continue
                    # the folder's own time only changes when files are added: check the files too
                    written = max([acq.stat().st_mtime] + [f.stat().st_mtime for f in acq.iterdir()])
                    if time.time() - written <= RECENT_S and written > best_t:
                        best, best_t = acq, written
        return best

    def poll(self) -> None:
        self.show_last_run()
        self.after(POLL_MS, self.poll)

    def show_last_run(self) -> None:
        try:
            self.last_run = self.check_last_run()
        except OSError:  # folder being written / renamed by the PLEX: next poll
            self.last_run = None
        if self.last_run is None:
            self.run_label.config(text=f"No new acquisition in the last {RECENT_S} s", bg=BG, fg=MUTED)
            self.rename_button.state(["disabled"])
            return
        choice = self.table_at(acquired_at(ACQ_RE.match(self.last_run.name)))
        who = f"New acquisition ({self.last_run.parent.parent.name})"
        if choice is not None and choice.name == DEFAULT_NAME:  # original table: PLEX name kept as is
            self.run_label.config(text=f"{who}: '{DEFAULT_NAME}', name kept", bg=OK[0], fg=OK[1])
            self.rename_button.state(["disabled"])
            return
        tag = f"'{table_tag(choice)}'" if choice is not None else "unknown table"
        self.run_label.config(text=f"{who}: {tag}", bg=WARN[0], fg=WARN[1])
        self.rename_button.state(["!disabled"])

    def rename_folder_from_last_run(self) -> None:
        acq = self.last_run
        if acq is None or not acq.is_dir():
            self.show_last_run()
            return
        m = ACQ_RE.match(acq.name)
        choice = self.table_at(acquired_at(m))
        if choice is not None and choice.name == DEFAULT_NAME:
            return  # acquired with the original table: never renamed
        if choice is None:
            messagebox.showerror(TITLE, "The table installed at the time of this acquisition is not one of the "
                                        "choices: the folder is left as it is.", parent=self)
            return
        new = acq.with_name(f"{m['head']} ({table_tag(choice)}){m['rest']}")
        if not messagebox.askyesno(TITLE, f"Rename\n{acq.name}\nto\n{new.name}?\n\n"
                                          f"'{choice.name}' was installed when it was acquired.", parent=self):
            return
        try:
            if new.exists():
                raise FileExistsError(f"{new.name} already exists")
            acq.rename(new)
        except OSError as e:
            messagebox.showerror(TITLE, f"Could not rename the folder (still being written by the PLEX? "
                                        f"Try again in a moment):\n{e}", parent=self)
        self.show_last_run()

    def report_callback_exception(self, exc, val, tb) -> None:
        # launched with pythonw there is no console: show errors instead of failing silently
        messagebox.showerror(TITLE, f"{exc.__name__}: {val}", parent=self)

    def _style(self) -> None:
        base = font.nametofont("TkDefaultFont")
        base.configure(size=9)
        self.bold = base.copy()
        self.bold.configure(weight="bold", size=10)
        st = ttk.Style(self)
        st.theme_use("clam")
        st.configure(".", background=BG, foreground=INK)
        st.configure("TFrame", background=BG)
        st.configure("Muted.TLabel", foreground=MUTED, background=BG)
        st.configure("Path.TLabel", foreground=MUTED, background=BG, font=("TkDefaultFont", 7))
        st.configure("Treeview", background=CARD, fieldbackground=CARD, rowheight=22, borderwidth=0)
        st.configure("Treeview.Heading", background=BG, foreground=MUTED, relief="flat", padding=(4, 2))
        st.map("Treeview", background=[("selected", "#dbe6fe")], foreground=[("selected", INK)])
        st.configure("TButton", padding=(10, 3), relief="flat", background="#e5e7eb")
        st.map("TButton", background=[("active", "#d1d5db")])
        st.configure("Accent.TButton", background=ACCENT, foreground="white")
        st.map("Accent.TButton", background=[("active", ACCENT_DARK)], foreground=[("active", "white")])

    def _status(self, text: str, colours: tuple[str, str]) -> None:
        self.current.config(text=text, bg=colours[0], fg=colours[1])

    def refresh(self) -> None:
        self.choices = sorted((d for d in self.source.iterdir() if (d / TABLE_NAME).is_file()),
                              key=lambda d: (d.name != DEFAULT_NAME, d.name.lower())) \
            if self.source.is_dir() else []
        installed = self.target / TABLE_NAME
        data = installed.read_bytes() if installed.is_file() else None
        self.installed, self.modified = None, False
        if data is not None:
            datas = {d: (d / TABLE_NAME).read_bytes() for d in self.choices}
            same = [d for d, b in datas.items() if b == data]
            named = [d for d, b in datas.items() if pattern_name(b) == pattern_name(data)]
            self.installed = (same or named or [None])[0]
            self.modified = not same and self.installed is not None

        if data is None:
            self._status(f"No {TABLE_NAME} in the target folder", BAD)
        elif self.installed is None:
            self._status(f"'{pattern_name(data)}'  (not in the list)", BAD)
        elif self.modified:
            self._status(f"{self.installed.name}  (same name, different content)", WARN)
        else:
            self._status(f"●  {self.installed.name}", OK)

        self.tree.delete(*self.tree.get_children())
        for d in self.choices:
            tags = ("installed",) if d == self.installed else ()
            self.tree.insert("", "end", iid=str(d), text=f"  {d.name}", tags=tags,
                             values=describe((d / TABLE_NAME).read_bytes()))
        if self.installed is not None:
            self.tree.selection_set(str(self.installed))
        if not self.choices:
            self.tree.insert("", "end", text=f"  no folder with a '{TABLE_NAME}' in {self.source}")

    def install(self) -> None:
        sel = self.tree.selection()
        if not sel or Path(sel[0]) not in self.choices:
            messagebox.showinfo(TITLE, "Select a table first.", parent=self)
            return
        choice = Path(sel[0])
        if choice == self.installed and not self.modified:
            messagebox.showinfo(TITLE, f"'{choice.name}' is already on the machine.", parent=self)
            return
        if not messagebox.askyesno(TITLE, f"Install '{choice.name}' on the machine?", parent=self):
            return
        if self.put(choice):
            messagebox.showinfo(TITLE, f"'{choice.name}' installed.\nRe-select the scan in PLEX Elite to load it.",
                                parent=self)

    def put(self, choice: Path) -> bool:
        """Copy choice's table onto the machine; False (after an error box) if it failed."""
        installed = self.target / TABLE_NAME
        try:
            if installed.is_file() and (self.installed is None or self.modified):
                # unknown table on the machine: keep it as a choice instead of losing it
                backup = self.source / time.strftime("Backup_%Y-%m-%d_%H-%M-%S")
                backup.mkdir()
                shutil.copy2(installed, backup / TABLE_NAME)
            tmp = installed.with_name(TABLE_NAME + ".tmp")
            shutil.copyfile(choice / TABLE_NAME, tmp)
            os.replace(tmp, installed)  # atomic: the machine never sees a half-written table
        except OSError as e:
            messagebox.showerror(TITLE, f"Could not install '{choice.name}':\n{e}", parent=self)
        self.refresh()
        if self.installed == choice and not self.modified:
            self.history.append((time.time(), choice))
            return True
        return False

    def close(self) -> None:
        """Put the default table back, then close."""
        self.refresh()
        default = self.source / DEFAULT_NAME
        if default not in self.choices:
            ok = messagebox.askyesno(TITLE, f"No '{DEFAULT_NAME}' folder in {self.source}: the current table "
                                            "stays on the machine.\nClose anyway?", icon="warning", parent=self)
        elif self.installed == default and not self.modified:
            ok = True
        else:
            ok = self.put(default) or messagebox.askyesno(
                TITLE, f"'{DEFAULT_NAME}' could not be put back.\nClose anyway?", icon="warning", parent=self)
        if ok:
            self.destroy()


if __name__ == "__main__":
    paths = [Path(a) for a in sys.argv[1:]]
    src, dst, out = (paths + [SOURCE_DIR, TARGET_DIR, OUTPUT_DIR][len(paths):])[:3]
    try:
        App(src, dst, out).mainloop()
    except Exception as e:  # startup error, e.g. unreadable folder: show it (no console with pythonw)
        tk.Tk().withdraw()
        messagebox.showerror(TITLE, f"{type(e).__name__}: {e}")
