import glob
import os
import shlex
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QColor, QPen
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGraphicsRectItem,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollBar,
    QSlider,
    QSpinBox,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from scipy import signal
import soundfile as sf


if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
    OUTILS_DIR = sys._MEIPASS
else:
    OUTILS_DIR = os.path.dirname(os.path.abspath(__file__))

BIN_DIR = os.path.join(OUTILS_DIR, "bin")
MODELS_DIR = os.path.join(OUTILS_DIR, "models")
R_SCRIPTS_DIR = os.path.join(OUTILS_DIR, "r_scripts")
TABLES_REGIONS_DIR = os.path.join(OUTILS_DIR, "tables_regions")


DEFAULT_WAV_DIR = "/Users/mathysdussel/Desktop/TEST"
DEFAULT_TADARIDA_D_BIN = os.path.join(
    BIN_DIR, "TadaridaD.app", "Contents", "MacOS", "TadaridaD"
)
DEFAULT_TADARIDA_L_BIN = os.path.join(
    BIN_DIR, "TadaridaL.app", "Contents", "MacOS", "TadaridaL"
)
DEFAULT_R_CLASSIFY_SCRIPT = os.path.join(R_SCRIPTS_DIR, "TadaridaC_cli.R")
DEFAULT_LEARNER_FILE = os.path.join(MODELS_DIR, "ClassifEspHF3.learner")

SENTINEL_VALUES = {9999.0, -9999.0, 99999.0, -99999.0, 999999.0, -999999.0}


def _find_rscript() -> str | None:
    found = shutil.which("Rscript")
    if found:
        return found
    for candidate in (
        "/usr/local/bin/Rscript",
        "/opt/homebrew/bin/Rscript",
        "/Library/Frameworks/R.framework/Resources/bin/Rscript",
    ):
        if os.path.isfile(candidate):
            return candidate
    return None


def list_regions() -> list[str]:
    if not os.path.isdir(TABLES_REGIONS_DIR):
        return []
    return sorted(
        entry
        for entry in os.listdir(TABLES_REGIONS_DIR)
        if not entry.startswith(".")
        and os.path.isdir(os.path.join(TABLES_REGIONS_DIR, entry))
    )


def list_learners() -> list[str]:
    if not os.path.isdir(MODELS_DIR):
        return []
    return sorted(glob.glob(os.path.join(MODELS_DIR, "*.learner")))


def load_reference_list(filepath: str, fallback: list[str]) -> list[str]:
    if not filepath or not os.path.isfile(filepath):
        return fallback
    try:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            items = [line.strip() for line in f if line.strip()]
        return items if items else fallback
    except Exception:
        return fallback


def find_ta_for_wav(wav_path: str) -> str | None:
    if not wav_path:
        return None
    wav_dir = os.path.dirname(wav_path)
    stem = os.path.splitext(os.path.basename(wav_path))[0]
    candidates = [
        os.path.join(wav_dir, "txt", f"{stem}.ta"),
        os.path.join(wav_dir, f"{stem}.ta"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def find_error_log(cwd_path: str, wav_dir: str) -> str | None:
    candidates = [
        os.path.join(cwd_path, "log", "error.log"),
        os.path.join(wav_dir, "log", "error.log"),
        os.path.join(os.path.dirname(cwd_path), "log", "error.log"),
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None


def get_wav_duration_s(wav_path: str | None) -> float | None:
    if not wav_path or not os.path.isfile(wav_path):
        return None
    try:
        info = sf.info(wav_path)
        if info.frames > 0 and info.samplerate > 0:
            return float(info.frames) / float(info.samplerate)
        if info.duration and info.duration > 0:
            return float(info.duration)
    except Exception:
        pass
    return None


def _parse_numeric_col(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.strip().str.replace(",", ".", regex=False)
    return pd.to_numeric(cleaned, errors="coerce")


def _detect_time_scale(st_series: pd.Series, dur_wav: float | None) -> float:
    if dur_wav is None or dur_wav <= 0 or st_series is None:
        return 1.0
    valid_st = st_series[~st_series.isin(SENTINEL_VALUES)].dropna()
    if valid_st.empty:
        return 1.0
    max_st = float(valid_st.max())
    ratio = max_st / float(dur_wav)
    if ratio > 1.5:
        return float(max(1, round(ratio)))
    return 1.0


def _valid_series_mask(series: pd.Series, min_val: float, max_val: float) -> pd.Series:
    num = _parse_numeric_col(series)
    not_sentinel = ~num.isin(SENTINEL_VALUES)
    return num.notna() & not_sentinel & (num >= min_val) & (num <= max_val)


def load_ta_detections(
    ta_path: str | None,
    max_time_s: float | None = None,
    max_freq_khz: float | None = None,
    wav_path: str | None = None,
) -> tuple[pd.DataFrame, int, dict[str, int], float]:
    reasons = {
        "missing_cols_or_empty": 0,
        "sentinel_or_non_numeric": 0,
        "bad_sttime": 0,
        "bad_dur": 0,
        "bad_fmin": 0,
        "bad_fmax": 0,
        "fmax_le_fmin": 0,
        "end_gt_max_time": 0,
    }
    if not ta_path or not os.path.isfile(ta_path):
        return pd.DataFrame(), 0, reasons, 1.0

    try:
        raw = pd.read_csv(ta_path, sep="\t", engine="python", on_bad_lines="skip", dtype=str)
    except Exception:
        return pd.DataFrame(), 0, reasons, 1.0

    needed = {"StTime", "Dur", "Fmin", "Fmax"}
    if raw.empty or not needed.issubset(raw.columns):
        reasons["missing_cols_or_empty"] = len(raw)
        return pd.DataFrame(), len(raw), reasons, 1.0

    dur_wav = max_time_s if max_time_s is not None else get_wav_duration_s(wav_path)
    t_lim = dur_wav if dur_wav is not None else 3600.0
    f_lim = max_freq_khz if max_freq_khz is not None else 300.0

    df = raw.copy()
    for col in ("StTime", "Dur", "Fmin", "Fmax", "FreqMP"):
        if col in df.columns:
            df[col] = _parse_numeric_col(df[col])

    time_scale = _detect_time_scale(df["StTime"], dur_wav)
    if time_scale > 1.0:
        df["StTime_raw"] = df["StTime"]
        df["Dur_raw"] = df["Dur"]
        df["StTime"] = df["StTime"] / time_scale
        df["Dur"] = df["Dur"] / time_scale
    df["time_scale_applied"] = time_scale

    s_st = df["StTime"]
    s_dur = df["Dur"]
    s_fmin = df["Fmin"]
    s_fmax = df["Fmax"]

    has_sentinel = (
        s_st.isin(SENTINEL_VALUES)
        | s_dur.isin(SENTINEL_VALUES)
        | s_fmin.isin(SENTINEL_VALUES)
        | s_fmax.isin(SENTINEL_VALUES)
    )
    has_nan = s_st.isna() | s_dur.isna() | s_fmin.isna() | s_fmax.isna()
    c_sent_nan = ~(has_sentinel | has_nan)

    c_st = (s_st >= 0.0) & (s_st <= t_lim)
    c_dur = (s_dur >= 1e-5) & (s_dur <= t_lim)
    c_fmin = (s_fmin >= 0.0) & (s_fmin <= f_lim)
    c_fmax = (s_fmax >= 0.0) & (s_fmax <= f_lim)
    c_frel = s_fmax > s_fmin
    c_end = (s_st + s_dur) <= (t_lim + 0.05)

    reasons["sentinel_or_non_numeric"] = int((~c_sent_nan).sum())
    reasons["bad_sttime"] = int((c_sent_nan & ~c_st).sum())
    reasons["bad_dur"] = int((c_sent_nan & ~c_dur).sum())
    reasons["bad_fmin"] = int((c_sent_nan & ~c_fmin).sum())
    reasons["bad_fmax"] = int((c_sent_nan & ~c_fmax).sum())
    reasons["fmax_le_fmin"] = int((c_sent_nan & ~c_frel).sum())
    reasons["end_gt_max_time"] = int((c_sent_nan & c_st & c_dur & ~c_end).sum())

    mask = c_sent_nan & c_st & c_dur & c_fmin & c_fmax & c_frel & c_end
    clean = df.loc[mask].copy()

    if "FreqMP" in clean.columns:
        valid_fmp = _valid_series_mask(clean["FreqMP"], 0.0, f_lim)
        clean.loc[~valid_fmp, "FreqMP"] = np.nan

    if "CallNum" in clean.columns:
        clean["CallNum"] = _parse_numeric_col(clean["CallNum"])
        missing_cn = clean["CallNum"].isna()
        if missing_cn.any():
            clean.loc[missing_cn, "CallNum"] = np.arange(missing_cn.sum())
        clean["CallNum"] = clean["CallNum"].astype(int)
    else:
        clean["CallNum"] = np.arange(len(clean))

    rejected = max(0, len(raw) - len(clean))
    return clean.reset_index(drop=True), rejected, reasons, time_scale


def load_rejected_for_debug(
    ta_path: str | None,
    valid_df: pd.DataFrame,
    wav_path: str | None = None,
    max_time_s: float | None = None,
) -> pd.DataFrame:
    if not ta_path or not os.path.isfile(ta_path):
        return pd.DataFrame()
    try:
        raw = pd.read_csv(ta_path, sep="\t", engine="python", on_bad_lines="skip", dtype=str)
    except Exception:
        return pd.DataFrame()

    needed = {"StTime", "Dur", "Fmin", "Fmax"}
    if raw.empty or not needed.issubset(raw.columns):
        return pd.DataFrame()

    dur_wav = max_time_s if max_time_s is not None else get_wav_duration_s(wav_path)
    t_lim = dur_wav if dur_wav is not None else 3600.0

    df = raw.copy()
    for col in ("StTime", "Dur", "Fmin", "Fmax", "FreqMP"):
        if col in df.columns:
            df[col] = _parse_numeric_col(df[col])

    time_scale = _detect_time_scale(df["StTime"], dur_wav)
    if time_scale > 1.0:
        df["StTime"] = df["StTime"] / time_scale
        df["Dur"] = df["Dur"] / time_scale

    if "CallNum" in df.columns:
        df["CallNum"] = _parse_numeric_col(df["CallNum"]).fillna(-1).astype(int)
    else:
        df["CallNum"] = np.arange(len(df))

    not_sent = (
        ~df["StTime"].isin(SENTINEL_VALUES)
        & ~df["Dur"].isin(SENTINEL_VALUES)
        & ~df["Fmin"].isin(SENTINEL_VALUES)
        & ~df["Fmax"].isin(SENTINEL_VALUES)
    )
    plottable = (
        not_sent
        & df["StTime"].notna()
        & df["Dur"].notna()
        & df["Fmin"].notna()
        & df["Fmax"].notna()
        & (df["Dur"] > 0)
        & (df["Fmax"] > df["Fmin"])
        & (df["StTime"] >= 0)
        & (df["Fmin"] >= 0)
        & (df["StTime"] <= t_lim)
    )
    candidates = df.loc[plottable].copy()
    if candidates.empty:
        return pd.DataFrame()

    if not valid_df.empty:
        valid_keys = set(
            zip(
                valid_df["CallNum"].round(6),
                valid_df["StTime"].round(6),
                valid_df["Dur"].round(6),
                valid_df["Fmin"].round(6),
                valid_df["Fmax"].round(6),
            )
        )
        keep_mask = [
            (
                int(r["CallNum"]),
                round(float(r["StTime"]), 6),
                round(float(r["Dur"]), 6),
                round(float(r["Fmin"]), 6),
                round(float(r["Fmax"]), 6),
            )
            not in valid_keys
            for _, r in candidates.iterrows()
        ]
        candidates = candidates.loc[keep_mask].copy()

    return candidates.reset_index(drop=True)


class TadaridaStudio(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Tadarida Studio — D · Spectrogram & Label · C")
        self.resize(1440, 900)

        self.wav_files: list[str] = []
        self.labels_rows: list[list[str]] = []
        self.current_audio: np.ndarray | None = None
        self.current_sr: int | None = None
        self.current_db: np.ndarray | None = None
        self._spec_t_axis: np.ndarray | None = None
        self._spec_f_axis: np.ndarray | None = None
        self.spec_t_range = (0.0, 1.0)
        self.spec_f_range = (0.0, 100.0)
        self.ta_rect_items: list[QGraphicsRectItem] = []
        self._syncing_scrollbars = False
        self._is_running_d = False

        regions = list_regions()
        initial_region = "europe" if "europe" in regions else (regions[0] if regions else "")
        initial_tables_dir = (
            os.path.join(TABLES_REGIONS_DIR, initial_region)
            if initial_region
            else os.path.join(TABLES_REGIONS_DIR, "europe")
        )

        self.species_list = load_reference_list(
            os.path.join(initial_tables_dir, "especes.txt"),
            ["Pipspip", "Pippyg", "Myotis", "Buzz", "Noise"],
        )
        self.types_list = load_reference_list(
            os.path.join(initial_tables_dir, "types.txt"),
            ["echolo", "social", "buzz", "noise", "other"],
        )

        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)

        self._build_tab_spectrogram()
        self._build_tab_detect(regions, initial_region, initial_tables_dir)
        self._build_tab_classify()

        self.tabs.tabBar().moveTab(self.tabs.indexOf(self.tab_detect), 0)
        self.tabs.setCurrentIndex(0)

        self._scan_wav_folder()

    def _log_d(self, msg: str):
        self.log_d.append(msg)
        sb = self.log_d.verticalScrollBar()
        sb.setValue(sb.maximum())

    # =========================================================================
    # ONGLET 1 : DETECT (Tadarida-D)
    # =========================================================================
    def _build_tab_detect(self, regions: list[str], initial_region: str, initial_tables_dir: str):
        self.tab_detect = QWidget()
        layout = QHBoxLayout(self.tab_detect)

        left = QGroupBox("Paramètres Tadarida-D")
        form = QFormLayout(left)

        self.region_combo = QComboBox()
        self.region_combo.addItems(regions)
        if initial_region:
            self.region_combo.setCurrentText(initial_region)
        self.region_combo.currentTextChanged.connect(self._on_region_changed)

        self.wav_dir_input = QLineEdit(DEFAULT_WAV_DIR)
        btn_browse_wav = QPushButton("Parcourir...")
        btn_browse_wav.clicked.connect(self._browse_wav_dir)
        row_wav = QHBoxLayout()
        row_wav.addWidget(self.wav_dir_input)
        row_wav.addWidget(btn_browse_wav)

        self.bin_d_input = QLineEdit(DEFAULT_TADARIDA_D_BIN)
        self.cwd_d_input = QLineEdit(initial_tables_dir)

        self.t_threads_spin = QSpinBox()
        self.t_threads_spin.setRange(1, 32)
        self.t_threads_spin.setValue(1)

        self.x_expansion_combo = QComboBox()
        self.x_expansion_combo.addItem("1 (direct / non expansé)", 1)
        self.x_expansion_combo.addItem("10 (expansé x10)", 10)

        self.v_features_spin = QSpinBox()
        self.v_features_spin.setRange(1, 10)
        self.v_features_spin.setValue(1)

        self.f_band_combo = QComboBox()
        self.f_band_combo.addItem("1 (HF : 8 à 250 kHz)", 1)
        self.f_band_combo.addItem("2 (LF : 0.8 à 25 kHz)", 2)

        self.c_compress_chk = QCheckBox("-c : sortie compressée (.ta.gz / .tac)")
        self.c_compress_chk.setChecked(False)

        self.pass_cli_flags_chk = QCheckBox("Passer explicitement -t, -x, -v, -f")
        self.pass_cli_flags_chk.setChecked(True)

        self.subfolders_chk = QCheckBox("Inclure sous-dossiers (scan WAV)")
        self.subfolders_chk.stateChanged.connect(self._scan_wav_folder)

        self.pass_wav_list_chk = QCheckBox("Passer la liste des .wav (sinon le dossier)")
        self.pass_wav_list_chk.setChecked(False)

        self.timeout_spin = QSpinBox()
        self.timeout_spin.setRange(10, 3600)
        self.timeout_spin.setSuffix(" s")
        self.timeout_spin.setValue(300)

        self.extra_args_d = QLineEdit()
        self.extra_args_d.setPlaceholderText("Arguments CLI supplémentaires optionnels")

        self.btn_run_d = QPushButton("Lancer Détection (Tadarida-D)")
        self.btn_run_d.setStyleSheet("padding: 8px; font-weight: bold;")
        self.btn_run_d.clicked.connect(self._run_detection)

        form.addRow("Région / Tables :", self.region_combo)
        form.addRow("Dossier .wav :", row_wav)
        form.addRow("Binaire TadaridaD :", self.bin_d_input)
        form.addRow("Dossier tables (cwd) :", self.cwd_d_input)
        form.addRow("-t Threads :", self.t_threads_spin)
        form.addRow("-x Expansion :", self.x_expansion_combo)
        form.addRow("-v Features :", self.v_features_spin)
        form.addRow("-f Bande fréq :", self.f_band_combo)
        form.addRow("Timeout :", self.timeout_spin)
        form.addRow("", self.c_compress_chk)
        form.addRow("", self.pass_cli_flags_chk)
        form.addRow("", self.subfolders_chk)
        form.addRow("", self.pass_wav_list_chk)
        form.addRow("Args extra :", self.extra_args_d)
        form.addRow(self.btn_run_d)

        right = QVBoxLayout()
        right.addWidget(QLabel("Journal d'exécution, alertes error.log & contrôle des .ta"))
        self.log_d = QTextEdit()
        self.log_d.setReadOnly(True)
        right.addWidget(self.log_d)

        layout.addWidget(left, 1)
        layout.addLayout(right, 2)
        self.tabs.addTab(self.tab_detect, "1. Detect (D)")

    def _on_region_changed(self, region_name: str):
        if not region_name:
            return
        region_dir = os.path.join(TABLES_REGIONS_DIR, region_name)
        if not os.path.isdir(region_dir):
            return
        self.cwd_d_input.setText(region_dir)
        self.species_list = load_reference_list(
            os.path.join(region_dir, "especes.txt"), self.species_list
        )
        self.types_list = load_reference_list(
            os.path.join(region_dir, "types.txt"), self.types_list
        )
        self.species_edit.blockSignals(True)
        self.species_edit.clear()
        self.species_edit.addItems(self.species_list)
        self.species_edit.blockSignals(False)

        self.type_combo.blockSignals(True)
        self.type_combo.clear()
        self.type_combo.addItems(self.types_list)
        self.type_combo.blockSignals(False)

        self._log_d(f"[Région] Profil actif : {region_name} ({region_dir})")

    def _browse_wav_dir(self):
        folder = QFileDialog.getExistingDirectory(self, "Choisir le dossier .wav", self.wav_dir_input.text())
        if folder:
            self.wav_dir_input.setText(folder)
            if hasattr(self, "ta_dir_input"):
                self.ta_dir_input.setText(folder)
            self._scan_wav_folder()

    def _scan_wav_folder(self):
        folder = self.wav_dir_input.text().strip()
        if not os.path.isdir(folder):
            self._log_d(f"[Scan] Dossier introuvable : {folder}")
            return

        rec = self.subfolders_chk.isChecked()
        pat_low = os.path.join(folder, "**", "*.wav") if rec else os.path.join(folder, "*.wav")
        pat_up = os.path.join(folder, "**", "*.WAV") if rec else os.path.join(folder, "*.WAV")
        files = glob.glob(pat_low, recursive=rec) + glob.glob(pat_up, recursive=rec)
        self.wav_files = sorted(set(files))

        prev_selected = self.file_combo.currentData()
        self.file_combo.blockSignals(True)
        self.file_combo.clear()
        for f in self.wav_files:
            self.file_combo.addItem(os.path.basename(f), f)
        if prev_selected and prev_selected in self.wav_files:
            self.file_combo.setCurrentIndex(self.wav_files.index(prev_selected))
        self.file_combo.blockSignals(False)

        self._log_d(f"[Scan] {len(self.wav_files)} fichier(s) .wav détecté(s) dans : {folder}")
        if self.wav_files and self.current_audio is None:
            self._load_selected_wav()

    def _run_detection(self):
        if self._is_running_d:
            self._log_d("[Info] Une exécution de Tadarida-D est déjà en cours.")
            return

        self._scan_wav_folder()
        bin_path = self.bin_d_input.text().strip()
        cwd_path = self.cwd_d_input.text().strip()
        wav_dir = self.wav_dir_input.text().strip()

        if not os.path.isfile(bin_path):
            self._log_d(f"[Erreur] Binaire introuvable : {bin_path}")
            return
        if not os.path.isdir(cwd_path):
            self._log_d(f"[Erreur] Dossier tables (cwd) introuvable : {cwd_path}")
            return
        if not os.path.isdir(wav_dir):
            self._log_d(f"[Erreur] Dossier .wav introuvable : {wav_dir}")
            return

        cli_opts: list[str] = []
        if self.pass_cli_flags_chk.isChecked():
            cli_opts.extend([
                "-t", str(self.t_threads_spin.value()),
                "-x", str(self.x_expansion_combo.currentData()),
                "-v", str(self.v_features_spin.value()),
                "-f", str(self.f_band_combo.currentData()),
            ])
        if self.c_compress_chk.isChecked():
            cli_opts.append("-c")

        try:
            extra = shlex.split(self.extra_args_d.text().strip()) if self.extra_args_d.text().strip() else []
        except ValueError as e:
            self._log_d(f"[Erreur args extra] Syntaxe invalide : {e}")
            return

        if self.pass_wav_list_chk.isChecked():
            if not self.wav_files:
                self._log_d("[Erreur] Aucun fichier .wav à passer en argument.")
                return
            targets = self.wav_files
        else:
            targets = [wav_dir]

        args = [bin_path] + cli_opts + extra + targets
        self._log_d(f"[Détection] Commande : {' '.join(shlex.quote(a) for a in args)} (cwd={cwd_path})")

        self._is_running_d = True
        self.btn_run_d.setEnabled(False)
        QApplication.processEvents()

        err_lines: list[str] = []
        try:
            proc = subprocess.run(
                args,
                cwd=cwd_path,
                capture_output=True,
                text=True,
                timeout=self.timeout_spin.value(),
            )
            if proc.stdout:
                self._log_d(proc.stdout.strip())
            if proc.stderr:
                self._log_d(f"[stderr] {proc.stderr.strip()}")
            self._log_d(f"[Terminé] Code retour : {proc.returncode}")

            err_path = find_error_log(cwd_path, wav_dir)
            if err_path:
                with open(err_path, "r", encoding="utf-8", errors="ignore") as f:
                    err_lines = [line.strip() for line in f if line.strip()]
                if err_lines:
                    self._log_d(f"[Alertes error.log] {len(err_lines)} ligne(s) dans {err_path} :")
                    for el in err_lines[-20:]:
                        self._log_d(f"  ⚠ {el}")
                else:
                    self._log_d("[Alertes error.log] Aucune erreur signalée.")

            self._audit_ta_outputs(wav_dir, err_lines)
            self._render_ta_overlay()

        except subprocess.TimeoutExpired:
            self._log_d(f"[Erreur] Timeout dépassé ({self.timeout_spin.value()} s) lors de l'exécution de Tadarida-D.")
        except Exception as e:
            self._log_d(f"[Erreur exécution] {e}")
        finally:
            self._is_running_d = False
            self.btn_run_d.setEnabled(True)

    def _audit_ta_outputs(self, wav_dir: str, err_lines: list[str] | None = None):
        if not self.wav_files:
            return
        missing_ta: list[tuple[str, str]] = []
        stale_ta = []
        clean_counts = []
        err_text = "\n".join(err_lines or [])

        for wav_path in self.wav_files:
            ta_path = find_ta_for_wav(wav_path)
            base = os.path.basename(wav_path)
            if not ta_path:
                reason = "non généré"
                for line in (err_lines or []):
                    if base in line:
                        parts = line.split(":", 1)
                        reason = parts[1].strip() if len(parts) > 1 else line
                        break
                if reason == "non généré" and base in err_text:
                    reason = "voir error.log"
                missing_ta.append((base, reason))
                continue

            if os.path.getmtime(ta_path) < os.path.getmtime(wav_path):
                stale_ta.append(base)

            try:
                info = sf.info(wav_path)
                max_t = float(info.duration)
                max_f = float(info.samplerate) / 2000.0
            except Exception:
                max_t = 3600.0
                max_f = 300.0

            df, rejected, reasons, scale_applied = load_ta_detections(
                ta_path, max_time_s=max_t, max_freq_khz=max_f, wav_path=wav_path
            )
            non_zero = {k: v for k, v in reasons.items() if v > 0}
            detail = f" {non_zero}" if non_zero else ""
            scale_txt = f" [recalé /{int(scale_applied)}]" if scale_applied > 1.0 else ""
            clean_counts.append(f"{base}: {len(df)} valides (rejetées={rejected}{detail}){scale_txt}")

        self._log_d(
            f"[Audit .ta] {len(self.wav_files) - len(missing_ta)}/{len(self.wav_files)} .wav ont un .ta "
            f"| sans .ta={len(missing_ta)} | obsolètes={len(stale_ta)}"
        )
        if missing_ta:
            for base, reason in missing_ta[:15]:
                self._log_d(f"  · [sans .ta] {base} -> {reason}")
        if stale_ta:
            self._log_d("  ⚠ .ta plus anciens que le .wav : " + ", ".join(stale_ta[:10]))
        for entry in clean_counts[:20]:
            self._log_d(f"  · {entry}")

    # =========================================================================
    # ONGLET 2 : SPECTROGRAMME DYNAMIQUE & LABEL
    # =========================================================================
    def _build_tab_spectrogram(self):
        tab = QWidget()
        main_layout = QVBoxLayout(tab)

        top_bar = QHBoxLayout()
        self.file_combo = QComboBox()
        self.file_combo.setMinimumWidth(240)
        self.file_combo.currentIndexChanged.connect(self._load_selected_wav)

        btn_h_in = QPushButton("H+ (Temps)")
        btn_h_out = QPushButton("H- (Temps)")
        btn_v_in = QPushButton("V+ (Fréq)")
        btn_v_out = QPushButton("V- (Fréq)")
        btn_reset_zoom = QPushButton("Reset Vue")

        self.show_ta_chk = QCheckBox("Détections (.ta)")
        self.show_ta_chk.setChecked(True)
        self.show_ta_chk.stateChanged.connect(self._render_ta_overlay)

        self.filter_ta_chk = QCheckBox("Filtrer larges/hautes")
        self.filter_ta_chk.setChecked(False)
        self.filter_ta_chk.stateChanged.connect(self._render_ta_overlay)

        self.show_rejected_chk = QCheckBox("Rejetées (debug)")
        self.show_rejected_chk.setChecked(False)
        self.show_rejected_chk.stateChanged.connect(self._render_ta_overlay)

        self.lbl_ta_count = QLabel("0 cris (.ta)")

        btn_launch_l = QPushButton("Ouvrir Tadarida-L")
        btn_launch_l.clicked.connect(self._launch_tadarida_l)

        btn_h_in.clicked.connect(lambda: self._zoom_axis(x_factor=0.5, y_factor=1.0))
        btn_h_out.clicked.connect(lambda: self._zoom_axis(x_factor=2.0, y_factor=1.0))
        btn_v_in.clicked.connect(lambda: self._zoom_axis(x_factor=1.0, y_factor=0.5))
        btn_v_out.clicked.connect(lambda: self._zoom_axis(x_factor=1.0, y_factor=2.0))
        btn_reset_zoom.clicked.connect(self._reset_spec_view)

        top_bar.addWidget(QLabel("Fichier :"))
        top_bar.addWidget(self.file_combo)
        top_bar.addWidget(btn_h_in)
        top_bar.addWidget(btn_h_out)
        top_bar.addWidget(btn_v_in)
        top_bar.addWidget(btn_v_out)
        top_bar.addWidget(btn_reset_zoom)
        top_bar.addWidget(self.show_ta_chk)
        top_bar.addWidget(self.filter_ta_chk)
        top_bar.addWidget(self.show_rejected_chk)
        top_bar.addWidget(self.lbl_ta_count)
        top_bar.addWidget(btn_launch_l)

        dyn_bar = QHBoxLayout()
        self.nfft_combo = QComboBox()
        self.nfft_combo.addItems(["256", "512", "1024", "2048"])
        self.nfft_combo.setCurrentText("512")
        self.nfft_combo.currentTextChanged.connect(self._render_spectrogram)

        self.cmap_combo = QComboBox()
        self.cmap_combo.addItems(["inferno", "viridis", "magma", "turbo"])
        self.cmap_combo.currentTextChanged.connect(self._apply_colormap)

        self.db_floor_slider = QSlider(Qt.Orientation.Horizontal)
        self.db_floor_slider.setRange(-140, -30)
        self.db_floor_slider.setValue(-110)
        self.db_floor_slider.valueChanged.connect(self._update_levels)

        self.db_ceil_slider = QSlider(Qt.Orientation.Horizontal)
        self.db_ceil_slider.setRange(-60, 20)
        self.db_ceil_slider.setValue(-15)
        self.db_ceil_slider.valueChanged.connect(self._update_levels)

        btn_auto_db = QPushButton("Auto dB")
        btn_auto_db.clicked.connect(self._auto_calibrate_db)

        self.lbl_db_info = QLabel("Plage : -110 à -15 dB")

        self.crosshair_chk = QCheckBox("Réticule")
        self.crosshair_chk.setChecked(True)
        self.crosshair_chk.stateChanged.connect(self._toggle_crosshair)

        self.lbl_hover_info = QLabel("Curseur : t = -- s | f = -- kHz | -- dB")
        self.lbl_hover_info.setStyleSheet(
            "font-family: monospace; padding: 2px 8px; border-radius: 4px; "
            "background: #1b1e24; color: #e6edf3; border: 1px solid #30363d;"
        )

        dyn_bar.addWidget(QLabel("FFT :"))
        dyn_bar.addWidget(self.nfft_combo)
        dyn_bar.addWidget(QLabel("Palette :"))
        dyn_bar.addWidget(self.cmap_combo)
        dyn_bar.addWidget(QLabel("Plancher (dB) :"))
        dyn_bar.addWidget(self.db_floor_slider)
        dyn_bar.addWidget(QLabel("Plafond (dB) :"))
        dyn_bar.addWidget(self.db_ceil_slider)
        dyn_bar.addWidget(btn_auto_db)
        dyn_bar.addWidget(self.lbl_db_info)
        dyn_bar.addWidget(self.crosshair_chk)
        dyn_bar.addStretch()
        dyn_bar.addWidget(self.lbl_hover_info)

        pg.setConfigOptions(imageAxisOrder="row-major")
        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setBackground("#111317")
        self.plot_widget.setLabel("bottom", "Temps", units="s")
        self.plot_widget.setLabel("left", "Fréquence", units="kHz")
        self.plot_widget.showGrid(x=True, y=True, alpha=0.22)
        self.plot_widget.getAxis("bottom").setPen(pg.mkPen("#6e7681"))
        self.plot_widget.getAxis("left").setPen(pg.mkPen("#6e7681"))
        self.plot_widget.getAxis("bottom").setTextPen(pg.mkPen("#c9d1d9"))
        self.plot_widget.getAxis("left").setTextPen(pg.mkPen("#c9d1d9"))

        self.img_item = pg.ImageItem()
        self.plot_widget.addItem(self.img_item)
        self._apply_colormap(self.cmap_combo.currentText())

        cross_pen = pg.mkPen(color=(255, 255, 255, 130), width=1, style=Qt.PenStyle.DashLine)
        self.v_line = pg.InfiniteLine(angle=90, movable=False, pen=cross_pen)
        self.h_line = pg.InfiniteLine(angle=0, movable=False, pen=cross_pen)
        self.plot_widget.addItem(self.v_line, ignoreBounds=True)
        self.plot_widget.addItem(self.h_line, ignoreBounds=True)

        self._hover_proxy = pg.SignalProxy(
            self.plot_widget.scene().sigMouseMoved, rateLimit=60, slot=self._on_spec_mouse_moved
        )

        scrollbar_qss = """
        QScrollBar:horizontal {
            background: #22252a;
            height: 14px;
            border: 1px solid #3a3f47;
        }
        QScrollBar::handle:horizontal {
            background: #5c6675;
            min-width: 24px;
            border-radius: 3px;
        }
        QScrollBar:vertical {
            background: #22252a;
            width: 14px;
            border: 1px solid #3a3f47;
        }
        QScrollBar::handle:vertical {
            background: #5c6675;
            min-height: 24px;
            border-radius: 3px;
        }
        """

        self.h_scrollbar = QScrollBar(Qt.Orientation.Horizontal)
        self.h_scrollbar.setFixedHeight(14)
        self.h_scrollbar.setStyleSheet(scrollbar_qss)
        self.h_scrollbar.setRange(0, 1000)
        self.h_scrollbar.setPageStep(1000)

        self.v_scrollbar = QScrollBar(Qt.Orientation.Vertical)
        self.v_scrollbar.setFixedWidth(14)
        self.v_scrollbar.setStyleSheet(scrollbar_qss)
        self.v_scrollbar.setRange(0, 1000)
        self.v_scrollbar.setPageStep(1000)

        self.h_scrollbar.valueChanged.connect(self._on_h_scroll)
        self.v_scrollbar.valueChanged.connect(self._on_v_scroll)
        self.plot_widget.getViewBox().sigRangeChanged.connect(self._sync_scrollbars_from_view)

        spec_grid = QGridLayout()
        spec_grid.setContentsMargins(0, 0, 0, 0)
        spec_grid.setSpacing(2)
        spec_grid.addWidget(self.plot_widget, 0, 0)
        spec_grid.addWidget(self.v_scrollbar, 0, 1)
        spec_grid.addWidget(self.h_scrollbar, 1, 0)

        annot_bar = QHBoxLayout()
        self.species_edit = QComboBox()
        self.species_edit.setEditable(True)
        self.species_edit.addItems(self.species_list)
        self.species_edit.setMinimumWidth(160)

        self.type_combo = QComboBox()
        self.type_combo.setEditable(True)
        self.type_combo.addItems(self.types_list)

        self.conf_spin = QSpinBox()
        self.conf_spin.setRange(1, 3)
        self.conf_spin.setValue(2)
        self.comment_edit = QLineEdit()
        self.comment_edit.setPlaceholderText("Commentaire...")

        btn_add_label = QPushButton("Ajouter Label")
        btn_add_label.clicked.connect(self._add_label)
        btn_export_csv = QPushButton("Exporter Labels (.csv)")
        btn_export_csv.clicked.connect(self._export_labels)

        annot_bar.addWidget(self.species_edit)
        annot_bar.addWidget(self.type_combo)
        annot_bar.addWidget(QLabel("Conf :"))
        annot_bar.addWidget(self.conf_spin)
        annot_bar.addWidget(self.comment_edit)
        annot_bar.addWidget(btn_add_label)
        annot_bar.addWidget(btn_export_csv)

        self.labels_table = QTableWidget(0, 5)
        self.labels_table.setHorizontalHeaderLabels(["Fichier", "Espèce", "Type", "Conf", "Commentaire"])
        self.labels_table.setMaximumHeight(150)

        main_layout.addLayout(top_bar)
        main_layout.addLayout(dyn_bar)
        main_layout.addLayout(spec_grid, 4)
        main_layout.addLayout(annot_bar)
        main_layout.addWidget(self.labels_table, 1)

        self.tabs.addTab(tab, "2. Spectrogram & Label")

    def _apply_colormap(self, name: str):
        cmap = pg.colormap.get(name)
        if cmap is not None:
            self.img_item.setLookupTable(cmap.getLookupTable(0.0, 1.0, 256))

    def _toggle_crosshair(self):
        visible = self.crosshair_chk.isChecked()
        self.v_line.setVisible(visible)
        self.h_line.setVisible(visible)

    def _on_spec_mouse_moved(self, evt):
        pos = evt[0]
        if self.current_db is None or not self.plot_widget.sceneBoundingRect().contains(pos):
            return
        vb = self.plot_widget.getViewBox()
        mp = vb.mapSceneToView(pos)
        t_val = float(mp.x())
        f_val = float(mp.y())

        t_min, t_max = self.spec_t_range
        f_min, f_max = self.spec_f_range
        in_bounds = (t_min <= t_val <= t_max) and (f_min <= f_val <= f_max)

        if self.crosshair_chk.isChecked() and in_bounds:
            self.v_line.setPos(t_val)
            self.h_line.setPos(f_val)
            self.v_line.setVisible(True)
            self.h_line.setVisible(True)
        else:
            self.v_line.setVisible(False)
            self.h_line.setVisible(False)

        if not in_bounds:
            self.lbl_hover_info.setText("Curseur : t = -- s | f = -- kHz | -- dB")
            return

        db_txt = "-- dB"
        if (
            self._spec_t_axis is not None
            and self._spec_f_axis is not None
            and len(self._spec_t_axis) > 0
            and len(self._spec_f_axis) > 0
        ):
            t_idx = int(np.clip(np.searchsorted(self._spec_t_axis, t_val), 0, len(self._spec_t_axis) - 1))
            f_idx = int(np.clip(np.searchsorted(self._spec_f_axis, f_val), 0, len(self._spec_f_axis) - 1))
            if 0 <= f_idx < self.current_db.shape[0] and 0 <= t_idx < self.current_db.shape[1]:
                db_val = float(self.current_db[f_idx, t_idx])
                db_txt = f"{db_val:5.1f} dB"

        self.lbl_hover_info.setText(f"Curseur : t = {t_val:6.3f} s | f = {f_val:6.2f} kHz | {db_txt}")

    def _sync_scrollbars_from_view(self):
        if self._syncing_scrollbars or self.current_audio is None or self.current_sr is None:
            return
        self._syncing_scrollbars = True
        try:
            t_min, t_max = self.spec_t_range
            f_min, f_max = self.spec_f_range
            t_total = max(t_max - t_min, 1e-6)
            f_total = max(f_max - f_min, 1e-6)
            (x0, x1), (y0, y1) = self.plot_widget.getViewBox().viewRange()

            scale = 10000.0
            xw = max(min(x1 - x0, t_total), 1e-6)
            x_span = max(t_total - xw, 0.0)
            self.h_scrollbar.setRange(0, max(1, int(x_span * scale)))
            self.h_scrollbar.setPageStep(max(1, int(xw * scale)))
            self.h_scrollbar.setValue(int(max(0.0, min(x0 - t_min, x_span)) * scale))

            yw = max(min(y1 - y0, f_total), 1e-6)
            y_span = max(f_total - yw, 0.0)
            self.v_scrollbar.setRange(0, max(1, int(y_span * scale)))
            self.v_scrollbar.setPageStep(max(1, int(yw * scale)))
            v_val = max(0.0, min(f_max - y1, y_span))
            self.v_scrollbar.setValue(int(v_val * scale))
        finally:
            self._syncing_scrollbars = False

    def _on_h_scroll(self, val: int):
        if self._syncing_scrollbars or self.current_audio is None or self.current_sr is None:
            return
        self._syncing_scrollbars = True
        try:
            t_min, t_max = self.spec_t_range
            t_total = max(t_max - t_min, 1e-6)
            (cur_x0, cur_x1), _ = self.plot_widget.getViewBox().viewRange()
            w = min(cur_x1 - cur_x0, t_total)
            x0 = t_min + max(0.0, min(val / 10000.0, max(0.0, t_total - w)))
            self.plot_widget.setXRange(x0, x0 + w, padding=0.0)
        finally:
            self._syncing_scrollbars = False

    def _on_v_scroll(self, val: int):
        if self._syncing_scrollbars or self.current_audio is None or self.current_sr is None:
            return
        self._syncing_scrollbars = True
        try:
            f_min, f_max = self.spec_f_range
            f_total = max(f_max - f_min, 1e-6)
            _, (cur_y0, cur_y1) = self.plot_widget.getViewBox().viewRange()
            h = min(cur_y1 - cur_y0, f_total)
            y1 = max(f_min + h, min(f_max, f_max - (val / 10000.0)))
            self.plot_widget.setYRange(y1 - h, y1, padding=0.0)
        finally:
            self._syncing_scrollbars = False

    def _clear_ta_overlay(self):
        for item in self.ta_rect_items:
            self.plot_widget.removeItem(item)
        self.ta_rect_items.clear()

    def _render_ta_overlay(self):
        self._clear_ta_overlay()
        wav_path = self.file_combo.currentData()
        if not wav_path or self.current_audio is None or self.current_sr is None:
            self.lbl_ta_count.setText("0 cris (.ta)")
            return

        t_min, t_max = self.spec_t_range
        f_min, f_max = self.spec_f_range
        dur = max(t_max - t_min, 1e-6)
        wav_dur = get_wav_duration_s(wav_path)
        lim_t = wav_dur if wav_dur is not None else (t_max + 0.05)

        ta_path = find_ta_for_wav(wav_path)
        if not ta_path:
            self.lbl_ta_count.setText("0 cris (.ta)")
            return

        if os.path.exists(wav_path) and os.path.getmtime(ta_path) < os.path.getmtime(wav_path):
            self._log_d(f"⚠ [Obsolète] {os.path.basename(ta_path)} est plus ancien que {os.path.basename(wav_path)}.")

        df, rejected, _reasons, scale_applied = load_ta_detections(
            ta_path, max_time_s=lim_t, max_freq_khz=f_max + 0.5, wav_path=wav_path
        )
        rej_txt = f" [{rejected} rej.]" if rejected > 0 else ""
        scale_txt = f" [/{int(scale_applied)}]" if scale_applied > 1.0 else ""

        if df.empty:
            self.lbl_ta_count.setText(f"0 cris (.ta){rej_txt}{scale_txt}")
        else:
            valid = df[
                ((df["StTime"] + df["Dur"]) >= t_min)
                & (df["StTime"] <= t_max)
                & (df["Fmax"] >= f_min)
                & (df["Fmin"] <= f_max)
            ]

            if self.filter_ta_chk.isChecked():
                valid = valid[
                    (valid["Dur"] < dur * 0.95)
                    & ((valid["Fmax"] - valid["Fmin"]) <= 120.0)
                    & (valid["Fmax"] <= 160.0)
                ]

            self.lbl_ta_count.setText(f"{len(valid)}/{len(df)} cris (.ta){rej_txt}{scale_txt}")

            if self.show_ta_chk.isChecked() and not valid.empty:
                pen = QPen(QColor(0, 230, 118, 220))
                pen.setWidthF(1.0)
                pen.setCosmetic(True)
                brush = QColor(0, 230, 118, 18)

                for _, row in valid.iterrows():
                    x0 = max(t_min, float(row["StTime"]))
                    x1 = min(t_max, float(row["StTime"]) + float(row["Dur"]))
                    w = x1 - x0
                    y0 = max(f_min, min(f_max, float(row["Fmin"])))
                    y1 = max(f_min, min(f_max, float(row["Fmax"])))
                    h = y1 - y0
                    if w <= 0 or h <= 0:
                        continue

                    rect = QGraphicsRectItem(QRectF(x0, y0, w, h))
                    rect.setPen(pen)
                    rect.setBrush(brush)

                    fmp_txt = (
                        f"{float(row['FreqMP']):.1f} kHz"
                        if "FreqMP" in row and pd.notna(row["FreqMP"])
                        else "N/A"
                    )
                    rect.setToolTip(
                        f"Call #{int(row['CallNum'])} [VALIDE]\n"
                        f"Temps : {float(row['StTime']):.4f}s -> {float(row['StTime']) + float(row['Dur']):.4f}s "
                        f"(Dur: {float(row['Dur']) * 1000.0:.2f} ms)\n"
                        f"Fréq : {float(row['Fmin']):.1f} – {float(row['Fmax']):.1f} kHz (FreqMP: {fmp_txt})"
                    )
                    self.plot_widget.addItem(rect)
                    self.ta_rect_items.append(rect)

        if self.show_rejected_chk.isChecked():
            rej_df = load_rejected_for_debug(ta_path, df, wav_path=wav_path, max_time_s=lim_t)
            if not rej_df.empty:
                rej_pen = QPen(QColor(255, 82, 82, 200))
                rej_pen.setWidthF(1.0)
                rej_pen.setCosmetic(True)
                rej_brush = QColor(255, 82, 82, 16)

                for _, row in rej_df.iterrows():
                    st = float(row["StTime"])
                    dr = float(row["Dur"])
                    f0 = float(row["Fmin"])
                    f1 = float(row["Fmax"])
                    if (st + dr) < t_min or st > t_max or f1 < f_min or f0 > f_max:
                        continue
                    x0 = max(t_min, st)
                    x1 = min(t_max, st + dr)
                    w = x1 - x0
                    y0 = max(f_min, min(f_max, f0))
                    y1 = max(f_min, min(f_max, f1))
                    if w <= 0 or y1 <= y0:
                        continue

                    rect = QGraphicsRectItem(QRectF(x0, y0, w, y1 - y0))
                    rect.setPen(rej_pen)
                    rect.setBrush(rej_brush)
                    rect.setToolTip(
                        f"Call #{int(row['CallNum'])} [REJETÉE / DEBUG]\n"
                        f"Temps : {st:.4f}s -> {st + dr:.4f}s (Dur: {dr * 1000.0:.2f} ms)\n"
                        f"Fréq : {f0:.1f} – {f1:.1f} kHz"
                    )
                    self.plot_widget.addItem(rect)
                    self.ta_rect_items.append(rect)

    def _launch_tadarida_l(self):
        cwd_path = self.cwd_d_input.text().strip()
        wav_dir = self.wav_dir_input.text().strip()
        if not os.path.isfile(DEFAULT_TADARIDA_L_BIN):
            QMessageBox.warning(self, "Tadarida-L", f"Binaire introuvable : {DEFAULT_TADARIDA_L_BIN}")
            return
        try:
            subprocess.Popen([DEFAULT_TADARIDA_L_BIN, wav_dir], cwd=cwd_path)
            self._log_d(f"[Tadarida-L] Lancé sur {wav_dir} (cwd={cwd_path})")
        except Exception as e:
            QMessageBox.warning(self, "Tadarida-L", f"Erreur lancement : {e}")

    def _load_selected_wav(self):
        wav_path = self.file_combo.currentData()
        if not wav_path or not os.path.isfile(wav_path):
            return
        try:
            data, sr = sf.read(wav_path, always_2d=False)
            if data.ndim > 1:
                data = data[:, 0]
            self.current_audio = np.asarray(data, dtype=np.float32)
            self.current_sr = int(sr)
            self._render_spectrogram()
        except Exception as e:
            QMessageBox.warning(self, "Lecture WAV", f"Impossible de lire {wav_path} :\n{e}")

    def _render_spectrogram(self):
        if self.current_audio is None or self.current_sr is None:
            return
        if len(self.current_audio) < 16:
            return

        nperseg = min(int(self.nfft_combo.currentText()), len(self.current_audio))
        noverlap = int(nperseg * 0.75)

        f, t, sxx = signal.spectrogram(
            self.current_audio,
            fs=self.current_sr,
            nperseg=nperseg,
            noverlap=noverlap,
            scaling="spectrum",
            mode="magnitude",
        )
        db = 20.0 * np.log10(np.maximum(sxx, 1e-12))
        self.current_db = db
        f_khz = f / 1000.0
        self._spec_t_axis = np.asarray(t, dtype=float)
        self._spec_f_axis = np.asarray(f_khz, dtype=float)

        t_start = float(t[0]) if len(t) > 0 else 0.0
        t_end = float(t[-1]) if len(t) > 0 else (len(self.current_audio) / float(self.current_sr))
        f_min_khz = float(f_khz[0]) if len(f_khz) > 0 else 0.0
        f_max_khz = float(f_khz[-1]) if len(f_khz) > 0 else ((self.current_sr / 2.0) / 1000.0)

        self.spec_t_range = (t_start, max(t_end, t_start + 1e-6))
        self.spec_f_range = (f_min_khz, max(f_max_khz, f_min_khz + 1e-6))

        self.img_item.setImage(db, autoLevels=False)
        self.img_item.setRect(
            QRectF(
                self.spec_t_range[0],
                self.spec_f_range[0],
                self.spec_t_range[1] - self.spec_t_range[0],
                self.spec_f_range[1] - self.spec_f_range[0],
            )
        )
        self._update_levels()
        self._reset_spec_view()
        self._render_ta_overlay()

    def _auto_calibrate_db(self):
        if self.current_db is None or self.current_db.size == 0:
            return
        p_low = float(np.percentile(self.current_db, 10))
        p_high = float(np.percentile(self.current_db, 99.5))
        floor_val = int(np.clip(round(p_low), self.db_floor_slider.minimum(), self.db_floor_slider.maximum()))
        ceil_val = int(np.clip(round(p_high), self.db_ceil_slider.minimum(), self.db_ceil_slider.maximum()))
        if ceil_val <= floor_val + 5:
            ceil_val = min(self.db_ceil_slider.maximum(), floor_val + 10)

        self.db_floor_slider.blockSignals(True)
        self.db_ceil_slider.blockSignals(True)
        self.db_floor_slider.setValue(floor_val)
        self.db_ceil_slider.setValue(ceil_val)
        self.db_floor_slider.blockSignals(False)
        self.db_ceil_slider.blockSignals(False)
        self._update_levels()

    def _update_levels(self):
        vmin = self.db_floor_slider.value()
        vmax = self.db_ceil_slider.value()
        if vmax <= vmin + 5:
            vmax = vmin + 5
        self.lbl_db_info.setText(f"Plage : {vmin} à {vmax} dB")
        self.img_item.setLevels((vmin, vmax))

    def _zoom_axis(self, x_factor: float, y_factor: float):
        self.plot_widget.getViewBox().scaleBy((x_factor, y_factor))
        self._sync_scrollbars_from_view()

    def _reset_spec_view(self):
        if self.current_audio is None or self.current_sr is None:
            return
        t_min, t_max = self.spec_t_range
        f_min, f_max = self.spec_f_range
        self.plot_widget.setLimits(
            xMin=t_min,
            xMax=t_max,
            yMin=f_min,
            yMax=f_max,
        )
        self.plot_widget.setXRange(t_min, t_max, padding=0.0)
        self.plot_widget.setYRange(f_min, min(f_max, 130.0), padding=0.0)
        self._sync_scrollbars_from_view()

    def _add_label(self):
        fname = self.file_combo.currentText()
        if not fname:
            return
        row = [
            fname,
            self.species_edit.currentText().strip(),
            self.type_combo.currentText().strip(),
            str(self.conf_spin.value()),
            self.comment_edit.text().strip(),
        ]
        self.labels_rows.append(row)
        r_idx = self.labels_table.rowCount()
        self.labels_table.insertRow(r_idx)
        for c_idx, val in enumerate(row):
            self.labels_table.setItem(r_idx, c_idx, QTableWidgetItem(val))

    def _export_labels(self):
        if not self.labels_rows:
            QMessageBox.information(self, "Export", "Aucun label à exporter.")
            return
        out_path, _ = QFileDialog.getSaveFileName(
            self, "Enregistrer les labels", "tadarida_labels.csv", "CSV (*.csv)"
        )
        if out_path:
            df = pd.DataFrame(
                self.labels_rows, columns=["file", "species", "type", "confidence", "comment"]
            )
            df.to_csv(out_path, index=False)
            QMessageBox.information(self, "Export", f"Labels exportés vers :\n{out_path}")

    # =========================================================================
    # ONGLET 3 : CLASSIFY (Tadarida-C / R)
    # =========================================================================
    def _build_tab_classify(self):
        tab = QWidget()
        layout = QHBoxLayout(tab)

        left = QGroupBox("Classification (Tadarida-C / R)")
        form = QFormLayout(left)

        self.ta_dir_input = QLineEdit(DEFAULT_WAV_DIR)
        self.r_script_input = QLineEdit(DEFAULT_R_CLASSIFY_SCRIPT)
        self.r_script_input.setPlaceholderText(f"Ex: {R_SCRIPTS_DIR}/TadaridaC_cli.R")

        self.learner_preset_combo = QComboBox()
        learners = list_learners()
        for lp in learners:
            self.learner_preset_combo.addItem(os.path.basename(lp), lp)
        self.learner_preset_combo.currentIndexChanged.connect(self._on_learner_preset_changed)

        self.learner_input = QLineEdit(DEFAULT_LEARNER_FILE)
        self.learner_input.setPlaceholderText(f"Ex: {MODELS_DIR}/ClassifEspHF3.learner")

        self.clf_mode_combo = QComboBox()
        self.clf_mode_combo.addItems(["Script R / Tadarida-C", "Inventaire des .ta"])

        self.btn_run_c = QPushButton("Lancer Classification (C)")
        self.btn_run_c.setStyleSheet("padding: 8px; font-weight: bold;")
        self.btn_run_c.clicked.connect(self._run_classify)

        form.addRow("Dossier projet / .ta :", self.ta_dir_input)
        form.addRow("Script R (.R) :", self.r_script_input)
        form.addRow("Modèles (models/) :", self.learner_preset_combo)
        form.addRow("Classifieur (.learner) :", self.learner_input)
        form.addRow("Mode :", self.clf_mode_combo)
        form.addRow(self.btn_run_c)

        right = QVBoxLayout()
        right.addWidget(QLabel("Sorties & prédictions"))
        self.log_c = QTextEdit()
        self.log_c.setReadOnly(True)
        right.addWidget(self.log_c)

        layout.addWidget(left, 1)
        layout.addLayout(right, 2)
        self.tabs.addTab(tab, "3. Classify (C)")

    def _on_learner_preset_changed(self, idx: int):
        lp = self.learner_preset_combo.itemData(idx)
        if lp:
            self.learner_input.setText(lp)

    def _resolve_ta_target_dir(self, ta_dir: str) -> str:
        root_ta = glob.glob(os.path.join(ta_dir, "*.ta"))
        sub_txt = os.path.join(ta_dir, "txt")
        if not root_ta and os.path.isdir(sub_txt):
            return sub_txt
        return ta_dir

    def _display_idtot_summary(self, ta_dir: str):
        norm_dir = os.path.abspath(ta_dir)
        base_dir = os.path.dirname(norm_dir) if os.path.basename(norm_dir) == "txt" else norm_dir
        candidates = [
            os.path.join(base_dir, f"{os.path.basename(base_dir)}_IdTot.csv"),
            f"{norm_dir}_IdTot.csv",
            f"{base_dir}_IdTot.csv",
        ]
        csv_path = next((p for p in candidates if os.path.isfile(p)), None)
        if not csv_path:
            return

        try:
            df = pd.read_csv(csv_path, sep=";")
        except Exception as e:
            self.log_c.append(f"[Résumé IdTot] Impossible de lire {csv_path} : {e}")
            return

        if df.empty:
            self.log_c.append(f"[Résumé IdTot] {os.path.basename(csv_path)} est vide.")
            return

        cols = [c for c in ["Group.1", "Order", "Espece", "Score", "FreqM", "Tstart", "Tend"] if c in df.columns]
        self.log_c.append(f"\n[Résumé IdTot] {len(df)} ligne(s) dans {csv_path} :")
        if cols:
            self.log_c.append(df[cols].to_string(index=False))

        if "Espece" in df.columns:
            counts = df["Espece"].value_counts().to_dict()
            self.log_c.append("Répartition espèces : " + ", ".join(f"{k}={v}" for k, v in counts.items()))

    def _run_classify(self):
        ta_dir = self.ta_dir_input.text().strip()
        if not os.path.isdir(ta_dir):
            self.log_c.append(f"[Erreur] Dossier introuvable : {ta_dir}")
            return

        ta_files = sorted(
            set(
                glob.glob(os.path.join(ta_dir, "*.ta"))
                + glob.glob(os.path.join(ta_dir, "txt", "*.ta"))
            )
        )
        self.log_c.append(
            f"[Classify] {len(ta_files)} fichier(s) .ta trouvé(s) dans {ta_dir} (et sous-dossier txt/)"
        )

        if self.clf_mode_combo.currentText() == "Inventaire des .ta":
            for tf in ta_files[:25]:
                self.log_c.append(f"  - {os.path.basename(tf)}")
            if len(ta_files) > 25:
                self.log_c.append(f"  ... et {len(ta_files) - 25} autres.")
            return

        r_script = self.r_script_input.text().strip()
        learner_path = self.learner_input.text().strip()
        target_ta_dir = self._resolve_ta_target_dir(ta_dir)

        if not r_script or not os.path.isfile(r_script):
            self.log_c.append(
                "[Info] Aucun script R valide renseigné : indique un chemin .R pour lancer la classification."
            )
            return

        if not learner_path or not os.path.isfile(learner_path):
            self.log_c.append(
                f"[Erreur] Fichier classifieur (.learner) introuvable : {learner_path}"
            )
            return

        rscript_bin = _find_rscript()
        if not rscript_bin:
            self.log_c.append(
                "[Erreur] Binaire 'Rscript' introuvable (vérifié : /usr/local/bin/Rscript, /opt/homebrew/bin/Rscript)."
            )
            return

        cmd = [rscript_bin, r_script, target_ta_dir, learner_path]
        self.log_c.append(f"[R] Exécution : {' '.join(shlex.quote(a) for a in cmd)} (cwd={R_SCRIPTS_DIR})")
        QApplication.processEvents()
        try:
            proc = subprocess.run(
                cmd,
                cwd=R_SCRIPTS_DIR if os.path.isdir(R_SCRIPTS_DIR) else None,
                capture_output=True,
                text=True,
                check=False,
                timeout=300,
            )
            if proc.stdout:
                self.log_c.append(proc.stdout.strip())
            if proc.stderr:
                self.log_c.append(f"[stderr] {proc.stderr.strip()}")
            self.log_c.append(f"[R] Code retour : {proc.returncode}")
            if proc.returncode == 0:
                self._display_idtot_summary(target_ta_dir)
        except Exception as e:
            self.log_c.append(f"[Erreur Rscript] {e}")


def main():
    app = QApplication(sys.argv)
    win = TadaridaStudio()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
