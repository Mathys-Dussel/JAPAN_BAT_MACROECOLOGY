import shutil
from pathlib import Path
import pandas as pd

BASE_TADARIDA_DIR = Path(
    "/Users/mathysdussel/Documents/ETUDES/STAGES/MACROECO/STAGE/TADARIDA"
)
MANIFEST_CSV = BASE_TADARIDA_DIR / "ChirosetEurope_manifest_v1.csv"
AUDIO_ROOT = BASE_TADARIDA_DIR / "DONNEES_TESTS" / "ChirosetEurope" / "audio"
OUT_RSDB_DIR = Path("/Users/mathysdussel/TADARIDA_RSDB_MS")
ESPECES_TXT = (
    BASE_TADARIDA_DIR
    / "OUTILS_MIN"
    / "tables_regions"
    / "europe"
    / "especes.txt"
)

TARGET_SOURCE: str | None = "ms"
TARGET_EXPANSION: float = 1.0
MIN_TRAIN_SAMPLES = 20
INCLUDE_VAL_IN_TEST = False
DEFAULT_TYPE_LABEL = "echolo"
DEFAULT_OBS_LABEL = "CSE"

LATIN_TO_CODE = {
    "Barbastella barbastellus": "Barbar",
    "Cnephaeus nilssonii": "Eptnil",
    "Cnephaeus serotinus": "Eptser",
    "Hypsugo savii": "Hypsav",
    "Miniopterus schreibersii": "Minsch",
    "Myotis alcathoe": "Myoalc",
    "Myotis bechsteinii": "Myobec",
    "Myotis blythii": "Myobly",
    "Myotis brandtii": "Myobra",
    "Myotis capaccinii": "Myocap",
    "Myotis dasycneme": "Myodas",
    "Myotis daubentonii": "Myodau",
    "Myotis davidii": "Myodav",
    "Myotis emarginatus": "Myoema",
    "Myotis myotis": "Myomyo",
    "Myotis mystacinus": "Myomys",
    "Myotis nattereri": "Myonat",
    "Nyctalus lasiopterus": "Nyclas",
    "Nyctalus leisleri": "Nyclei",
    "Nyctalus noctula": "Nycnoc",
    "Pipistrellus hanaki": "Piphan",
    "Pipistrellus kuhlii": "Pipkuh",
    "Pipistrellus maderensis": "Pipmad",
    "Pipistrellus nathusii": "Pipnat",
    "Pipistrellus pipistrellus": "Pippip",
    "Pipistrellus pygmaeus": "Pippyg",
    "Plecotus auritus": "Pleast",
    "Plecotus austriacus": "Pleaus",
    "Rhinolophus blasii": "Rhibla",
    "Rhinolophus euryale": "Rhieur",
    "Rhinolophus ferrumequinum": "Rhifer",
    "Rhinolophus hipposideros": "Rhihip",
    "Rhinolophus mehelyi": "Rhimeh",
    "Tadarida teniotis": "Tadten",
    "Vespertilio murinus": "Vesmur",
}


def load_allowed_codes(especes_path: Path) -> set[str] | None:
    if not especes_path.is_file():
        return None
    codes = {
        line.strip()
        for line in especes_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        if line.strip()
    }
    return codes if codes else None


def resolve_wav_source(row: pd.Series, audio_root: Path) -> Path | None:
    raw_rel = str(row.get("file_path", "")).strip().lstrip("/")
    fname = str(row.get("file_name", "")).strip()
    src = str(row.get("source", "")).strip()
    latin_dir = str(row.get("latin", "")).strip().replace(" ", "_")

    candidates = []
    if raw_rel:
        candidates.append(audio_root / raw_rel)
        if raw_rel.startswith("data/audio/"):
            candidates.append(audio_root / raw_rel.removeprefix("data/audio/"))
        if raw_rel.startswith("audio/"):
            candidates.append(audio_root / raw_rel.removeprefix("audio/"))
    if fname and src and latin_dir:
        candidates.append(audio_root / src / latin_dir / fname)
    if fname:
        candidates.append(audio_root / fname)

    for c in candidates:
        if c.is_file():
            return c
    return None


def write_eti_file(eti_path: Path, species_code: str, row: pd.Series, type_label: str = DEFAULT_TYPE_LABEL) -> None:
    site = str(row.get("group_key", "") or "unknown").replace("\t", " ").replace("\n", " ")
    comment = str(row.get("chiroset_id", "") or "").replace("\t", " ").replace("\n", " ")
    materiel = str(row.get("device", "") or "unknown").replace("\t", " ").replace("\n", " ")
    date_val = str(row.get("date", "") or "").replace("\t", " ").replace("\n", " ")
    auteur = str(row.get("recordist", "") or "unknown").replace("\t", " ").replace("\n", " ")
    header = "Cri\tEspece\tType\tIndice\tZone\tSite\tCommentaire\tMateriel\tConfidentiel\tDate\tAuteur\tEtiqueteur"
    line = f"0\t{species_code}\t{type_label}\t3\tEU\t{site}\t{comment}\t{materiel}\tno\t{date_val}\t{auteur}\t{DEFAULT_OBS_LABEL}"
    eti_path.write_text(f"{header}\n{line}\n", encoding="utf-8")


def main() -> None:
    if not MANIFEST_CSV.is_file():
        raise FileNotFoundError(f"Manifeste introuvable : {MANIFEST_CSV}")
    if not AUDIO_ROOT.is_dir():
        raise FileNotFoundError(f"Dossier audio introuvable : {AUDIO_ROOT}")

    df = pd.read_csv(MANIFEST_CSV, low_memory=False)
    allowed_codes = load_allowed_codes(ESPECES_TXT)

    exp_series = pd.to_numeric(df["time_expansion_factor"], errors="coerce")
    cond = (
        (exp_series == TARGET_EXPANSION)
        & (df["background_species"].isna())
        & (~df["audio_quality"].isin(["D", "E"]))
    )
    if TARGET_SOURCE is not None:
        cond = cond & (df["source"] == TARGET_SOURCE)

    filtered = df[cond].copy()
    filtered["species_code"] = filtered["latin"].map(LATIN_TO_CODE)
    filtered = filtered.dropna(subset=["species_code"])

    if allowed_codes is not None:
        filtered = filtered[filtered["species_code"].isin(allowed_codes)]

    train_counts = filtered[filtered["split"] == "train"]["species_code"].value_counts()
    valid_codes = set(train_counts[train_counts >= MIN_TRAIN_SAMPLES].index)
    selected = filtered[filtered["species_code"].isin(valid_codes)].copy()

    splits_to_keep = {"train", "test"} | ({"val"} if INCLUDE_VAL_IN_TEST else set())
    selected = selected[selected["split"].isin(splits_to_keep)].copy()

    copied_records = []
    missing_files = 0

    for _, row in selected.iterrows():
        src_wav = resolve_wav_source(row, AUDIO_ROOT)
        if src_wav is None:
            missing_files += 1
            continue

        split_name = "test" if (INCLUDE_VAL_IN_TEST and row["split"] == "val") else row["split"]
        target_wav_dir = OUT_RSDB_DIR / split_name / "wav"
        target_eti_dir = OUT_RSDB_DIR / split_name / "eti"
        target_wav_dir.mkdir(parents=True, exist_ok=True)
        target_eti_dir.mkdir(parents=True, exist_ok=True)

        unique_stem = f"{row['chiroset_id']}_{src_wav.stem}".replace(" ", "_")
        dst_wav = target_wav_dir / f"{unique_stem}.wav"
        dst_eti = target_eti_dir / f"{unique_stem}.eti"

        if not dst_wav.exists():
            shutil.copy2(src_wav, dst_wav)
        write_eti_file(dst_eti, str(row["species_code"]), row)

        copied_records.append(
            {
                "split": split_name,
                "species_code": row["species_code"],
                "latin": row["latin"],
                "source": row["source"],
                "time_expansion_factor": row["time_expansion_factor"],
                "chiroset_id": row["chiroset_id"],
                "country": row["country"],
                "device": row["device"],
                "sampling_rate": row["sampling_rate"],
                "group_key": row["group_key"],
                "wav_file": str(dst_wav),
                "eti_file": str(dst_eti),
            }
        )

    summary_df = pd.DataFrame(copied_records)
    OUT_RSDB_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = OUT_RSDB_DIR / "rsdb_selection_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    print(f"Fichiers copiés : {len(summary_df)} (fichiers non trouvés sur disque : {missing_files})")
    if not summary_df.empty:
        print("\nRépartition par espèce et split :")
        print(pd.crosstab(summary_df["species_code"], summary_df["split"], margins=True))
    print(f"\nRésumé sauvegardé dans : {summary_path}")


if __name__ == "__main__":
    main()
