"""Genel amaçlı veri yükleme, profil çıkarma, yapılandırılabilir temizleme ve öznitelik skorlama."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import OrdinalEncoder

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "dataset.csv"
RANDOM_STATE = 42

SPOTIFY_DEFAULT_DROP = {"Unnamed: 0", "track_id", "artists", "album_name", "track_name"}

MISSING_STRATEGIES: Dict[str, str] = {
    "Eksik satırları sil (dropna)": "drop_rows",
    "Eksikleri doldur (Sayısal: Medyan, Kategorik: Mod)": "impute",
}

OUTLIER_STRATEGIES: Dict[str, str] = {
    "Dokunma (Kapalı)": "none",
    "IQR ile Sınırla (Winsorize / Kırp)": "iqr_clip",
    "IQR Dışındaki Satırları Sil": "iqr_drop",
}

ZERO_RULES: Dict[str, str] = {
    "Dokunma": "keep",
    "<= 0 satırlarını sil": "drop_le_zero",
    "< 0 (negatif) satırlarını sil": "drop_lt_zero",
    "0 değerlerini pozitif medyanla doldur": "fill_zero_median",
}


@dataclass
class CleaningConfig:
    """Kullanıcı tarafından arayüzden yapılandırılabilen veri temizleme ayarları."""

    missing_strategy: str = "drop_rows"  # "drop_rows" | "impute"
    missing_tokens: str = "?, N/A, NA, null, None"
    drop_exact_duplicates: bool = False
    drop_constant_columns: bool = True
    high_missing_threshold: int = 80  # %20 - %100
    outlier_strategy: str = "none"  # "none" | "iqr_clip" | "iqr_drop"
    zero_rules: Dict[str, str] = field(default_factory=dict)


MAIN_CATEGORY_GROUPS: Dict[str, List[str]] = {
    "Rock & Metal": [
        "rock", "alt-rock", "alternative", "hard-rock", "punk", "punk-rock",
        "grunge", "emo", "goth", "psych-rock", "rock-n-roll", "rockabilly",
        "j-rock", "metal", "heavy-metal", "black-metal", "death-metal",
        "metalcore", "grindcore", "hardcore", "industrial", "ska", "garage",
    ],
    "Electronic & Dance": [
        "electronic", "electro", "edm", "house", "deep-house", "chicago-house",
        "progressive-house", "techno", "detroit-techno", "minimal-techno",
        "trance", "dubstep", "drum-and-bass", "breakbeat", "hardstyle",
        "club", "dance", "idm", "j-dance", "party", "happy",
    ],
    "Pop & Indie": [
        "pop", "indie", "indie-pop", "power-pop", "synth-pop", "k-pop",
        "j-pop", "j-idol", "cantopop", "mandopop", "pop-film", "british",
        "swedish", "french", "german", "spanish", "turkish", "iranian",
        "indian", "malay", "anime",
    ],
    "Hip-Hop, R&B & Funk": [
        "hip-hop", "r-n-b", "soul", "funk", "groove", "disco", "trip-hop",
        "afrobeat", "dancehall", "reggae", "dub", "gospel",
    ],
    "Latin & Brazilian": [
        "latin", "latino", "reggaeton", "salsa", "samba", "tango", "brazil",
        "forro", "mpb", "pagode", "sertanejo",
    ],
    "Classical & Ambient": [
        "classical", "opera", "piano", "ambient", "new-age", "chill", "sleep",
        "study", "sad", "romance",
    ],
    "Acoustic & Folk": [
        "acoustic", "folk", "country", "bluegrass", "honky-tonk",
        "singer-songwriter", "songwriter", "guitar", "world-music",
    ],
    "Jazz & Blues": ["jazz", "blues"],
    "Kids & Musical": ["children", "kids", "disney", "show-tunes"],
    "Comedy": ["comedy"],
}

GENRE_TO_MAIN_CATEGORY: Dict[str, str] = {
    genre: category
    for category, genres in MAIN_CATEGORY_GROUPS.items()
    for genre in genres
}

SPOTIFY_GENRE_SET = set(GENRE_TO_MAIN_CATEGORY.keys())


def read_raw_csv(path: Path | str) -> pd.DataFrame:
    """CSV dosyasını ayırıcı ve karakter kodlamasını otomatik algılayarak okur."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Veri seti bulunamadı: {csv_path}")

    last_error: Optional[Exception] = None
    for encoding in ("utf-8", "utf-8-sig", "cp1254", "latin1"):
        try:
            df = pd.read_csv(csv_path, encoding=encoding)
            if df.shape[1] == 1:
                df_auto = pd.read_csv(csv_path, encoding=encoding, sep=None, engine="python")
                if df_auto.shape[1] > 1:
                    df = df_auto
            if df.empty or df.shape[1] < 2:
                raise ValueError("CSV dosyası en az 2 sütun ve veri satırı içermelidir.")
            return df
        except UnicodeDecodeError as exc:
            last_error = exc
            continue

    raise ValueError(f"CSV dosyası okunamadı: {last_error}")


def guess_target_and_id_columns(df: pd.DataFrame) -> Tuple[str, Optional[str]]:
    """Veri seti için en olası hedef sütunu ve tekilleştirme ID sütununu tahmin eder."""
    cols = list(df.columns)

    id_col: Optional[str] = None
    if "track_id" in cols:
        id_col = "track_id"
    else:
        for col in cols:
            low = str(col).strip().lower()
            if low in ("id", "track_id", "user_id", "customer_id", "record_id") and df[col].nunique() > len(df) * 0.5:
                id_col = col
                break

    for preferred in ("track_genre", "genre", "target", "label", "class", "species", "category", "y"):
        for col in cols:
            if str(col).strip().lower() == preferred:
                return col, id_col

    for col in reversed(cols):
        if col == id_col or str(col).startswith("Unnamed:"):
            continue
        nunique = df[col].nunique(dropna=True)
        if 2 <= nunique <= 150:
            return col, id_col

    return cols[-1], id_col


def get_default_cleaning_config(raw_df: pd.DataFrame, target_col: str) -> CleaningConfig:
    """Veri setine uygun varsayılan CleaningConfig oluşturur."""
    zero_rules: Dict[str, str] = {}
    cols = set(raw_df.columns)
    if target_col == "track_genre" and {"duration_ms", "tempo", "track_id"}.issubset(cols):
        zero_rules["duration_ms"] = "drop_le_zero"
        zero_rules["tempo"] = "fill_zero_median"
    return CleaningConfig(zero_rules=zero_rules)


def _parse_missing_tokens(tokens_str: str) -> List[str]:
    return [tok.strip() for tok in tokens_str.split(",") if tok.strip()]


def _apply_missing_tokens(df: pd.DataFrame, tokens_str: str) -> pd.DataFrame:
    tokens = _parse_missing_tokens(tokens_str)
    if not tokens:
        return df
    token_set = set(tokens)
    out = df.copy()
    obj_cols = out.select_dtypes(include=["object", "string"]).columns
    for col in obj_cols:
        stripped = out[col].astype(str).str.strip()
        mask = stripped.isin(token_set)
        if mask.any():
            out.loc[mask, col] = np.nan
    return out


def profile_columns(
    raw_df: pd.DataFrame,
    target_col: str,
    id_col: Optional[str] = None,
    missing_tokens: str = "",
) -> List[Dict[str, Any]]:
    """Her sütun için eksik, sıfır, negatif, benzersiz ve min/maks istatistiklerini hesaplar."""
    df = _apply_missing_tokens(raw_df, missing_tokens) if missing_tokens else raw_df
    n_rows = max(len(df), 1)
    profiles: List[Dict[str, Any]] = []

    for col in df.columns:
        series = df[col]
        missing_count = int(series.isna().sum())
        missing_pct = (missing_count / n_rows) * 100.0
        nunique = int(series.nunique(dropna=True))

        is_bool = pd.api.types.is_bool_dtype(series)
        is_num = pd.api.types.is_numeric_dtype(series) and not is_bool

        if col == target_col:
            role = "Hedef"
        elif id_col and col == id_col:
            role = "ID"
        elif str(col).startswith("Unnamed:"):
            role = "İndeks"
        elif is_bool:
            role = "Bool (0/1)"
        elif is_num:
            role = "Sayısal"
        elif nunique <= 50 and col not in SPOTIFY_DEFAULT_DROP:
            role = "Kategorik"
        else:
            role = "Metin / Yüksek Kard."

        if is_num:
            valid = pd.to_numeric(series, errors="coerce").dropna()
            zero_count = int((valid == 0).sum())
            neg_count = int((valid < 0).sum())
            min_val = f"{valid.min():.4g}" if not valid.empty else "-"
            max_val = f"{valid.max():.4g}" if not valid.empty else "-"
        else:
            zero_count = None
            neg_count = None
            min_val = "-"
            max_val = "-"

        profiles.append(
            {
                "column": str(col),
                "role": role,
                "is_numeric": is_num,
                "missing_count": missing_count,
                "missing_pct": round(missing_pct, 2),
                "zero_count": zero_count,
                "negative_count": neg_count,
                "nunique": nunique,
                "min_val": min_val,
                "max_val": max_val,
            }
        )
    return profiles


def inspect_feature_columns(
    df: pd.DataFrame,
    target_col: str,
    id_col: Optional[str] = None,
    config: Optional[CleaningConfig] = None,
) -> Tuple[List[str], List[str], Dict[str, str], int]:
    """Kullanılabilir öznitelikleri, varsayılan seçimleri ve elenen sütun sayısını döndürür."""
    cfg = config or CleaningConfig()
    candidates: List[str] = []
    default_checked: List[str] = []
    feature_types: Dict[str, str] = {}
    dropped_cols = 0

    n_rows = max(len(df), 1)
    for col in df.columns:
        if col == target_col or (id_col and col == id_col):
            continue

        col_str = str(col).strip()
        if col_str.startswith("Unnamed:"):
            dropped_cols += 1
            continue

        series = df[col]
        missing_pct = (float(series.isna().sum()) / n_rows) * 100.0
        if cfg.high_missing_threshold < 100 and missing_pct > cfg.high_missing_threshold:
            dropped_cols += 1
            continue

        nunique = int(series.nunique(dropna=True))
        if cfg.drop_constant_columns and nunique <= 1:
            dropped_cols += 1
            continue

        if pd.api.types.is_bool_dtype(series):
            candidates.append(col)
            default_checked.append(col)
            feature_types[col] = "bool"
            continue

        if pd.api.types.is_numeric_dtype(series):
            candidates.append(col)
            looks_like_index = col_str.lower() in ("id", "index", "idx") and nunique > n_rows * 0.9
            if not looks_like_index:
                default_checked.append(col)
            feature_types[col] = "numeric"
            continue

        if col in SPOTIFY_DEFAULT_DROP or nunique > 50 or nunique < 2:
            dropped_cols += 1
            continue

        candidates.append(col)
        default_checked.append(col)
        feature_types[col] = "categorical"

    if not default_checked and candidates:
        default_checked = list(candidates)

    return candidates, default_checked, feature_types, dropped_cols


def clean_dataset(
    raw_df: pd.DataFrame,
    target_col: str,
    id_col: Optional[str] = None,
    config: Optional[CleaningConfig] = None,
) -> Tuple[pd.DataFrame, List[str], List[str], Dict[str, str], Dict[str, int]]:
    """Ham DataFrame'i seçilen şema ve CleaningConfig ayarlarına göre temizler."""
    if target_col not in raw_df.columns:
        raise ValueError(f"Hedef sütun bulunamadı: {target_col}")

    cfg = config or get_default_cleaning_config(raw_df, target_col)

    df = _apply_missing_tokens(raw_df, cfg.missing_tokens)
    raw_rows = int(len(df))
    raw_cols = int(df.shape[1])

    # Tekilleştirme (Data leakage önleme)
    if id_col and id_col in df.columns:
        df = df.drop_duplicates(subset=[id_col]).copy()
    if cfg.drop_exact_duplicates:
        df = df.drop_duplicates().copy()
    dedup_rows = int(len(df))

    # Hedefi boş olan satırlar her zaman çıkarılır
    df = df.dropna(subset=[target_col]).copy()

    candidates, default_checked, feature_types, dropped_cols = inspect_feature_columns(
        df, target_col, id_col, cfg
    )
    if not candidates:
        raise ValueError("Temizleme kuralları sonrası kullanılabilir öznitelik kalmadı.")

    keep_cols = candidates + [target_col]
    df = df[keep_cols].copy()

    # Tip dönüşümleri
    for col in candidates:
        ftype = feature_types[col]
        if ftype == "bool":
            if pd.api.types.is_bool_dtype(df[col]):
                df[col] = df[col].astype(float)
            else:
                df[col] = df[col].map(
                    lambda v: {"true": 1.0, "false": 0.0, "1": 1.0, "0": 0.0, "1.0": 1.0, "0.0": 0.0}.get(
                        str(v).strip().lower(), np.nan
                    )
                )
        elif ftype == "numeric":
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = df[col].astype(str).str.strip()
            df.loc[df[col].isin(["nan", "None", ""]), col] = np.nan

    df = df.replace([np.inf, -np.inf], np.nan)

    # Sütun bazlı sıfır / negatif kuralları
    cells_filled = 0
    for col in candidates:
        if feature_types[col] != "numeric":
            continue
        rule = cfg.zero_rules.get(col, "keep")
        if rule == "drop_le_zero":
            df = df[df[col].isna() | (df[col] > 0)].copy()
        elif rule == "drop_lt_zero":
            df = df[df[col].isna() | (df[col] >= 0)].copy()
        elif rule == "fill_zero_median":
            zero_mask = df[col] == 0
            pos_vals = df.loc[df[col] > 0, col]
            if zero_mask.any() and not pos_vals.empty:
                cells_filled += int(zero_mask.sum())
                df.loc[zero_mask, col] = float(pos_vals.median())

    # Eksik değer stratejisi
    if cfg.missing_strategy == "impute":
        for col in candidates:
            na_mask = df[col].isna()
            if not na_mask.any():
                continue
            cells_filled += int(na_mask.sum())
            if feature_types[col] in ("numeric", "bool"):
                med = df[col].median()
                fill_val = 0.0 if pd.isna(med) else float(med)
                df.loc[na_mask, col] = fill_val
            else:
                mode_series = df[col].mode(dropna=True)
                fill_val = str(mode_series.iloc[0]) if not mode_series.empty else "Bilinmiyor"
                df.loc[na_mask, col] = fill_val
    else:
        df = df.dropna().copy()

    # Aykırı değer (Outlier) stratejisi
    outliers_affected = 0
    if cfg.outlier_strategy in ("iqr_clip", "iqr_drop"):
        num_cols = [c for c in candidates if feature_types[c] == "numeric"]
        if cfg.outlier_strategy == "iqr_clip":
            for col in num_cols:
                q1 = df[col].quantile(0.25)
                q3 = df[col].quantile(0.75)
                iqr = q3 - q1
                if iqr > 0:
                    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                    out_mask = (df[col] < low) | (df[col] > high)
                    outliers_affected += int(out_mask.sum())
                    df[col] = df[col].clip(lower=low, upper=high)
        else:
            keep_mask = pd.Series(True, index=df.index)
            for col in num_cols:
                q1 = df[col].quantile(0.25)
                q3 = df[col].quantile(0.75)
                iqr = q3 - q1
                if iqr > 0:
                    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                    keep_mask &= (df[col] >= low) & (df[col] <= high)
            dropped_outliers = int((~keep_mask).sum())
            if keep_mask.sum() >= 10:
                outliers_affected = dropped_outliers
                df = df.loc[keep_mask].copy()

    for col in candidates:
        if feature_types[col] == "bool":
            df[col] = df[col].round().astype(int)

    df[target_col] = df[target_col].astype(str).str.strip()
    df = df.reset_index(drop=True)

    clean_rows = int(len(df))
    if clean_rows < 10:
        raise ValueError("Temizlik sonrası eğitim için yeterli satır kalmadı (en az 10 satır gerekli).")

    stats = {
        "raw_rows": raw_rows,
        "raw_cols": raw_cols,
        "dedup_rows": dedup_rows,
        "duplicates_removed": raw_rows - dedup_rows,
        "invalid_removed": dedup_rows - clean_rows,
        "cells_filled": cells_filled,
        "outliers_affected": outliers_affected,
        "dropped_cols": dropped_cols,
        "clean_rows": clean_rows,
        "total_classes": int(df[target_col].nunique()),
    }
    return df, candidates, default_checked, feature_types, stats


def get_available_target_modes(df: pd.DataFrame, target_col: str) -> Dict[str, str]:
    """Aktif veri seti ve hedef sütuna uygun sınıf modlarını döndürür."""
    unique_values = set(df[target_col].astype(str).unique())
    n_classes = len(unique_values)

    modes: Dict[str, str] = {}
    is_spotify_genre = target_col == "track_genre" and len(unique_values & SPOTIFY_GENRE_SET) >= 20
    if is_spotify_genre:
        modes["10 Ana Üst Kategori (Yüksek Doğruluk)"] = "spotify_main_10"
        modes["En Popüler 10 Orijinal Tür"] = "top_10"
        modes["En Popüler 20 Orijinal Tür"] = "top_20"
        modes[f"Tüm Sınıflar ({n_classes} Sınıf)"] = "all"
    else:
        modes[f"Tüm Sınıflar ({n_classes} Sınıf)"] = "all"
        if n_classes > 10:
            modes["En Sık Görülen 10 Sınıf"] = "top_10"
        if n_classes > 20:
            modes["En Sık Görülen 20 Sınıf"] = "top_20"

    return modes


def prepare_target_dataset(
    df: pd.DataFrame,
    target_col: str,
    mode_code: str,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Seçilen hedef sınıf moduna göre X/y veri setini döndürür."""
    if mode_code == "spotify_main_10":
        subset = df.copy()
        mapped = subset[target_col].map(GENRE_TO_MAIN_CATEGORY)
        subset = subset[mapped.notna()].copy()
        y = mapped.loc[subset.index]
        return subset.reset_index(drop=True), y.reset_index(drop=True)

    if mode_code in ("top_10", "top_20"):
        top_n = 10 if mode_code == "top_10" else 20
        if "popularity" in df.columns and target_col == "track_genre":
            top_labels = df.groupby(target_col)["popularity"].mean().nlargest(top_n).index
        else:
            top_labels = df[target_col].value_counts().nlargest(top_n).index
        subset = df[df[target_col].isin(top_labels)].reset_index(drop=True)
        return subset, subset[target_col]

    subset = df.reset_index(drop=True)
    return subset, subset[target_col]


def get_active_class_count(df: pd.DataFrame, target_col: str, mode_code: str) -> int:
    """Seçili hedef modundaki aktif sınıf sayısını döndürür."""
    _, y = prepare_target_dataset(df, target_col, mode_code)
    return int(y.nunique())


def compute_feature_recommendations(
    df: pd.DataFrame,
    features: List[str],
    feature_types: Dict[str, str],
    target_col: str,
    mode_code: str,
    max_samples: int = 25000,
) -> Tuple[Dict[str, float], List[str]]:
    """mutual_info_classif ile 0-100 ölçeğinde öznitelik skorları ve önerilenleri döndürür."""
    if not features:
        return {}, []

    subset, y = prepare_target_dataset(df, target_col, mode_code)
    if len(subset) > max_samples:
        sampled_idx = subset.sample(n=max_samples, random_state=RANDOM_STATE).index
        X = subset.loc[sampled_idx, features].copy()
        y_sample = y.loc[sampled_idx]
    else:
        X = subset[features].copy()
        y_sample = y

    discrete_flags = []
    for col in features:
        ftype = feature_types.get(col, "numeric")
        if ftype == "categorical":
            enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            X[col] = enc.fit_transform(X[[col]]).ravel()
            discrete_flags.append(True)
        elif ftype == "bool":
            discrete_flags.append(True)
        else:
            nunique = int(X[col].nunique())
            is_discrete_int = pd.api.types.is_integer_dtype(X[col]) and nunique <= 25
            discrete_flags.append(is_discrete_int)

    raw_scores = mutual_info_classif(
        X,
        y_sample,
        discrete_features=np.array(discrete_flags, dtype=bool),
        random_state=RANDOM_STATE,
    )

    max_score = float(np.max(raw_scores)) if len(raw_scores) else 0.0
    if max_score > 0:
        normalized = (raw_scores / max_score) * 100.0
    else:
        normalized = np.zeros_like(raw_scores, dtype=float)

    scores = {feat: round(float(score), 2) for feat, score in zip(features, normalized)}
    top_k = 8 if len(features) > 12 else max(1, (len(features) + 1) // 2)
    recommended = sorted(scores, key=scores.get, reverse=True)[:top_k]
    return scores, recommended
