"""Genel veri temizleme ayarları ve sütun profili inceleme penceresi."""
from __future__ import annotations

import copy
from typing import Dict, List, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from src.data_processor import (
    MISSING_STRATEGIES,
    OUTLIER_STRATEGIES,
    ZERO_RULES,
    CleaningConfig,
    get_default_cleaning_config,
    profile_columns,
)


class DataCleaningDialog(QDialog):
    """Kullanıcının genel veri temizleme kurallarını ve sütun profilini yönettiği diyalog."""

    def __init__(
        self,
        raw_df,
        target_col: str,
        id_col: Optional[str],
        current_config: CleaningConfig,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.raw_df = raw_df
        self.target_col = target_col
        self.id_col = id_col
        self.config = copy.deepcopy(current_config)
        self.rule_combos: Dict[str, QComboBox] = {}

        self.setWindowTitle("Veri Temizleme Ayarları ve Sütun Profili")
        self.resize(1100, 760)
        self._build_ui()
        self._load_config_into_ui()
        self._populate_profile_table()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        intro = QLabel(
            "Her veri setinin yapısı farklıdır. Aşağıdan genel temizlik stratejisini seçebilir, "
            "sütun profilini inceleyerek yalnızca istediğiniz sayısal sütunlara sıfır/negatif kuralı atayabilirsiniz."
        )
        intro.setObjectName("hint")
        intro.setWordWrap(True)
        root.addWidget(intro)

        # Üst bölüm: Genel Temizlik Ayarları
        general_group = QGroupBox("Genel Ön İşleme ve Temizlik Kuralları")
        form = QFormLayout(general_group)
        form.setSpacing(8)
        form.setLabelAlignment(Qt.AlignLeft)

        self.missing_combo = QComboBox()
        self.missing_combo.addItems(list(MISSING_STRATEGIES.keys()))
        form.addRow("Eksik Değer (NaN) Stratejisi:", self.missing_combo)

        tok_row = QHBoxLayout()
        self.tokens_edit = QLineEdit()
        self.tokens_edit.setPlaceholderText("Örn: ?, N/A, NA, null, None")
        refresh_prof_btn = QPushButton("Profili Yenile")
        refresh_prof_btn.setObjectName("miniSecondary")
        refresh_prof_btn.clicked.connect(self._populate_profile_table)
        tok_row.addWidget(self.tokens_edit, 1)
        tok_row.addWidget(refresh_prof_btn)
        form.addRow("Özel Eksik Metinler (virgülle):", tok_row)

        self.exact_dup_check = QCheckBox(
            "Tüm sütunları birebir aynı olan tekrar satırları da sil (ID tekilleştirmeye ek)"
        )
        form.addRow("Tekrar Kayıtlar:", self.exact_dup_check)

        quality_row = QHBoxLayout()
        self.const_col_check = QCheckBox("Tek değerli (sabit) sütunları çıkar")
        quality_row.addWidget(self.const_col_check)
        quality_row.addSpacing(18)
        quality_row.addWidget(QLabel("Boşluk oranı eşiği (% üstünü at):"))
        self.high_missing_spin = QSpinBox()
        self.high_missing_spin.setRange(20, 100)
        self.high_missing_spin.setSuffix(" %")
        self.high_missing_spin.setToolTip("%100 seçildiğinde boşluk oranına göre sütun elenmez.")
        self.high_missing_spin.setFixedWidth(100)
        quality_row.addWidget(self.high_missing_spin)
        quality_row.addStretch()
        form.addRow("Sütun Kalite Filtresi:", quality_row)

        self.outlier_combo = QComboBox()
        self.outlier_combo.addItems(list(OUTLIER_STRATEGIES.keys()))
        form.addRow("Aykırı Değer (Outlier) Yönetimi:", self.outlier_combo)

        root.addWidget(general_group)

        # Alt bölüm: Sütun Profili & Sütun Bazlı Kurallar
        prof_group = QGroupBox("Sütun Profili ve Sütun Bazlı Sıfır / Negatif Kuralları")
        prof_layout = QVBoxLayout(prof_group)
        prof_layout.setSpacing(6)

        prof_hint = QLabel(
            "Sayısal sütunlarda 0 veya negatif değerlerin hatalı olup olmadığını veri setinize göre sağdaki "
            "'Sıfır / Negatif Kuralı' sütunundan belirleyebilirsiniz."
        )
        prof_hint.setObjectName("hint")
        prof_hint.setWordWrap(True)
        prof_layout.addWidget(prof_hint)

        self.table = QTableWidget()
        self.table.setColumnCount(9)
        self.table.setHorizontalHeaderLabels(
            [
                "Sütun",
                "Rol / Tip",
                "Eksik (NaN)",
                "Sıfır (0)",
                "Negatif (<0)",
                "Benzersiz",
                "Min",
                "Maks",
                "Sıfır / Negatif Kuralı",
            ]
        )
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        for c in range(1, 8):
            hdr.setSectionResizeMode(c, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(8, QHeaderView.Stretch)
        prof_layout.addWidget(self.table, 1)

        root.addWidget(prof_group, 1)

        # Alt butonlar
        footer = QHBoxLayout()
        footer.setSpacing(8)

        reset_btn = QPushButton("Varsayılana Sıfırla")
        reset_btn.setObjectName("clear")
        reset_btn.clicked.connect(self._reset_defaults)
        footer.addWidget(reset_btn)

        footer.addStretch()

        cancel_btn = QPushButton("İptal")
        cancel_btn.setObjectName("secondary")
        cancel_btn.clicked.connect(self.reject)
        footer.addWidget(cancel_btn)

        apply_btn = QPushButton("Temizliği Uygula")
        apply_btn.setMinimumWidth(160)
        apply_btn.clicked.connect(self.accept)
        footer.addWidget(apply_btn)

        root.addLayout(footer)

    def _load_config_into_ui(self) -> None:
        missing_rev = {v: k for k, v in MISSING_STRATEGIES.items()}
        self.missing_combo.setCurrentText(
            missing_rev.get(self.config.missing_strategy, "Eksik satırları sil (dropna)")
        )
        self.tokens_edit.setText(self.config.missing_tokens)
        self.exact_dup_check.setChecked(self.config.drop_exact_duplicates)
        self.const_col_check.setChecked(self.config.drop_constant_columns)
        self.high_missing_spin.setValue(int(self.config.high_missing_threshold))

        outlier_rev = {v: k for k, v in OUTLIER_STRATEGIES.items()}
        self.outlier_combo.setCurrentText(
            outlier_rev.get(self.config.outlier_strategy, "Dokunma (Kapalı)")
        )

    def _populate_profile_table(self) -> None:
        profiles = profile_columns(
            self.raw_df,
            target_col=self.target_col,
            id_col=self.id_col,
            missing_tokens=self.tokens_edit.text(),
        )
        self.rule_combos.clear()
        self.table.setRowCount(len(profiles))

        zero_rev = {v: k for k, v in ZERO_RULES.items()}
        for row_idx, info in enumerate(profiles):
            col_name = info["column"]
            missing_text = (
                f"{info['missing_count']:,} (%{info['missing_pct']:.1f})"
                if info["missing_count"] > 0
                else "0"
            )
            zero_text = f"{info['zero_count']:,}" if info["zero_count"] is not None else "-"
            neg_text = f"{info['negative_count']:,}" if info["negative_count"] is not None else "-"

            cells = [
                col_name,
                info["role"],
                missing_text,
                zero_text,
                neg_text,
                f"{info['nunique']:,}",
                info["min_val"],
                info["max_val"],
            ]
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if c in (2, 3, 4, 5, 6, 7):
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(row_idx, c, item)

            if info["role"] == "Sayısal":
                combo = QComboBox()
                combo.addItems(list(ZERO_RULES.keys()))
                cur_rule_code = self.config.zero_rules.get(col_name, "keep")
                combo.setCurrentText(zero_rev.get(cur_rule_code, "Dokunma"))
                self.table.setCellWidget(row_idx, 8, combo)
                self.rule_combos[col_name] = combo
            else:
                item = QTableWidgetItem("-")
                item.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(row_idx, 8, item)

            self.table.setRowHeight(row_idx, 32)

    def _reset_defaults(self) -> None:
        self.config = get_default_cleaning_config(self.raw_df, self.target_col)
        self._load_config_into_ui()
        self._populate_profile_table()

    def get_config(self) -> CleaningConfig:
        """Kullanıcının seçtiği temizleme yapılandırmasını döndürür."""
        zero_rules: Dict[str, str] = {}
        for col_name, combo in self.rule_combos.items():
            code = ZERO_RULES[combo.currentText()]
            if code != "keep":
                zero_rules[col_name] = code

        return CleaningConfig(
            missing_strategy=MISSING_STRATEGIES[self.missing_combo.currentText()],
            missing_tokens=self.tokens_edit.text().strip(),
            drop_exact_duplicates=self.exact_dup_check.isChecked(),
            drop_constant_columns=self.const_col_check.isChecked(),
            high_missing_threshold=int(self.high_missing_spin.value()),
            outlier_strategy=OUTLIER_STRATEGIES[self.outlier_combo.currentText()],
            zero_rules=zero_rules,
        )
