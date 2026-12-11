"""Ana kontrol, veri seti yükleme, öznitelik seçimi ve model yapılandırma penceresi."""
from __future__ import annotations

import copy
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from src.data_cleaning_dialog import DataCleaningDialog
from src.data_processor import (
    DEFAULT_DATA_PATH,
    CleaningConfig,
    clean_dataset,
    compute_feature_recommendations,
    get_active_class_count,
    get_available_target_modes,
    get_default_cleaning_config,
    guess_target_and_id_columns,
    read_raw_csv,
)
from src.ml_engine import (
    MODEL_SPECS,
    TrainingWorker,
    get_default_model_params,
    is_model_customized,
    train_and_evaluate,
)
from src.model_params_dialog import ModelParamsDialog
from src.results_window import ResultsWindow


class MainWindow(QMainWindow):
    """Genel amaçlı ML Sınıflandırma ve Öznitelik Analiz Stüdyosu ana penceresi."""

    def __init__(self) -> None:
        super().__init__()
        self.raw_df = None
        self.df = None
        self.dataset_name: str = ""
        self.candidates: List[str] = []
        self.feature_types: Dict[str, str] = {}
        self.target_modes: Dict[str, str] = {}
        self.cleaning_config: Optional[CleaningConfig] = None
        self.model_params: Dict[str, Dict[str, Any]] = get_default_model_params()
        self.worker: Optional[TrainingWorker] = None
        self.result_windows: List[ResultsWindow] = []

        self.feature_checks: Dict[str, QCheckBox] = {}
        self.feature_score_labels: Dict[str, QLabel] = {}
        self.model_param_btns: Dict[str, QPushButton] = {}

        self.setWindowTitle("ML Sınıflandırma ve Öznitelik Analiz Stüdyosu")
        self.resize(1260, 860)
        self._build_ui()
        self._show_empty_feature_placeholder()
        self._set_busy(False)
        self.statusBar().showMessage(
            "Başlamak için 'Veri Seti Ekle / Yükle (CSV)' butonundan bir CSV dosyası seçin."
        )

    def _build_ui(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(16, 14, 16, 12)
        root.setSpacing(10)

        # Başlık
        header = QVBoxLayout()
        header.setSpacing(2)
        title = QLabel("ML Sınıflandırma ve Öznitelik Analiz Stüdyosu")
        title.setObjectName("title")
        subtitle = QLabel(
            "Herhangi bir CSV veri setini yükleyin; öznitelikleri skorlayın, birden fazla sınıflandırma modelini kıyaslayın ve sonuçları analiz edin"
        )
        subtitle.setObjectName("subtitle")
        header.addWidget(title)
        header.addWidget(subtitle)
        root.addLayout(header)

        # Veri Seti Yükleme ve Şema Çubuğu
        dataset_bar = QFrame()
        dataset_bar.setObjectName("innerPanel")
        ds_layout = QHBoxLayout(dataset_bar)
        ds_layout.setContentsMargins(12, 8, 12, 8)
        ds_layout.setSpacing(10)

        self.load_csv_btn = QPushButton("Veri Seti Ekle / Yükle (CSV)")
        self.load_csv_btn.setObjectName("suggest")
        self.load_csv_btn.clicked.connect(self._browse_csv_file)
        ds_layout.addWidget(self.load_csv_btn)

        self.cleaning_btn = QPushButton("🧹 Veri Temizleme & Profil")
        self.cleaning_btn.setObjectName("secondary")
        self.cleaning_btn.setEnabled(False)
        self.cleaning_btn.clicked.connect(self._open_cleaning_dialog)
        ds_layout.addWidget(self.cleaning_btn)

        self.dataset_name_lbl = QLabel("Yüklü dosya: -")
        self.dataset_name_lbl.setObjectName("sectionLabel")
        ds_layout.addWidget(self.dataset_name_lbl)
        ds_layout.addStretch()

        ds_layout.addWidget(self._section_label("Hedef Sütun:"))
        self.target_col_combo = QComboBox()
        self.target_col_combo.setMinimumWidth(180)
        self.target_col_combo.currentIndexChanged.connect(self._on_schema_selection_changed)
        ds_layout.addWidget(self.target_col_combo)

        ds_layout.addWidget(self._section_label("Tekilleştirme ID:"))
        self.id_col_combo = QComboBox()
        self.id_col_combo.setMinimumWidth(160)
        self.id_col_combo.currentIndexChanged.connect(self._on_schema_selection_changed)
        ds_layout.addWidget(self.id_col_combo)

        root.addWidget(dataset_bar)

        # Üst Özet Kartları
        cards_layout = QHBoxLayout()
        cards_layout.setSpacing(12)
        self.card_raw_val, self.card_raw_sub = self._create_summary_card(
            cards_layout, "Ham Satır", "Veri seti bekleniyor"
        )
        self.card_dedup_val, self.card_dedup_sub = self._create_summary_card(
            cards_layout, "Tekilleştirilmiş Kayıt", "Veri sızıntısı koruması"
        )
        self.card_clean_val, self.card_clean_sub = self._create_summary_card(
            cards_layout, "Temizlenen Hatalı/Eksik", "Silinen & düzeltilen"
        )
        self.card_classes_val, self.card_classes_sub = self._create_summary_card(
            cards_layout, "Aktif Sınıf Sayısı", "Seçili hedef modu"
        )
        root.addLayout(cards_layout)

        # Ana gövde: Sol (Dinamik Öznitelik Seçimi) + Sağ (Model ve Eğitim Ayarları)
        body_layout = QHBoxLayout()
        body_layout.setSpacing(14)
        body_layout.addWidget(self._build_feature_panel(), 5)
        body_layout.addWidget(self._build_training_panel(), 6)
        root.addLayout(body_layout, 1)

        # İlerleme çubuğu
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.hide()
        root.addWidget(self.progress_bar)

        self.setCentralWidget(central)

    def _create_summary_card(
        self, parent_layout: QHBoxLayout, title: str, initial_sub: str
    ) -> tuple[QLabel, QLabel]:
        card = QFrame()
        card.setObjectName("card")
        box = QVBoxLayout(card)
        box.setContentsMargins(14, 10, 14, 10)
        box.setSpacing(2)

        lbl_title = QLabel(title)
        lbl_title.setObjectName("cardTitle")
        lbl_val = QLabel("-")
        lbl_val.setObjectName("cardValue")
        lbl_sub = QLabel(initial_sub)
        lbl_sub.setObjectName("cardSub")

        box.addWidget(lbl_title)
        box.addWidget(lbl_val)
        box.addWidget(lbl_sub)
        parent_layout.addWidget(card, 1)
        return lbl_val, lbl_sub

    def _build_feature_panel(self) -> QGroupBox:
        group = QGroupBox("Öznitelik Seçimi ve Mutual Information Skorları")
        layout = QVBoxLayout(group)
        layout.setSpacing(8)

        self.feature_hint_lbl = QLabel(
            "Yüklenen veri setindeki öznitelikler burada listelenir. Hedef sınıfa göre en bilgi verici öznitelikleri otomatik önerebilirsiniz."
        )
        self.feature_hint_lbl.setWordWrap(True)
        self.feature_hint_lbl.setObjectName("hint")
        layout.addWidget(self.feature_hint_lbl)

        # Dinamik öznitelik listesi için kaydırılabilir alan
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; }")

        self.feature_list_widget = QWidget()
        self.feature_grid = QGridLayout(self.feature_list_widget)
        self.feature_grid.setContentsMargins(2, 2, 6, 2)
        self.feature_grid.setHorizontalSpacing(10)
        self.feature_grid.setVerticalSpacing(6)
        scroll.setWidget(self.feature_list_widget)

        layout.addWidget(scroll, 1)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)

        self.select_all_feat_btn = QPushButton("Tümünü Seç")
        self.select_all_feat_btn.setObjectName("secondary")
        self.select_all_feat_btn.clicked.connect(self._select_all_features)

        self.clear_feat_btn = QPushButton("Temizle")
        self.clear_feat_btn.setObjectName("clear")
        self.clear_feat_btn.clicked.connect(self._clear_features)

        self.suggest_feat_btn = QPushButton("En Değerli Öznitelikleri Öner")
        self.suggest_feat_btn.setObjectName("suggest")
        self.suggest_feat_btn.clicked.connect(self._suggest_features)

        btn_row.addWidget(self.select_all_feat_btn)
        btn_row.addWidget(self.clear_feat_btn)
        btn_row.addWidget(self.suggest_feat_btn, 1)
        layout.addLayout(btn_row)
        return group

    def _build_training_panel(self) -> QGroupBox:
        group = QGroupBox("Model ve Eğitim Ayarları")
        layout = QVBoxLayout(group)
        layout.setSpacing(10)

        layout.addWidget(self._section_label("Hedef Sınıf Modu:"))
        self.target_mode_combo = QComboBox()
        self.target_mode_combo.currentIndexChanged.connect(self._on_target_mode_changed)
        layout.addWidget(self.target_mode_combo)

        model_hdr_row = QHBoxLayout()
        model_hdr_row.addWidget(self._section_label("Sınıflandırma Modelleri (Çoklu Seçim):"))
        model_hdr_row.addStretch()

        self.select_all_models_btn = QPushButton("Tümünü Seç")
        self.select_all_models_btn.setObjectName("miniSecondary")
        self.select_all_models_btn.clicked.connect(self._select_all_models)
        self.clear_models_btn = QPushButton("Sıfırla")
        self.clear_models_btn.setObjectName("clear")
        self.clear_models_btn.setFixedHeight(28)
        self.clear_models_btn.clicked.connect(self._clear_models)
        model_hdr_row.addWidget(self.select_all_models_btn)
        model_hdr_row.addWidget(self.clear_models_btn)
        layout.addLayout(model_hdr_row)

        model_frame = QFrame()
        model_frame.setObjectName("innerPanel")
        model_grid = QGridLayout(model_frame)
        model_grid.setContentsMargins(10, 10, 10, 10)
        model_grid.setHorizontalSpacing(14)
        model_grid.setVerticalSpacing(8)

        self.model_checks: Dict[str, QCheckBox] = {}
        for idx, spec in enumerate(MODEL_SPECS):
            row, col = divmod(idx, 2)
            cell = QWidget()
            cell_layout = QHBoxLayout(cell)
            cell_layout.setContentsMargins(0, 0, 0, 0)
            cell_layout.setSpacing(6)

            chk = QCheckBox(self._format_model_label(spec))
            if spec.available:
                chk.setChecked(spec.default_checked)
                if spec.auto_scale:
                    chk.setToolTip("Ölçek duyarlı algoritma: StandardScaler otomatik uygulanır.")
            else:
                chk.setChecked(False)
                chk.setEnabled(False)
                chk.setToolTip(f"Bu model için paket kurulu değil: {spec.install_hint}")

            param_btn = QPushButton("⚙")
            param_btn.setObjectName("miniSecondary")
            param_btn.setFixedSize(30, 26)
            param_btn.setToolTip(f"{spec.name} parametrelerini ve açıklamalarını aç")
            param_btn.clicked.connect(lambda _=False, m=spec.name: self._open_model_params(m))

            cell_layout.addWidget(chk, 1)
            cell_layout.addWidget(param_btn)
            model_grid.addWidget(cell, row, col)
            self.model_checks[spec.name] = chk
            self.model_param_btns[spec.name] = param_btn

        layout.addWidget(model_frame)

        self.open_params_btn = QPushButton("⚙ Model Hiperparametrelerini Düzenle / Rehberi Aç")
        self.open_params_btn.setObjectName("secondary")
        self.open_params_btn.clicked.connect(lambda: self._open_model_params(None))
        layout.addWidget(self.open_params_btn)

        opts_frame = QFrame()
        opts_frame.setObjectName("innerPanel")
        opts_layout = QVBoxLayout(opts_frame)
        opts_layout.setContentsMargins(10, 10, 10, 10)
        opts_layout.setSpacing(8)

        self.scaler_check = QCheckBox(
            "Tüm seçili modeller için StandardScaler uygula (KNN, MLP ve Lojistik Regresyon için otomatik aktiftir)"
        )
        self.scaler_check.setChecked(False)
        opts_layout.addWidget(self.scaler_check)

        split_row = QHBoxLayout()
        split_row.addWidget(self._section_label("Test Verisi Oranı:"))
        self.test_spin = QSpinBox()
        self.test_spin.setRange(10, 40)
        self.test_spin.setValue(20)
        self.test_spin.setSuffix(" %")
        self.test_spin.setFixedWidth(100)
        split_row.addWidget(self.test_spin)
        split_row.addStretch()
        opts_layout.addLayout(split_row)

        layout.addWidget(opts_frame)
        layout.addStretch()

        self.train_btn = QPushButton("Modeli Eğit ve Sonuçları Aç")
        self.train_btn.setMinimumHeight(48)
        self.train_btn.clicked.connect(self._start_training)
        layout.addWidget(self.train_btn)
        return group

    @staticmethod
    def _section_label(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setObjectName("sectionLabel")
        return lbl

    # ---------- Arka Plan İşçisi ----------
    def _run_background(self, task_fn, on_success, start_msg: str, with_progress: bool = False) -> None:
        if self.worker is not None and self.worker.isRunning():
            return

        self._set_busy(True, indeterminate=not with_progress)
        self.statusBar().showMessage(start_msg)

        worker = TrainingWorker(task_fn, with_progress=with_progress, parent=self)
        self.worker = worker
        worker.finished_payload.connect(on_success)
        worker.error_occurred.connect(self._on_worker_error)
        worker.progress_changed.connect(self._on_progress_changed)
        worker.finished.connect(self._on_worker_finished)
        worker.start()

    def _on_worker_finished(self) -> None:
        self.worker = None
        self._set_busy(False)

    def _on_progress_changed(self, percent: int, message: str) -> None:
        self.progress_bar.setValue(max(0, min(100, percent)))
        self.statusBar().showMessage(message)

    def _set_busy(self, busy: bool, indeterminate: bool = False) -> None:
        if busy:
            if indeterminate:
                self.progress_bar.setRange(0, 0)
            else:
                self.progress_bar.setRange(0, 100)
                self.progress_bar.setValue(0)
            self.progress_bar.show()
        else:
            self.progress_bar.hide()

        ready = not busy and self.df is not None
        self.load_csv_btn.setEnabled(not busy)
        self.cleaning_btn.setEnabled(not busy and self.raw_df is not None)
        self.target_col_combo.setEnabled(not busy and self.raw_df is not None)
        self.id_col_combo.setEnabled(not busy and self.raw_df is not None)
        self.suggest_feat_btn.setEnabled(ready)
        self.select_all_feat_btn.setEnabled(ready)
        self.clear_feat_btn.setEnabled(ready)
        self.select_all_models_btn.setEnabled(ready)
        self.clear_models_btn.setEnabled(ready)
        self.open_params_btn.setEnabled(ready)
        for spec in MODEL_SPECS:
            self.model_checks[spec.name].setEnabled(ready and spec.available)
            self.model_param_btns[spec.name].setEnabled(ready)
        self.train_btn.setEnabled(ready)
        self.target_mode_combo.setEnabled(ready)
        self.test_spin.setEnabled(ready)
        self.scaler_check.setEnabled(ready)

    def _on_worker_error(self, message: str) -> None:
        self.statusBar().showMessage("İşlem sırasında hata oluştu.")
        QMessageBox.critical(self, "Hata", message)

    def _show_empty_feature_placeholder(self) -> None:
        while self.feature_grid.count():
            item = self.feature_grid.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        placeholder = QLabel(
            "Henüz bir veri seti yüklenmedi.\n\n"
            "Başlamak için yukarıdaki\n'Veri Seti Ekle / Yükle (CSV)'\nbutonuna tıklayıp bir CSV dosyası seçin."
        )
        placeholder.setAlignment(Qt.AlignCenter)
        placeholder.setWordWrap(True)
        placeholder.setStyleSheet(
            "color: #64748B; font-size: 13px; padding: 32px 16px; "
            "border: 1px dashed #CBD5E1; border-radius: 8px; background: #FFFFFF;"
        )
        self.feature_grid.addWidget(placeholder, 0, 0, 1, 2)

    # ---------- CSV Yükleme ve Dinamik Şema ----------
    def _browse_csv_file(self) -> None:
        start_dir = str(DEFAULT_DATA_PATH.parent) if DEFAULT_DATA_PATH.parent.exists() else ""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "CSV Veri Seti Seç",
            start_dir,
            "CSV Dosyaları (*.csv);;Tüm Dosyalar (*.*)",
        )
        if file_path:
            self._load_csv_file(Path(file_path))

    def _load_csv_file(self, path: Path) -> None:
        def task():
            raw_df = read_raw_csv(path)
            guessed_target, guessed_id = guess_target_and_id_columns(raw_df)
            default_cfg = get_default_cleaning_config(raw_df, guessed_target)
            cleaned_payload = clean_dataset(
                raw_df, target_col=guessed_target, id_col=guessed_id, config=default_cfg
            )
            return path.name, raw_df, guessed_target, guessed_id, default_cfg, cleaned_payload

        self._run_background(
            task,
            self._on_csv_loaded_and_cleaned,
            f"{path.name} okunuyor ve hazırlanıyor...",
            with_progress=False,
        )

    def _on_csv_loaded_and_cleaned(self, payload) -> None:
        file_name, raw_df, guessed_target, guessed_id, default_cfg, cleaned_payload = payload
        self.raw_df = raw_df
        self.dataset_name = file_name
        self.cleaning_config = default_cfg
        self.dataset_name_lbl.setText(
            f"Aktif Veri Seti: {file_name} ({raw_df.shape[0]:,} × {raw_df.shape[1]})"
        )

        cols = [str(c) for c in raw_df.columns]

        self.target_col_combo.blockSignals(True)
        self.id_col_combo.blockSignals(True)

        self.target_col_combo.clear()
        self.target_col_combo.addItems(cols)
        if guessed_target in cols:
            self.target_col_combo.setCurrentText(guessed_target)

        self.id_col_combo.clear()
        self.id_col_combo.addItem("Yok")
        self.id_col_combo.addItems(cols)
        if guessed_id and guessed_id in cols:
            self.id_col_combo.setCurrentText(guessed_id)
        else:
            self.id_col_combo.setCurrentText("Yok")

        self.target_col_combo.blockSignals(False)
        self.id_col_combo.blockSignals(False)

        self._on_dataset_cleaned(cleaned_payload)

    def _on_schema_selection_changed(self) -> None:
        if self.raw_df is not None:
            self._apply_schema_and_clean()

    def _apply_schema_and_clean(self) -> None:
        if self.raw_df is None:
            return
        raw_df = self.raw_df
        target_col = self.target_col_combo.currentText()
        id_text = self.id_col_combo.currentText()
        id_col = None if id_text == "Yok" or not id_text else id_text

        if id_col == target_col:
            QMessageBox.warning(
                self,
                "Şema Çakışması",
                "Hedef sütun ile tekilleştirme ID sütunu aynı olamaz; ID seçimi sıfırlandı.",
            )
            self.id_col_combo.blockSignals(True)
            self.id_col_combo.setCurrentText("Yok")
            self.id_col_combo.blockSignals(False)
            id_col = None

        cfg = self.cleaning_config or get_default_cleaning_config(raw_df, target_col)
        self.cleaning_config = cfg

        self._run_background(
            lambda: clean_dataset(raw_df, target_col=target_col, id_col=id_col, config=cfg),
            self._on_dataset_cleaned,
            "Veri seti tekilleştiriliyor ve temizleniyor...",
            with_progress=False,
        )

    def _open_cleaning_dialog(self) -> None:
        if self.raw_df is None:
            return
        target_col = self.target_col_combo.currentText()
        id_text = self.id_col_combo.currentText()
        id_col = None if id_text == "Yok" or not id_text else id_text
        cfg = self.cleaning_config or get_default_cleaning_config(self.raw_df, target_col)

        dialog = DataCleaningDialog(
            raw_df=self.raw_df,
            target_col=target_col,
            id_col=id_col,
            current_config=cfg,
            parent=self,
        )
        if dialog.exec() == DataCleaningDialog.Accepted:
            self.cleaning_config = dialog.get_config()
            self._apply_schema_and_clean()

    def _on_dataset_cleaned(self, payload) -> None:
        df, candidates, default_checked, feature_types, stats = payload
        self.df = df
        self.candidates = candidates
        self.feature_types = feature_types

        # Özet Kartlarını Güncelle
        self.card_raw_val.setText(f"{stats['raw_rows']:,}")
        self.card_raw_sub.setText(f"{stats['raw_cols']} sütun · {stats['total_classes']} ham sınıf")

        self.card_dedup_val.setText(f"{stats['dedup_rows']:,}")
        if stats["duplicates_removed"] > 0:
            self.card_dedup_sub.setText(f"{stats['duplicates_removed']:,} tekrar silindi")
        else:
            self.card_dedup_sub.setText("Tekrarlanan kayıt yok / ID seçilmedi")

        total_fixed = stats["invalid_removed"] + stats["cells_filled"]
        self.card_clean_val.setText(f"{total_fixed:,}")
        details = [f"{stats['invalid_removed']:,} silinen"]
        if stats["cells_filled"] > 0:
            details.append(f"{stats['cells_filled']:,} doldurulan")
        if stats["outliers_affected"] > 0:
            details.append(f"{stats['outliers_affected']:,} aykırı")
        self.card_clean_sub.setText(", ".join(details))

        # Öznitelik Listesini Yeniden Oluştur
        self._populate_feature_list(candidates, default_checked, feature_types)

        # Hedef Modlarını Güncelle
        target_col = self.target_col_combo.currentText()
        self.target_modes = get_available_target_modes(df, target_col)
        self.target_mode_combo.blockSignals(True)
        self.target_mode_combo.clear()
        self.target_mode_combo.addItems(list(self.target_modes.keys()))
        self.target_mode_combo.blockSignals(False)

        self._update_active_class_card()
        self.statusBar().showMessage(
            f"Hazır: {self.dataset_name} ({stats['clean_rows']:,} temiz kayıt, {len(candidates)} öznitelik)."
        )

    def _populate_feature_list(
        self,
        candidates: List[str],
        default_checked: List[str],
        feature_types: Dict[str, str],
    ) -> None:
        while self.feature_grid.count():
            item = self.feature_grid.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        self.feature_checks.clear()
        self.feature_score_labels.clear()

        hdr_feat = QLabel(f"Öznitelik ({len(candidates)})")
        hdr_feat.setObjectName("colHeader")
        hdr_score = QLabel("MI Skoru (0–100)")
        hdr_score.setObjectName("colHeader")
        self.feature_grid.addWidget(hdr_feat, 0, 0)
        self.feature_grid.addWidget(hdr_score, 0, 1, Qt.AlignRight)

        default_set = set(default_checked)
        for row_idx, feat in enumerate(candidates, start=1):
            ftype = feature_types.get(feat, "numeric")
            badge = " [Kategorik]" if ftype == "categorical" else (" [0/1]" if ftype == "bool" else "")
            chk = QCheckBox(f"{feat}{badge}")
            chk.setChecked(feat in default_set)

            lbl = QLabel("-")
            lbl.setObjectName("scoreLabel")

            self.feature_grid.addWidget(chk, row_idx, 0)
            self.feature_grid.addWidget(lbl, row_idx, 1, Qt.AlignRight)
            self.feature_checks[feat] = chk
            self.feature_score_labels[feat] = lbl

        self.feature_grid.setRowStretch(len(candidates) + 1, 1)

    def _current_mode_code(self) -> str:
        label = self.target_mode_combo.currentText()
        return self.target_modes.get(label, "all")

    def _update_active_class_card(self) -> None:
        if self.df is None:
            return
        target_col = self.target_col_combo.currentText()
        mode_label = self.target_mode_combo.currentText()
        mode_code = self._current_mode_code()
        n_classes = get_active_class_count(self.df, target_col, mode_code)
        self.card_classes_val.setText(f"{n_classes}")
        self.card_classes_sub.setText(mode_label)

    def _on_target_mode_changed(self) -> None:
        for lbl in self.feature_score_labels.values():
            lbl.setText("-")
            lbl.setStyleSheet("")
        self._update_active_class_card()

    # ---------- Öznitelik ve Model Seçimi ----------
    def _select_all_features(self) -> None:
        for chk in self.feature_checks.values():
            chk.setChecked(True)

    def _clear_features(self) -> None:
        for chk in self.feature_checks.values():
            chk.setChecked(False)
        for lbl in self.feature_score_labels.values():
            lbl.setText("-")
            lbl.setStyleSheet("")

    def _select_all_models(self) -> None:
        for spec in MODEL_SPECS:
            if spec.available:
                self.model_checks[spec.name].setChecked(True)

    def _clear_models(self) -> None:
        for chk in self.model_checks.values():
            chk.setChecked(False)

    def _suggest_features(self) -> None:
        if self.df is None or not self.candidates:
            return
        df = self.df
        features = list(self.candidates)
        feature_types = dict(self.feature_types)
        target_col = self.target_col_combo.currentText()
        mode_code = self._current_mode_code()

        self._run_background(
            lambda: compute_feature_recommendations(
                df=df,
                features=features,
                feature_types=feature_types,
                target_col=target_col,
                mode_code=mode_code,
            ),
            self._on_features_suggested,
            "Mutual Information öznitelik önem skorları hesaplanıyor...",
            with_progress=False,
        )

    def _on_features_suggested(self, payload) -> None:
        scores, recommended = payload
        recommended_set = set(recommended)
        for feat, chk in self.feature_checks.items():
            is_rec = feat in recommended_set
            chk.setChecked(is_rec)
            lbl = self.feature_score_labels[feat]
            if is_rec:
                lbl.setText(f"★ Önerilen  {scores[feat]:.1f} / 100")
                lbl.setStyleSheet("color: #047857; font-weight: bold;")
            else:
                lbl.setText(f"{scores[feat]:.1f} / 100")
                lbl.setStyleSheet("color: #475569; font-weight: normal;")

        self.statusBar().showMessage(
            f"Mutual Information skorlarına göre en değerli {len(recommended)} öznitelik seçildi."
        )

    # ---------- Model Eğitimi ----------
    def _start_training(self) -> None:
        if self.df is None:
            return

        selected_features = [f for f, chk in self.feature_checks.items() if chk.isChecked()]
        selected_models = [m for m, chk in self.model_checks.items() if chk.isChecked()]

        if not selected_features:
            QMessageBox.warning(self, "Eksik Seçim", "Lütfen en az bir öznitelik seçin.")
            return
        if not selected_models:
            QMessageBox.warning(self, "Eksik Seçim", "Lütfen en az bir model seçin.")
            return

        df = self.df
        feature_types = dict(self.feature_types)
        target_col = self.target_col_combo.currentText()
        mode_label = self.target_mode_combo.currentText()
        mode_code = self._current_mode_code()
        dataset_name = self.dataset_name
        test_size = self.test_spin.value() / 100.0
        use_scaler = self.scaler_check.isChecked()
        model_params = copy.deepcopy(self.model_params)

        self._run_background(
            lambda progress: train_and_evaluate(
                df=df,
                features=selected_features,
                feature_types=feature_types,
                model_names=selected_models,
                target_col=target_col,
                mode_code=mode_code,
                target_mode_label=mode_label,
                dataset_name=dataset_name,
                test_size=test_size,
                use_scaler=use_scaler,
                model_params=model_params,
                progress_callback=progress,
            ),
            self._on_training_completed,
            "Model eğitimi başlatılıyor...",
            with_progress=True,
        )

    def _format_model_label(self, spec) -> str:
        tags = []
        if not spec.available:
            tags.append("kurulu değil")
        else:
            if spec.auto_scale:
                tags.append("Oto-Ölçekli")
            if is_model_customized(spec.name, self.model_params.get(spec.name, {})):
                tags.append("Özel")
        return f"{spec.name} [{', '.join(tags)}]" if tags else spec.name

    def _refresh_model_labels(self) -> None:
        for spec in MODEL_SPECS:
            chk = self.model_checks.get(spec.name)
            if chk is not None:
                chk.setText(self._format_model_label(spec))

    def _open_model_params(self, initial_model: Optional[str]) -> None:
        dialog = ModelParamsDialog(
            current_params=self.model_params,
            initial_model=initial_model,
            parent=self,
        )
        if dialog.exec() == ModelParamsDialog.Accepted:
            self.model_params = dialog.get_params()
            self._refresh_model_labels()
            customized = [
                spec.name
                for spec in MODEL_SPECS
                if is_model_customized(spec.name, self.model_params.get(spec.name, {}))
            ]
            if customized:
                self.statusBar().showMessage(
                    f"Özel model parametreleri kaydedildi: {', '.join(customized)}"
                )
            else:
                self.statusBar().showMessage("Tüm modeller varsayılan parametrelerle ayarlı.")

    def _on_training_completed(self, results: dict) -> None:
        try:
            win = ResultsWindow(results)
            self.result_windows.append(win)
            win.destroyed.connect(
                lambda *_, w=win: self.result_windows.remove(w) if w in self.result_windows else None
            )
            win.show()
            best_name = results.get("best_model_name", "-")
            self.statusBar().showMessage(f"Eğitim tamamlandı. En iyi model: {best_name}")
        except Exception as exc:
            traceback.print_exc()
            self._on_worker_error(f"Sonuç penceresi açılamadı: {exc}")

    def closeEvent(self, event) -> None:
        if self.worker is not None and self.worker.isRunning():
            QMessageBox.information(
                self,
                "İşlem Devam Ediyor",
                "Arka planda çalışan işlem bitmeden pencere kapatılamaz.",
            )
            event.ignore()
        else:
            event.accept()
