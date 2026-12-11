"""Her sınıflandırma modeli için ayrı hiperparametre düzenleme ve açıklama penceresi."""
from __future__ import annotations

import copy
from typing import Any, Dict, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from src.ml_engine import (
    MODEL_GUIDES,
    MODEL_SPECS,
    ParamSpec,
    get_default_model_params,
    is_model_customized,
)


class ModelParamsDialog(QDialog):
    """Her model için ayrı sayfa sunan hiperparametre rehberi ve ayar diyalogu."""

    def __init__(
        self,
        current_params: Dict[str, Dict[str, Any]],
        initial_model: Optional[str] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.working_params: Dict[str, Dict[str, Any]] = copy.deepcopy(current_params)
        self.controls: Dict[str, Dict[str, QWidget]] = {}

        self.setWindowTitle("Model Hiperparametreleri ve Açıklama Rehberi")
        self.resize(1020, 720)
        self._build_ui(initial_model)

    def _build_ui(self, initial_model: Optional[str]) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        header = QLabel(
            "Her model için özel hiperparametreleri buradan düzenleyebilir, varsayılan değerleri ve her "
            "parametrenin model davranışına etkisini inceleyebilirsiniz."
        )
        header.setObjectName("hint")
        header.setWordWrap(True)
        root.addWidget(header)

        content = QHBoxLayout()
        content.setSpacing(12)

        # Sol model listesi
        self.model_list = QListWidget()
        self.model_list.setFixedWidth(250)
        self.model_list.setStyleSheet(
            """
            QListWidget {
                background-color: #F8FAFC;
                border: 1px solid #CBD5E1;
                border-radius: 8px;
                padding: 4px;
            }
            QListWidget::item {
                padding: 9px 10px;
                border-radius: 6px;
                color: #0F172A;
            }
            QListWidget::item:selected {
                background-color: #1D4ED8;
                color: #FFFFFF;
                font-weight: bold;
            }
            QListWidget::item:hover:!selected {
                background-color: #E2E8F0;
            }
            """
        )

        # Sağ sayfa yığını
        self.stack = QStackedWidget()

        initial_index = 0
        for idx, spec in enumerate(MODEL_SPECS):
            item = QListWidgetItem(spec.name)
            self.model_list.addItem(item)
            self.stack.addWidget(self._build_model_page(spec.name, spec.available, spec.auto_scale, spec.install_hint))
            if initial_model and spec.name == initial_model:
                initial_index = idx

        self.model_list.currentRowChanged.connect(self.stack.setCurrentIndex)
        self._refresh_list_labels()
        self.model_list.setCurrentRow(initial_index)

        content.addWidget(self.model_list)
        content.addWidget(self.stack, 1)
        root.addLayout(content, 1)

        # Alt buton çubuğu
        footer = QHBoxLayout()
        footer.setSpacing(8)

        reset_all_btn = QPushButton("Tüm Modelleri Varsayılana Sıfırla")
        reset_all_btn.setObjectName("clear")
        reset_all_btn.clicked.connect(self._reset_all_models)
        footer.addWidget(reset_all_btn)

        footer.addStretch()

        cancel_btn = QPushButton("İptal")
        cancel_btn.setObjectName("secondary")
        cancel_btn.clicked.connect(self.reject)
        footer.addWidget(cancel_btn)

        save_btn = QPushButton("Ayarları Kaydet")
        save_btn.setMinimumWidth(150)
        save_btn.clicked.connect(self.accept)
        footer.addWidget(save_btn)

        root.addLayout(footer)

    def _build_model_page(
        self,
        model_name: str,
        available: bool,
        auto_scale: bool,
        install_hint: str,
    ) -> QWidget:
        guide = MODEL_GUIDES[model_name]
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        # Üst özet ve sıfırlama kartı
        intro_card = QFrame()
        intro_card.setObjectName("innerPanel")
        intro_layout = QVBoxLayout(intro_card)
        intro_layout.setContentsMargins(14, 12, 14, 12)
        intro_layout.setSpacing(6)

        top_row = QHBoxLayout()
        title_lbl = QLabel(model_name)
        title_lbl.setStyleSheet("font-size: 18px; font-weight: bold; color: #0F172A;")
        top_row.addWidget(title_lbl)

        if auto_scale:
            scale_badge = QLabel("StandardScaler Otomatik")
            scale_badge.setStyleSheet(
                "background-color: #DBEAFE; color: #1E40AF; border-radius: 4px; "
                "padding: 2px 8px; font-size: 11px; font-weight: bold;"
            )
            top_row.addWidget(scale_badge)

        if not available:
            unavail_badge = QLabel(f"Kurulu değil ({install_hint})")
            unavail_badge.setStyleSheet(
                "background-color: #FEE2E2; color: #991B1B; border-radius: 4px; "
                "padding: 2px 8px; font-size: 11px; font-weight: bold;"
            )
            top_row.addWidget(unavail_badge)

        top_row.addStretch()

        reset_one_btn = QPushButton("Varsayılana Sıfırla")
        reset_one_btn.setObjectName("miniSecondary")
        reset_one_btn.clicked.connect(lambda _=False, m=model_name: self._reset_single_model(m))
        top_row.addWidget(reset_one_btn)
        intro_layout.addLayout(top_row)

        overview_lbl = QLabel(guide.overview)
        overview_lbl.setWordWrap(True)
        overview_lbl.setStyleSheet("color: #334155; font-size: 13px;")
        intro_layout.addWidget(overview_lbl)

        layout.addWidget(intro_card)

        # Parametre kartları (kaydırılabilir)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; }")

        params_container = QWidget()
        params_layout = QVBoxLayout(params_container)
        params_layout.setContentsMargins(0, 0, 6, 0)
        params_layout.setSpacing(8)

        self.controls[model_name] = {}
        model_vals = self.working_params.setdefault(model_name, get_default_model_params(model_name))

        for spec in guide.params:
            card = self._build_param_card(model_name, spec, model_vals.get(spec.key, spec.default))
            params_layout.addWidget(card)

        params_layout.addStretch()
        scroll.setWidget(params_container)
        layout.addWidget(scroll, 1)

        return page

    def _build_param_card(self, model_name: str, spec: ParamSpec, current_val: Any) -> QFrame:
        card = QFrame()
        card.setStyleSheet(
            "QFrame { background-color: #FFFFFF; border: 1px solid #CBD5E1; border-radius: 8px; }"
            "QLabel { border: none; background: transparent; }"
        )
        box = QVBoxLayout(card)
        box.setContentsMargins(12, 10, 12, 10)
        box.setSpacing(6)

        row = QHBoxLayout()
        row.setSpacing(10)

        name_lbl = QLabel(spec.label)
        name_lbl.setStyleSheet("font-weight: bold; font-size: 13px; color: #0F172A;")
        row.addWidget(name_lbl)

        default_display = (
            spec.special_zero_text
            if spec.kind == "int" and spec.special_zero_text and spec.default == 0
            else str(spec.default)
        )
        def_lbl = QLabel(f"Varsayılan: {default_display}")
        def_lbl.setStyleSheet(
            "background-color: #F1F5F9; color: #475569; border-radius: 4px; "
            "padding: 2px 7px; font-size: 11px;"
        )
        row.addWidget(def_lbl)
        row.addStretch()

        widget = self._create_param_widget(model_name, spec, current_val)
        row.addWidget(widget)
        box.addLayout(row)

        desc_lbl = QLabel(spec.description)
        desc_lbl.setWordWrap(True)
        desc_lbl.setStyleSheet("color: #334155; font-size: 12px;")
        box.addWidget(desc_lbl)

        self.controls[model_name][spec.key] = widget
        return card

    def _create_param_widget(self, model_name: str, spec: ParamSpec, current_val: Any) -> QWidget:
        if spec.kind == "int":
            spin = QSpinBox()
            spin.setRange(int(spec.min_val), int(spec.max_val))
            spin.setSingleStep(int(spec.step))
            if spec.special_zero_text:
                spin.setSpecialValueText(spec.special_zero_text)
            spin.setValue(int(current_val))
            spin.setFixedWidth(160)
            spin.valueChanged.connect(
                lambda val, m=model_name, k=spec.key: self._on_param_changed(m, k, int(val))
            )
            return spin

        if spec.kind == "float":
            dspin = QDoubleSpinBox()
            dspin.setDecimals(spec.decimals)
            dspin.setRange(float(spec.min_val), float(spec.max_val))
            dspin.setSingleStep(float(spec.step))
            dspin.setValue(float(current_val))
            dspin.setFixedWidth(160)
            dspin.valueChanged.connect(
                lambda val, m=model_name, k=spec.key: self._on_param_changed(m, k, round(float(val), spec.decimals))
            )
            return dspin

        combo = QComboBox()
        combo.addItems(list(spec.choices))
        str_val = str(current_val)
        if str_val in spec.choices:
            combo.setCurrentText(str_val)
        combo.setFixedWidth(190)
        combo.currentTextChanged.connect(
            lambda val, m=model_name, k=spec.key: self._on_param_changed(m, k, val)
        )
        return combo

    def _on_param_changed(self, model_name: str, key: str, value: Any) -> None:
        self.working_params[model_name][key] = value
        self._refresh_list_labels()

    def _apply_defaults_to_widgets(self, model_name: str) -> None:
        defaults = get_default_model_params(model_name)
        self.working_params[model_name] = copy.deepcopy(defaults)
        guide = MODEL_GUIDES[model_name]
        for spec in guide.params:
            w = self.controls[model_name][spec.key]
            val = defaults[spec.key]
            w.blockSignals(True)
            if isinstance(w, QSpinBox):
                w.setValue(int(val))
            elif isinstance(w, QDoubleSpinBox):
                w.setValue(float(val))
            elif isinstance(w, QComboBox):
                w.setCurrentText(str(val))
            w.blockSignals(False)

    def _reset_single_model(self, model_name: str) -> None:
        self._apply_defaults_to_widgets(model_name)
        self._refresh_list_labels()

    def _reset_all_models(self) -> None:
        for spec in MODEL_SPECS:
            self._apply_defaults_to_widgets(spec.name)
        self._refresh_list_labels()

    def _refresh_list_labels(self) -> None:
        for idx, spec in enumerate(MODEL_SPECS):
            item = self.model_list.item(idx)
            if item is None:
                continue
            customized = is_model_customized(spec.name, self.working_params.get(spec.name, {}))
            suffix = ""
            if not spec.available:
                suffix = " (kurulu değil)"
            elif customized:
                suffix = "  ● Özel"
            item.setText(f"{spec.name}{suffix}")

    def get_params(self) -> Dict[str, Dict[str, Any]]:
        """Kullanıcının düzenlediği tüm model parametrelerini döndürür."""
        return copy.deepcopy(self.working_params)
