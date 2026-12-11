"""Bağımsız açılan, 4 sekmeli detaylı model analiz ve görselleştirme penceresi."""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from src.ml_engine import export_model_joblib

TEXT_COLOR = "#0F172A"
BORDER_COLOR = "#CBD5E1"
PALETTE_COLORS = [
    "#1D4ED8",
    "#047857",
    "#D97706",
    "#7C3AED",
    "#0284C7",
    "#BE123C",
    "#0D9488",
    "#4338CA",
    "#B45309",
    "#475569",
]


def _create_sortable_table(headers: List[str], rows: List[List[Any]]) -> QTableWidget:
    """Sayısal sıralama destekli yüksek kontrastlı tablo oluşturur."""
    table = QTableWidget(len(rows), len(headers))
    table.setHorizontalHeaderLabels(headers)
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            item = QTableWidgetItem()
            if isinstance(val, float):
                item.setData(Qt.DisplayRole, round(val, 4))
            else:
                item.setData(Qt.DisplayRole, val)
            table.setItem(r, c, item)

    table.setEditTriggers(QAbstractItemView.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectRows)
    table.setAlternatingRowColors(True)
    table.verticalHeader().setVisible(False)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    table.horizontalHeader().setSortIndicator(-1, Qt.AscendingOrder)
    table.setSortingEnabled(True)
    return table


def _create_white_canvas() -> tuple[Figure, FigureCanvasQTAgg]:
    fig = Figure(dpi=100, facecolor="#FFFFFF", layout="constrained")
    canvas = FigureCanvasQTAgg(fig)
    canvas.setMinimumHeight(340)
    return fig, canvas


def _style_white_axes(ax) -> None:
    ax.set_facecolor("#FFFFFF")
    ax.tick_params(colors=TEXT_COLOR)
    ax.xaxis.label.set_color(TEXT_COLOR)
    ax.yaxis.label.set_color(TEXT_COLOR)
    ax.title.set_color(TEXT_COLOR)
    for spine in ax.spines.values():
        spine.set_color(BORDER_COLOR)


class ResultsWindow(QMainWindow):
    """4 sekmeli bağımsız sonuç ve analiz penceresi."""

    def __init__(self, results: Dict[str, Any]) -> None:
        super().__init__()
        self.results = results
        self.model_names: List[str] = list(results["models"].keys())
        self.best_model_name: str = results.get("best_model_name") or self.model_names[0]

        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setWindowTitle("ML Model Analiz ve Değerlendirme Sonuçları")
        self.resize(1280, 860)

        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        best_f1 = results["models"][self.best_model_name]["macro_f1"]
        summary_bar = QLabel(
            f"Veri Seti: {results.get('dataset_name', 'dataset.csv')} ({results.get('target_col', '-')})   |   "
            f"Hedef Modu: {results['target_mode']}   |   "
            f"Sınıf: {len(results['labels'])}   |   "
            f"Öznitelik: {len(results['features'])}   |   "
            f"Eğitim: {results['train_size']:,}   |   "
            f"Test: {results['test_size']:,}   |   "
            f"★ En İyi Model: {self.best_model_name} (Macro F1: {best_f1:.4f})"
        )
        summary_bar.setObjectName("summaryBanner")
        summary_bar.setWordWrap(True)
        root.addWidget(summary_bar)

        tabs = QTabWidget()
        tabs.addTab(self._build_comparison_tab(), "1. Model Karşılaştırması")
        tabs.addTab(self._build_confusion_tab(), "2. Karmaşıklık Matrisi")
        tabs.addTab(self._build_importance_tab(), "3. Öznitelik Ağır Basma Sıralaması")
        tabs.addTab(self._build_class_report_tab(), "4. Sınıf Bazlı Detaylı Rapor")
        root.addWidget(tabs, 1)

        self.setCentralWidget(central)

    # ---------- Sekme 1: Model Karşılaştırması ----------
    def _build_comparison_tab(self) -> QSplitter:
        models = self.results["models"]
        rows = []
        for name, m in models.items():
            display_name = f"★ {name}" if name == self.best_model_name else name
            rows.append([
                display_name,
                m["accuracy"],
                m["balanced_accuracy"],
                m["macro_precision"],
                m["macro_recall"],
                m["macro_f1"],
                m["train_time"],
            ])

        table = _create_sortable_table(
            [
                "Model",
                "Accuracy",
                "Balanced Accuracy",
                "Macro Precision",
                "Macro Recall",
                "Macro F1-Score",
                "Eğitim Süresi (sn)",
            ],
            rows,
        )

        fig, canvas = _create_white_canvas()
        ax = fig.add_subplot()
        _style_white_axes(ax)

        metric_keys = [
            "accuracy",
            "balanced_accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
        ]
        metric_labels = [
            "Accuracy",
            "Balanced Acc.",
            "Macro Precision",
            "Macro Recall",
            "Macro F1",
        ]

        x = np.arange(len(metric_keys))
        n_models = len(models)
        total_width = 0.82
        bar_width = total_width / max(n_models, 1)

        for idx, (name, metrics) in enumerate(models.items()):
            is_best = name == self.best_model_name
            offset = -total_width / 2 + bar_width * (idx + 0.5)
            vals = [metrics[k] for k in metric_keys]
            color = PALETTE_COLORS[idx % len(PALETTE_COLORS)]
            bars = ax.bar(
                x + offset,
                vals,
                bar_width,
                label=f"★ {name} (En İyi)" if is_best else name,
                color=color,
                edgecolor="#0F172A" if is_best else "none",
                linewidth=1.6 if is_best else 0.0,
                zorder=3 if is_best else 2,
            )
            if n_models <= 6:
                ax.bar_label(bars, fmt="%.3f", fontsize=7.5, padding=3, rotation=90, color=TEXT_COLOR)

        ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8", zorder=0)
        ax.set_xticks(x, metric_labels)
        ax.set_ylim(0, 1.22)
        ax.set_ylabel("Skor (0 – 1)")
        ax.set_title(
            f"Model Performans Karşılaştırması (En İyi: {self.best_model_name})",
            fontweight="bold",
            color=TEXT_COLOR,
        )
        ax.legend(
            ncols=min(n_models, 4),
            loc="upper center",
            frameon=True,
            facecolor="#F8FAFC",
            edgecolor=BORDER_COLOR,
            fontsize=8.5,
        )

        splitter = QSplitter(Qt.Vertical)
        splitter.addWidget(table)
        splitter.addWidget(canvas)
        splitter.setSizes([240, 520])
        return splitter

    # ---------- Sekme 2: Karmaşıklık Matrisi ----------
    def _build_confusion_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(8)

        top = QHBoxLayout()
        top.addWidget(QLabel("İncelenecek Model:"))
        combo = QComboBox()
        combo.addItems(self.model_names)
        combo.setCurrentText(self.best_model_name)
        top.addWidget(combo)
        top.addStretch()
        layout.addLayout(top)

        fig, canvas = _create_white_canvas()
        layout.addWidget(NavigationToolbar2QT(canvas, page))
        layout.addWidget(canvas, 1)

        def refresh(model_name: str) -> None:
            try:
                fig.clear()
                self._draw_confusion_matrix(fig, model_name)
                canvas.draw_idle()
            except Exception as exc:
                QMessageBox.critical(self, "Grafik Hatası", str(exc))

        combo.currentTextChanged.connect(refresh)
        refresh(combo.currentText())
        return page

    def _draw_confusion_matrix(self, fig: Figure, model_name: str) -> None:
        cm = self.results["models"][model_name]["confusion"]
        labels = self.results["labels"]
        title = f"{model_name} — Karmaşıklık Matrisi"

        if len(labels) > 20:
            correct = np.diag(cm)
            confused = cm.sum(axis=0) + cm.sum(axis=1) - 2 * correct
            top_idx = np.argsort(confused)[::-1][:15]
            cm = cm[np.ix_(top_idx, top_idx)]
            labels = [labels[i] for i in top_idx]
            title += " (En Çok Karıştırılan İlk 15 Sınıf)"

        ax = fig.add_subplot()
        _style_white_axes(ax)
        img = ax.imshow(cm, cmap="Blues", aspect="auto")
        cbar = fig.colorbar(img, ax=ax, shrink=0.85)
        cbar.ax.tick_params(colors=TEXT_COLOR)

        ticks = np.arange(len(labels))
        ax.set_xticks(ticks, labels, rotation=40, ha="right", fontsize=8.5)
        ax.set_yticks(ticks, labels, fontsize=8.5)
        ax.set_xlabel("Tahmin Edilen Sınıf", fontweight="bold")
        ax.set_ylabel("Gerçek Sınıf", fontweight="bold")
        ax.set_title(title, fontweight="bold")

        threshold = cm.max() / 2.0 if cm.size else 0.0
        for (r, c), val in np.ndenumerate(cm):
            ax.text(
                c,
                r,
                f"{int(val)}",
                ha="center",
                va="center",
                fontsize=7.5 if len(labels) > 12 else 8.5,
                color="#FFFFFF" if val > threshold else TEXT_COLOR,
            )

    # ---------- Sekme 3: Öznitelik Ağır Basma Sıralaması ----------
    def _build_importance_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(8)

        top = QHBoxLayout()
        top.addWidget(QLabel("İncelenecek Model:"))
        combo = QComboBox()
        combo.addItems(self.model_names)
        combo.setCurrentText(self.best_model_name)
        top.addWidget(combo)
        method_lbl = QLabel("")
        method_lbl.setObjectName("hint")
        top.addSpacing(12)
        top.addWidget(method_lbl)
        top.addStretch()
        layout.addLayout(top)

        fig, canvas = _create_white_canvas()
        layout.addWidget(NavigationToolbar2QT(canvas, page))

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(canvas)
        table_holder = QWidget()
        table_layout = QVBoxLayout(table_holder)
        table_layout.setContentsMargins(0, 0, 0, 0)
        splitter.addWidget(table_holder)
        splitter.setSizes([780, 420])
        layout.addWidget(splitter, 1)

        def refresh(model_name: str) -> None:
            try:
                fig.clear()
                model_data = self.results["models"][model_name]
                method_lbl.setText(f"Yöntem: {model_data['importance_method']}")
                ranked = model_data["importance"]

                feats = [item[0] for item in ranked]
                weights = [item[1] for item in ranked]

                ax = fig.add_subplot()
                _style_white_axes(ax)
                bars = ax.barh(feats, weights, color="#1D4ED8")
                ax.bar_label(bars, fmt="%.2f%%", fontsize=8.5, padding=4, color=TEXT_COLOR)
                ax.invert_yaxis()
                max_w = max(weights) if weights else 1.0
                ax.set_xlim(0, max(max_w * 1.18, 1.0))
                ax.grid(axis="x", linestyle="--", alpha=0.35, color="#94A3B8")
                ax.set_xlabel("Katkı Ağırlığı (%)")
                ax.set_title(f"{model_name} — Öznitelik Ağır Basma Sıralaması", fontweight="bold")
                canvas.draw_idle()

                while table_layout.count():
                    widget = table_layout.takeAt(0).widget()
                    if widget is not None:
                        widget.deleteLater()

                rows = [[rank, feat, weight] for rank, (feat, weight) in enumerate(ranked, start=1)]
                table_layout.addWidget(
                    _create_sortable_table(["Sıra", "Öznitelik", "Ağırlık (%)"], rows)
                )
            except Exception as exc:
                QMessageBox.critical(self, "Grafik Hatası", str(exc))

        combo.currentTextChanged.connect(refresh)
        refresh(combo.currentText())
        return page

    # ---------- Sekme 4: Sınıf Bazlı Detaylı Rapor & Model Dışa Aktarma ----------
    def _build_class_report_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(8)

        top = QHBoxLayout()
        top.addWidget(QLabel("İncelenecek Model:"))
        combo = QComboBox()
        combo.addItems(self.model_names)
        combo.setCurrentText(self.best_model_name)
        top.addWidget(combo)
        top.addStretch()

        export_btn = QPushButton(f"En İyi Modeli Dışa Aktar (.joblib) — {self.best_model_name}")
        export_btn.setObjectName("suggest")
        export_btn.clicked.connect(self._export_best_model)
        top.addWidget(export_btn)
        layout.addLayout(top)

        table_container = QVBoxLayout()
        layout.addLayout(table_container, 1)

        def refresh(model_name: str) -> None:
            while table_container.count():
                widget = table_container.takeAt(0).widget()
                if widget is not None:
                    widget.deleteLater()

            rows = [list(row) for row in self.results["models"][model_name]["per_class"]]
            table_container.addWidget(
                _create_sortable_table(
                    ["Sınıf", "Precision", "Recall", "F1-Score", "Support"],
                    rows,
                )
            )

        combo.currentTextChanged.connect(refresh)
        refresh(combo.currentText())
        return page

    def _export_best_model(self) -> None:
        bundle = self.results.get("best_bundle")
        if not bundle or bundle.get("model") is None:
            QMessageBox.warning(self, "Uyarı", "Dışa aktarılacak eğitilmiş model bulunamadı.")
            return

        ds_stem = self.results.get("dataset_name", "model").rsplit(".", 1)[0].lower().replace(" ", "_")
        default_name = f"{ds_stem}_best_{self.best_model_name.lower().replace(' ', '_')}.joblib"
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "En İyi Modeli Dışa Aktar",
            default_name,
            "Joblib Model Dosyası (*.joblib);;Tüm Dosyalar (*.*)",
        )
        if not file_path:
            return

        try:
            saved_path = export_model_joblib(bundle, file_path)
            QMessageBox.information(
                self,
                "Dışa Aktarma Başarılı",
                f"En iyi model ({self.best_model_name}) başarıyla kaydedildi:\n{saved_path}",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Kayıt Hatası", f"Model kaydedilemedi: {exc}")
