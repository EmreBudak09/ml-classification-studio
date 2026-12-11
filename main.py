"""ML Sınıflandırma ve Öznitelik Analiz Stüdyosu giriş noktası."""
from __future__ import annotations

import sys
import traceback

# PySide6 import kancasının "six" kütüphanesiyle çakışmasını önlemek için önce yüklenir.
import pandas  # noqa: F401
import matplotlib.dates  # noqa: F401

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication, QMessageBox

from src.main_window import MainWindow

HIGH_CONTRAST_WHITE_QSS = """
QWidget {
    color: #0F172A;
    font-size: 13px;
    font-family: "Segoe UI", Arial, sans-serif;
}
QMainWindow, QDialog, QMessageBox {
    background-color: #FFFFFF;
}
QStatusBar {
    background-color: #F8FAFC;
    color: #0F172A;
    border-top: 1px solid #CBD5E1;
    padding: 4px 8px;
}
QGroupBox, QFrame#card, QFrame#innerPanel {
    background-color: #F8FAFC;
    border: 1px solid #CBD5E1;
    border-radius: 8px;
}
QGroupBox {
    margin-top: 14px;
    padding: 14px 10px 10px 10px;
    font-weight: bold;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
    color: #0F172A;
    background-color: #FFFFFF;
}
QGroupBox QLabel, QFrame#card QLabel, QFrame#innerPanel QLabel {
    background: transparent;
    font-weight: normal;
}
QGroupBox QCheckBox, QFrame#innerPanel QCheckBox {
    background: transparent;
    font-weight: normal;
    spacing: 6px;
}
QLabel#title {
    font-size: 21px;
    font-weight: bold;
    color: #0F172A;
}
QLabel#subtitle, QLabel#hint, QLabel#cardSub {
    font-size: 12px;
    color: #475569;
}
QLabel#cardTitle {
    font-size: 12px;
    font-weight: bold;
    color: #334155;
}
QLabel#cardValue {
    font-size: 24px;
    font-weight: bold;
    color: #1D4ED8;
}
QLabel#sectionLabel, QLabel#colHeader {
    font-weight: bold;
    color: #0F172A;
}
QLabel#summaryBanner {
    background-color: #F8FAFC;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    padding: 8px 12px;
    font-weight: bold;
    color: #0F172A;
}
QComboBox, QSpinBox {
    background-color: #FFFFFF;
    color: #0F172A;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    padding: 6px 10px;
}
QComboBox:focus, QSpinBox:focus {
    border: 1px solid #1D4ED8;
}
QComboBox:disabled, QSpinBox:disabled {
    background-color: #F1F5F9;
    color: #94A3B8;
    border: 1px solid #E2E8F0;
}
QCheckBox:disabled {
    color: #94A3B8;
}
QPushButton {
    background-color: #1D4ED8;
    color: #FFFFFF;
    border: none;
    border-radius: 6px;
    padding: 9px 14px;
    font-weight: bold;
}
QPushButton:hover {
    background-color: #1E40AF;
}
QPushButton#suggest {
    background-color: #047857;
    color: #FFFFFF;
}
QPushButton#suggest:hover {
    background-color: #065F46;
}
QPushButton#clear {
    background-color: #B91C1C;
    color: #FFFFFF;
}
QPushButton#clear:hover {
    background-color: #991B1B;
}
QPushButton#secondary, QPushButton#miniSecondary {
    background-color: #FFFFFF;
    color: #0F172A;
    border: 1px solid #CBD5E1;
    font-weight: bold;
}
QPushButton#miniSecondary {
    padding: 4px 10px;
}
QPushButton#secondary:hover, QPushButton#miniSecondary:hover {
    background-color: #E2E8F0;
}
QPushButton:disabled,
QPushButton#suggest:disabled,
QPushButton#clear:disabled,
QPushButton#secondary:disabled,
QPushButton#miniSecondary:disabled {
    background-color: #E2E8F0;
    color: #64748B;
    border: 1px solid #CBD5E1;
}
QTableWidget {
    background-color: #FFFFFF;
    alternate-background-color: #F8FAFC;
    border: 1px solid #CBD5E1;
    gridline-color: #E2E8F0;
    color: #0F172A;
}
QHeaderView::section {
    background-color: #F8FAFC;
    color: #0F172A;
    border: 1px solid #CBD5E1;
    padding: 6px 8px;
    font-weight: bold;
}
QTabWidget::pane {
    border: 1px solid #CBD5E1;
    background-color: #FFFFFF;
    border-radius: 4px;
}
QTabBar::tab {
    background-color: #F8FAFC;
    color: #0F172A;
    border: 1px solid #CBD5E1;
    padding: 8px 16px;
    margin-right: 2px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
}
QTabBar::tab:selected {
    background-color: #FFFFFF;
    color: #1D4ED8;
    font-weight: bold;
    border-bottom: 2px solid #1D4ED8;
}
QProgressBar {
    background-color: #F8FAFC;
    border: 1px solid #CBD5E1;
    border-radius: 5px;
    text-align: center;
    color: #0F172A;
    font-weight: bold;
    min-height: 16px;
}
QProgressBar::chunk {
    background-color: #1D4ED8;
    border-radius: 4px;
}
"""


def apply_high_contrast_theme(app: QApplication) -> None:
    """Uygulamaya yüksek kontrastlı beyaz tema uygular."""
    app.setStyle("Fusion")
    palette = QPalette()
    color_map = [
        (QPalette.Window, "#FFFFFF"),
        (QPalette.Base, "#FFFFFF"),
        (QPalette.AlternateBase, "#F8FAFC"),
        (QPalette.Button, "#F8FAFC"),
        (QPalette.WindowText, "#0F172A"),
        (QPalette.Text, "#0F172A"),
        (QPalette.ButtonText, "#0F172A"),
        (QPalette.Highlight, "#1D4ED8"),
        (QPalette.HighlightedText, "#FFFFFF"),
    ]
    for role, hex_color in color_map:
        palette.setColor(role, QColor(hex_color))
    app.setPalette(palette)
    app.setStyleSheet(HIGH_CONTRAST_WHITE_QSS)


def main() -> None:
    app = QApplication(sys.argv)
    apply_high_contrast_theme(app)

    def handle_uncaught(exc_type, exc_value, exc_tb) -> None:
        traceback.print_exception(exc_type, exc_value, exc_tb)
        QMessageBox.critical(None, "Beklenmeyen Hata", f"{exc_type.__name__}: {exc_value}")

    sys.excepthook = handle_uncaught
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
