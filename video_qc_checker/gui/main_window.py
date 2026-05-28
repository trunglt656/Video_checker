from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import QObject, QRunnable, QSize, Qt, QThreadPool, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from video_qc_checker.core.models import FAIL, NEED_MANUAL_REVIEW, PASS
from video_qc_checker.core.qc_engine import run_qc


class WorkerSignals(QObject):
    done = Signal(object)
    failed = Signal(str)


class QcWorker(QRunnable):
    def __init__(
        self,
        video: str,
        image: str,
        product_name: str,
        keywords: str,
        output_dir: str,
    ) -> None:
        super().__init__()
        self.video = video
        self.image = image
        self.product_name = product_name
        self.keywords = [item.strip() for item in keywords.split(",") if item.strip()]
        self.output_dir = output_dir or "reports"
        self.signals = WorkerSignals()

    def run(self) -> None:
        try:
            report = run_qc(
                self.video,
                self.image,
                self.product_name or None,
                self.keywords,
                output_dir=self.output_dir,
            )
        except Exception as exc:  # pragma: no cover - GUI safety net
            self.signals.failed.emit(str(exc))
            return
        self.signals.done.emit(report)


class MetricBox(QFrame):
    def __init__(self, title: str) -> None:
        super().__init__()
        self.setObjectName("metricBox")
        self.title_label = QLabel(title)
        self.title_label.setObjectName("metricTitle")
        self.value_label = QLabel("-")
        self.value_label.setObjectName("metricValue")
        self.value_label.setWordWrap(True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(4)
        layout.addWidget(self.title_label)
        layout.addWidget(self.value_label)

    def set_value(self, value: str) -> None:
        self.value_label.setText(value)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Video QC Checker")
        self.resize(1180, 760)
        self.thread_pool = QThreadPool.globalInstance()
        self._active_worker: QcWorker | None = None
        self._current_report = None

        self.video_input = QLineEdit()
        self.image_input = QLineEdit()
        self.product_name_input = QLineEdit()
        self.keywords_input = QLineEdit()
        self.output_dir_input = QLineEdit("reports")

        self.video_preview = QLabel("Chua chon video")
        self.image_preview = QLabel("Chua chon anh")
        self.status_label = QLabel("CHUA CHAY")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setProperty("qcStatus", "idle")

        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)

        self.product_score_box = MetricBox("Diem khop san pham")
        self.watermark_box = MetricBox("Logo/Watermark ngoai nen tang")
        self.contact_box = MetricBox("Thong tin lien he")
        self.ocr_box = MetricBox("OCR")
        self.sample_box = MetricBox("Frame da kiem tra")
        self.report_box = MetricBox("Bao cao")

        self.reason_list = QListWidget()
        self.evidence_list = QListWidget()
        self.evidence_list.currentItemChanged.connect(self._show_selected_evidence)
        self.evidence_preview = QLabel("Evidence frame se hien thi o day")
        self.evidence_preview.setObjectName("previewBox")
        self.evidence_preview.setAlignment(Qt.AlignCenter)
        self.evidence_preview.setMinimumHeight(260)
        self.evidence_preview.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        self.run_button = QPushButton("Chay QC")
        self.run_button.setObjectName("primaryButton")
        self.run_button.clicked.connect(self.run_check)
        self.open_json_button = QPushButton("Mo JSON")
        self.open_json_button.clicked.connect(lambda: self._open_path(getattr(self._current_report, "json_report_path", None)))
        self.open_excel_button = QPushButton("Mo Excel")
        self.open_excel_button.clicked.connect(lambda: self._open_path(getattr(self._current_report, "excel_report_path", None)))
        self.open_report_folder_button = QPushButton("Mo thu muc report")
        self.open_report_folder_button.clicked.connect(self._open_report_folder)
        for button in (self.open_json_button, self.open_excel_button, self.open_report_folder_button):
            button.setEnabled(False)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self._build_input_panel())
        splitter.addWidget(self._build_result_panel())
        splitter.setSizes([390, 790])
        self.setCentralWidget(splitter)
        self._apply_styles()

    def _build_input_panel(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("sidePanel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(14)

        title = QLabel("Dau vao QC")
        title.setObjectName("panelTitle")
        layout.addWidget(title)

        layout.addWidget(self._path_row("Video san pham", self.video_input, "Chon video", "Video Files (*.mp4 *.mov *.avi *.mkv)"))
        layout.addWidget(self._path_row("Anh san pham", self.image_input, "Chon anh san pham", "Images (*.png *.jpg *.jpeg *.webp)"))
        layout.addWidget(self._text_row("Ten san pham", self.product_name_input, "VD: Yen mach can mong"))
        layout.addWidget(self._text_row("Tu khoa", self.keywords_input, "VD: yen mach, DK Harvest"))
        layout.addWidget(self._directory_row("Thu muc output", self.output_dir_input))

        preview_group = QGroupBox("Preview")
        preview_layout = QGridLayout(preview_group)
        preview_layout.setColumnStretch(0, 1)
        preview_layout.setColumnStretch(1, 1)
        self._prepare_small_preview(self.video_preview)
        self._prepare_small_preview(self.image_preview)
        preview_layout.addWidget(self.video_preview, 0, 0)
        preview_layout.addWidget(self.image_preview, 0, 1)
        layout.addWidget(preview_group)

        test_button = QPushButton("Nap du lieu test")
        test_button.clicked.connect(self._load_test_data)
        button_row = QHBoxLayout()
        button_row.addWidget(test_button)
        button_row.addWidget(self.run_button)
        layout.addLayout(button_row)
        layout.addWidget(self.progress)
        layout.addStretch(1)
        return panel

    def _build_result_panel(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("mainPanel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(14)

        header = QHBoxLayout()
        title = QLabel("Ket qua kiem tra")
        title.setObjectName("panelTitle")
        header.addWidget(title)
        header.addStretch(1)
        header.addWidget(self.status_label)
        layout.addLayout(header)

        metrics = QGridLayout()
        metrics.setHorizontalSpacing(10)
        metrics.setVerticalSpacing(10)
        metrics.addWidget(self.product_score_box, 0, 0)
        metrics.addWidget(self.watermark_box, 0, 1)
        metrics.addWidget(self.contact_box, 0, 2)
        metrics.addWidget(self.ocr_box, 1, 0)
        metrics.addWidget(self.sample_box, 1, 1)
        metrics.addWidget(self.report_box, 1, 2)
        layout.addLayout(metrics)

        reason_group = QGroupBox("Ly do")
        reason_layout = QVBoxLayout(reason_group)
        reason_layout.addWidget(self.reason_list)
        layout.addWidget(reason_group, 1)

        evidence_group = QGroupBox("Evidence frames")
        evidence_layout = QHBoxLayout(evidence_group)
        self.evidence_list.setMinimumWidth(300)
        evidence_layout.addWidget(self.evidence_list, 1)
        evidence_layout.addWidget(self.evidence_preview, 2)
        layout.addWidget(evidence_group, 3)

        report_buttons = QHBoxLayout()
        report_buttons.addStretch(1)
        report_buttons.addWidget(self.open_json_button)
        report_buttons.addWidget(self.open_excel_button)
        report_buttons.addWidget(self.open_report_folder_button)
        layout.addLayout(report_buttons)
        return panel

    def _path_row(self, label: str, line_edit: QLineEdit, title: str, file_filter: str) -> QWidget:
        wrapper = QWidget()
        layout = QVBoxLayout(wrapper)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(QLabel(label))

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        line_edit.setPlaceholderText(label)
        button = QPushButton("Chon")

        def choose_file() -> None:
            path, _ = QFileDialog.getOpenFileName(self, title, str(Path.cwd()), file_filter)
            if path:
                line_edit.setText(path)
                self._refresh_input_previews()

        button.clicked.connect(choose_file)
        row.addWidget(line_edit)
        row.addWidget(button)
        layout.addLayout(row)
        return wrapper

    def _directory_row(self, label: str, line_edit: QLineEdit) -> QWidget:
        wrapper = QWidget()
        layout = QVBoxLayout(wrapper)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(QLabel(label))

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        button = QPushButton("Chon")

        def choose_dir() -> None:
            path = QFileDialog.getExistingDirectory(self, "Chon thu muc output", str(Path.cwd()))
            if path:
                line_edit.setText(path)

        button.clicked.connect(choose_dir)
        row.addWidget(line_edit)
        row.addWidget(button)
        layout.addLayout(row)
        return wrapper

    def _text_row(self, label: str, line_edit: QLineEdit, placeholder: str) -> QWidget:
        wrapper = QWidget()
        layout = QVBoxLayout(wrapper)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(QLabel(label))
        line_edit.setPlaceholderText(placeholder)
        layout.addWidget(line_edit)
        return wrapper

    def _prepare_small_preview(self, label: QLabel) -> None:
        label.setObjectName("previewBox")
        label.setAlignment(Qt.AlignCenter)
        label.setMinimumSize(QSize(150, 150))
        label.setScaledContents(False)

    def _load_test_data(self) -> None:
        root = Path(__file__).resolve().parents[2]
        self.video_input.setText(str(root / "test" / "yen_mach.mp4"))
        self.image_input.setText(str(root / "test" / "yen_mach.png"))
        self.product_name_input.setText("Yen mach can mong")
        self.keywords_input.setText("yen mach, DK Harvest")
        self._refresh_input_previews()

    def _refresh_input_previews(self) -> None:
        video_path = Path(self.video_input.text().strip())
        image_path = Path(self.image_input.text().strip())

        if video_path.exists():
            self.video_preview.setText(f"Video\n{video_path.name}")
        else:
            self.video_preview.setText("Chua chon video")

        if image_path.exists():
            pixmap = QPixmap(str(image_path))
            self._set_preview_pixmap(self.image_preview, pixmap)
        else:
            self.image_preview.setText("Chua chon anh")

    def run_check(self) -> None:
        video = self.video_input.text().strip()
        image = self.image_input.text().strip()
        output_dir = self.output_dir_input.text().strip() or "reports"

        if not video or not image:
            QMessageBox.warning(self, "Thieu dau vao", "Hay chon video san pham va anh san pham.")
            return
        if not Path(video).exists():
            QMessageBox.warning(self, "Video khong ton tai", video)
            return
        if not Path(image).exists():
            QMessageBox.warning(self, "Anh khong ton tai", image)
            return

        self._set_running(True)
        self._reset_result_view()
        self._active_worker = QcWorker(
            video,
            image,
            self.product_name_input.text().strip(),
            self.keywords_input.text().strip(),
            output_dir,
        )
        self._active_worker.signals.done.connect(self._show_report)
        self._active_worker.signals.failed.connect(self._show_error)
        self.thread_pool.start(self._active_worker)

    def _reset_result_view(self) -> None:
        self._current_report = None
        self._set_status("DANG CHAY", "running")
        for metric in (
            self.product_score_box,
            self.watermark_box,
            self.contact_box,
            self.ocr_box,
            self.sample_box,
            self.report_box,
        ):
            metric.set_value("-")
        self.reason_list.clear()
        self.evidence_list.clear()
        self.evidence_preview.setText("Evidence frame se hien thi o day")
        self.evidence_preview.setPixmap(QPixmap())
        for button in (self.open_json_button, self.open_excel_button, self.open_report_folder_button):
            button.setEnabled(False)

    def _set_running(self, running: bool) -> None:
        self.run_button.setEnabled(not running)
        if running:
            self.progress.setRange(0, 0)
        else:
            self.progress.setRange(0, 1)
            self.progress.setValue(0)

    def _show_report(self, report) -> None:
        self._set_running(False)
        self._current_report = report
        self._set_status(report.status, report.status)

        product_conclusion = report.product_match.conclusion or report.product_match.verdict
        self.product_score_box.set_value(
            f"{report.product_match.verdict}\n"
            f"{product_conclusion}\n"
            f"Score {report.product_match.score:.3f}\n"
            f"Top-K {report.product_match.top_k_avg_score:.3f} | Max {report.product_match.max_score:.3f}\n"
            f"Coverage {report.product_match.coverage:.1%}"
        )
        self.watermark_box.set_value(
            f"Co ({len(report.text_scan.watermark_evidence)})"
            if report.text_scan.watermark_detected
            else "Khong thay"
        )
        self.contact_box.set_value(
            f"Co ({len(report.text_scan.contact_evidence)})"
            if report.text_scan.contact_detected
            else "Khong thay"
        )
        self.ocr_box.set_value(
            f"{report.text_scan.ocr_engine}\n"
            f"{'Da xac minh' if report.text_scan.ocr_available else 'Chua kha dung'}"
        )
        self.sample_box.set_value(
            f"{report.sampled_frames} frame\n"
            f"{report.video_metadata.duration_sec:.1f}s, {report.video_metadata.width}x{report.video_metadata.height}"
        )
        self.report_box.set_value(
            f"Decision: {report.qc_decision}\n"
            f"JSON: {'co' if report.json_report_path else 'khong'}\n"
            f"Excel: {'co' if report.excel_report_path else 'khong'}"
        )

        self.reason_list.clear()
        for reason in report.reasons:
            self.reason_list.addItem(reason)

        self.evidence_list.clear()
        for path in report.evidence_frames:
            item = QListWidgetItem(Path(path).name)
            item.setToolTip(path)
            item.setData(Qt.UserRole, path)
            self.evidence_list.addItem(item)
        if self.evidence_list.count():
            self.evidence_list.setCurrentRow(0)
        else:
            self.evidence_preview.setText("Khong co evidence frame")

        for button in (self.open_json_button, self.open_excel_button, self.open_report_folder_button):
            button.setEnabled(True)

    def _show_error(self, message: str) -> None:
        self._set_running(False)
        self._set_status("LOI", FAIL)
        self.reason_list.clear()
        self.reason_list.addItem(message)
        QMessageBox.critical(self, "QC loi", message)

    def _show_selected_evidence(self, current: QListWidgetItem | None, previous: QListWidgetItem | None) -> None:
        if current is None:
            return
        path = current.data(Qt.UserRole)
        pixmap = QPixmap(str(path))
        if pixmap.isNull():
            self.evidence_preview.setText(str(path))
            return
        self._set_preview_pixmap(self.evidence_preview, pixmap)

    def _set_preview_pixmap(self, label: QLabel, pixmap: QPixmap) -> None:
        if pixmap.isNull():
            label.setText("Khong doc duoc anh")
            return
        size = label.size()
        if size.width() < 20 or size.height() < 20:
            size = QSize(260, 260)
        label.setPixmap(pixmap.scaled(size, Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def _set_status(self, text: str, status: str) -> None:
        self.status_label.setText(text)
        self.status_label.setProperty("qcStatus", status)
        self.status_label.style().unpolish(self.status_label)
        self.status_label.style().polish(self.status_label)

    def _open_path(self, path: str | None) -> None:
        if not path:
            return
        resolved = Path(path)
        if not resolved.exists():
            QMessageBox.warning(self, "Khong tim thay file", str(resolved))
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(resolved)))

    def _open_report_folder(self) -> None:
        if not self._current_report or not self._current_report.json_report_path:
            return
        folder = Path(self._current_report.json_report_path).parent
        if os.name == "nt":
            os.startfile(str(folder))  # type: ignore[attr-defined]
        else:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow {
                background: #f5f6f8;
                color: #1f2937;
                font-size: 13px;
            }
            QWidget#sidePanel, QWidget#mainPanel {
                background: #f5f6f8;
            }
            QLabel#panelTitle {
                font-size: 20px;
                font-weight: 700;
                color: #111827;
            }
            QLineEdit {
                min-height: 34px;
                border: 1px solid #cbd5e1;
                border-radius: 6px;
                padding: 6px 8px;
                background: #ffffff;
            }
            QPushButton {
                min-height: 34px;
                border-radius: 6px;
                border: 1px solid #b9c2cf;
                padding: 6px 12px;
                background: #ffffff;
                color: #1f2937;
            }
            QPushButton:hover {
                background: #edf2f7;
            }
            QPushButton#primaryButton {
                background: #2563eb;
                color: #ffffff;
                border-color: #2563eb;
                font-weight: 700;
            }
            QPushButton#primaryButton:disabled {
                background: #94a3b8;
                border-color: #94a3b8;
            }
            QGroupBox {
                border: 1px solid #d8dee8;
                border-radius: 8px;
                margin-top: 10px;
                padding: 12px;
                background: #ffffff;
                font-weight: 700;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 4px;
            }
            QFrame#metricBox {
                background: #ffffff;
                border: 1px solid #d8dee8;
                border-radius: 8px;
            }
            QLabel#metricTitle {
                color: #64748b;
                font-size: 12px;
            }
            QLabel#metricValue {
                color: #111827;
                font-size: 16px;
                font-weight: 700;
            }
            QLabel#previewBox {
                background: #ffffff;
                border: 1px dashed #b9c2cf;
                border-radius: 8px;
                color: #64748b;
            }
            QListWidget {
                border: 1px solid #d8dee8;
                border-radius: 6px;
                background: #ffffff;
                padding: 4px;
            }
            QLabel[qcStatus="PASS"] {
                background: #dcfce7;
                color: #166534;
                border: 1px solid #86efac;
                border-radius: 6px;
                padding: 8px 14px;
                font-weight: 800;
            }
            QLabel[qcStatus="FAIL"] {
                background: #fee2e2;
                color: #991b1b;
                border: 1px solid #fecaca;
                border-radius: 6px;
                padding: 8px 14px;
                font-weight: 800;
            }
            QLabel[qcStatus="NEED_MANUAL_REVIEW"], QLabel[qcStatus="running"] {
                background: #fef3c7;
                color: #92400e;
                border: 1px solid #fde68a;
                border-radius: 6px;
                padding: 8px 14px;
                font-weight: 800;
            }
            QLabel[qcStatus="idle"] {
                background: #e5e7eb;
                color: #374151;
                border: 1px solid #d1d5db;
                border-radius: 6px;
                padding: 8px 14px;
                font-weight: 800;
            }
            """
        )
