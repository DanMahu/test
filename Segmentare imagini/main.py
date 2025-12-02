import sys
import requests
import numpy as np
from PIL import Image
from io import BytesIO
import matplotlib.pyplot as plt

from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QPushButton, QLabel, QFileDialog, QLineEdit, QHBoxLayout, QVBoxLayout, QMessageBox, QSplitter)
from PySide6.QtGui import QPixmap, QImage
from PySide6.QtCore import Qt, QThread, Signal

from model import Segmentator


def colorize_mask(mask):
    cmap = plt.get_cmap("tab20")
    colored = cmap(mask % 20)[:, :, :3]
    colored = (colored * 255).astype(np.uint8)
    return colored

# ------------------- Worker Thread -------------------
class SegmentationThread(QThread):
    finished = Signal(np.ndarray)

    def __init__(self, segmentator, image):
        super().__init__()
        self.segmentator = segmentator
        self.image = image

    def run(self):
        mask = self.segmentator.segment(self.image)
        self.finished.emit(mask)

# ------------------- FIXED LABEL (512×512) -------------------
class FixedLabel(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)

        self.setFixedSize(512, 512)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("border: 1px solid gray;")
        self.pixmap_original = None

    def setPixmap(self, pixmap: QPixmap):
        # scale exact la 512×512
        scaled = pixmap.scaled(
            512, 512,
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        self.pixmap_original = scaled
        super().setPixmap(scaled)


# ------------------- HOVER LABEL -------------------
class HoverLabel(FixedLabel):
    mouse_moved = Signal(int, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)

    def mouseMoveEvent(self, event):
        self.mouse_moved.emit(event.position().x(), event.position().y())
        super().mouseMoveEvent(event)


# ------------------- Main Window -------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("App: Segmentare Imagini")
        self.setFixedSize(1050, 600) # dimensiune fixă
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, False) # dezactivare buton de maximizare


        self.segmentator = Segmentator("upernet_swin_large_local")

        self.image = None
        self.seg_mask = None

        # ------------------- UI elements -------------------
        self.url_input = QLineEdit()
        self.url_input.setPlaceholderText("Introdu URL-ul imaginii")

        self.btn_load_url = QPushButton("Încarcă din URL")
        self.btn_load_file = QPushButton("Încarcă imagine locală")
        self.btn_run = QPushButton("Rulează segmentarea")

        self.label_input = FixedLabel()
        self.label_output = HoverLabel()

        self.label_classinfo = QLabel("Clasă: —")
        self.label_classinfo.setStyleSheet("font-size: 14px; padding: 5px;")

        self.label_output.mouse_moved.connect(self.on_mouse_move_over_output)

        # ------------------- Layout -------------------
        top = QHBoxLayout()
        top.addWidget(self.url_input)
        top.addWidget(self.btn_load_url)
        top.addWidget(self.btn_load_file)
        top.addWidget(self.btn_run)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self.label_input)
        splitter.addWidget(self.label_output)
        splitter.setSizes([512, 512])

        class_info_box = QHBoxLayout()
        class_info_box.addStretch(1)
        class_info_box.addWidget(self.label_classinfo)
        class_info_box.addStretch(1)

        layout = QVBoxLayout()
        layout.addLayout(top)
        layout.addWidget(splitter)
        layout.addLayout(class_info_box)

        central = QWidget()
        central.setLayout(layout)
        self.setCentralWidget(central)

        # Events
        self.btn_load_url.clicked.connect(self.load_from_url)
        self.btn_load_file.clicked.connect(self.load_from_file)
        self.btn_run.clicked.connect(self.run_segmentation)

    # ----------------- Helpers -----------------
    def show_image(self, image, label):
        qimage = QImage(
            image.tobytes(),
            image.width, image.height,
            QImage.Format_RGB888
        )
        pix = QPixmap.fromImage(qimage)
        label.setPixmap(pix)

    # ----------------- Actions -----------------
    def load_from_url(self):
        try:
            response = requests.get(self.url_input.text())
            self.image = Image.open(BytesIO(response.content)).convert("RGB")
            self.image = self.image.resize((512, 512))
            self.show_image(self.image, self.label_input)
        except:
            QMessageBox.critical(self, "Eroare", "Nu s-a putut încărca imaginea")

    def load_from_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Selectează o imagine",
            filter="Images (*.png *.jpg *.jpeg)"
        )
        if path:
            self.image = Image.open(path).convert("RGB")
            self.image = self.image.resize((512, 512))
            self.show_image(self.image, self.label_input)

    def run_segmentation(self):
        if self.image is None:
            QMessageBox.warning(self, "Atenție", "Încarcă mai întâi o imagine")
            return

        # dezactivează butonul cât timp segmentarea rulează
        self.btn_run.setEnabled(False)

        self.thread = SegmentationThread(self.segmentator, self.image)
        self.thread.finished.connect(self.show_result)
        self.thread.start()

    def show_result(self, mask):
        # reactiveză butonul de segmentare când s-a încheiat
        self.btn_run.setEnabled(True)

        self.seg_mask = mask

        # mask + original sunt deja 512×512
        mask_color = colorize_mask(mask)
        mask_img = Image.fromarray(mask_color).convert("RGB")

        overlay = Image.blend(
            self.image,
            mask_img,
            alpha=0.5
        )

        self.show_image(overlay, self.label_output)
        self.label_classinfo.setText("Clasă: —")

    # ----------------- MOUSE HOVER -----------------
    def on_mouse_move_over_output(self, x, y):
        if self.seg_mask is None:
            return

        # imaginea e fix 512×512 și ocupă tot label-ul
        disp_w = 512
        disp_h = 512

        if not (0 <= x < disp_w and 0 <= y < disp_h):
            self.label_classinfo.setText("Clasă: —")
            return

        mask_h, mask_w = self.seg_mask.shape

        scale_x = mask_w / disp_w
        scale_y = mask_h / disp_h

        mask_x = int(x * scale_x)
        mask_y = int(y * scale_y)

        if 0 <= mask_x < mask_w and 0 <= mask_y < mask_h:
            class_id = int(self.seg_mask[mask_y, mask_x])
            class_name = self.segmentator.model.config.id2label.get(class_id, "unknown")
            self.label_classinfo.setText(f"Clasă: {class_id} – {class_name}")
        else:
            self.label_classinfo.setText("Clasă: —")


# ------------------- Run App -------------------
app = QApplication(sys.argv)
window = MainWindow()
window.show()
sys.exit(app.exec())