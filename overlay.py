import re
import sys
import ctypes
import ctypes.util

from PyQt6.QtWidgets import QWidget, QLabel, QVBoxLayout, QLineEdit, QScrollArea
from PyQt6.QtCore import Qt, pyqtSignal, QObject, QTimer
from PyQt6.QtGui import QFont

_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")


def hide_from_screen_capture(widget):
    """Make window invisible to screen sharing and recording on macOS.

    Sets NSWindow.sharingType = NSWindowSharingNone (0).
    Works with Zoom, Teams, Meet, OBS, QuickTime, etc.
    """
    if sys.platform != "darwin":
        return
    try:
        objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.objc_msgSend.restype = ctypes.c_void_p
        objc.objc_msgSend.argtypes = [ctypes.c_void_p, ctypes.c_void_p]

        nsview = int(widget.winId())
        sel_window = objc.sel_registerName(b"window")
        nswindow = objc.objc_msgSend(nsview, sel_window)

        # NSWindowSharingNone = 0
        sel_set_sharing = objc.sel_registerName(b"setSharingType:")
        objc.objc_msgSend.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64
        ]
        objc.objc_msgSend(nswindow, sel_set_sharing, 0)
    except Exception:
        pass  # non-fatal — overlay still works, just visible in screen share

class OverlaySignals(QObject):
    append = pyqtSignal(str)
    replace = pyqtSignal(str)
    speculative = pyqtSignal(str)
    status = pyqtSignal(str)
    chat_submitted = pyqtSignal(str)
    toggle_listen = pyqtSignal()

class Overlay(QWidget):
    def __init__(self):
        super().__init__()
        self.signals = OverlaySignals()
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.resize(540, 400)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        # Top bar with status and listen toggle
        from PyQt6.QtWidgets import QHBoxLayout, QPushButton
        top_bar = QHBoxLayout()
        top_bar.setContentsMargins(4, 4, 4, 0)

        self.status_label = QLabel("⏸ paused")
        self.status_label.setStyleSheet("color: #aaa; font-size: 11px; padding: 4px 8px;")

        self.listen_btn = QPushButton("Start Listening")
        self.listen_btn.setStyleSheet(
            "QPushButton { color: white; background: rgba(255,255,255,40); border: none; border-radius: 4px; padding: 4px 12px; font-size: 11px; }"
            "QPushButton:hover { background: rgba(255,255,255,60); }"
        )
        self.listen_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.listen_btn.clicked.connect(self._on_listen_clicked)

        top_bar.addWidget(self.status_label)
        top_bar.addStretch()
        top_bar.addWidget(self.listen_btn)

        # Scrollable response area
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.scroll_area.setStyleSheet(
            "QScrollArea { background: rgba(0,0,0,180); border-radius: 12px; border: none; }"
            "QScrollBar:vertical { background: rgba(255,255,255,20); width: 6px; border-radius: 3px; }"
            "QScrollBar::handle:vertical { background: rgba(255,255,255,80); border-radius: 3px; min-height: 20px; }"
            "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }"
        )

        self.response = QLabel("")
        self.response.setWordWrap(True)
        self.response.setFont(QFont("Helvetica Neue", 16))
        self.response.setStyleSheet("color: white; padding: 16px; background: transparent;")
        self.response.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.response.setTextFormat(Qt.TextFormat.RichText)

        self.scroll_area.setWidget(self.response)

        self.chat_input = QLineEdit()
        self.chat_input.setPlaceholderText("Type a question if audio didn't pick up...")
        self.chat_input.setFont(QFont("Helvetica Neue", 13))
        self.chat_input.setStyleSheet(
            "color: white; background: rgba(0,0,0,200);"
            "padding: 8px 12px; border: 1px solid rgba(255,255,255,60);"
            "border-radius: 8px;"
        )
        self.chat_input.returnPressed.connect(self._on_chat_submit)

        layout.addLayout(top_bar)
        layout.addWidget(self.scroll_area, 1)
        layout.addWidget(self.chat_input)

        self.signals.append.connect(self._on_append)
        self.signals.replace.connect(self._on_replace)
        self.signals.speculative.connect(self._on_speculative)
        self.signals.status.connect(self.status_label.setText)

        self._drag = None
        self._raw_text = ""
        self._spec_text = ""

    @staticmethod
    def _to_html(text):
        html = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        html = _BOLD_RE.sub(r"<b>\1</b>", html)
        html = html.replace("\n", "<br>")
        return html

    def _scroll_to_bottom(self):
        sb = self.scroll_area.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _on_append(self, text):
        self._raw_text += text
        self._update_text()

    def _on_replace(self, text):
        self._raw_text = text
        self._update_text()

    def _on_speculative(self, text):
        self._spec_text = text
        self._update_text()
        
    def _update_text(self):
        html = self._to_html(self._raw_text)
        if self._spec_text:
            html += f"<br><br><span style='color: #888;'><i>Hearing: {self._to_html(self._spec_text)}...</i></span>"
        self.response.setText(html)
        QTimer.singleShot(10, self._scroll_to_bottom)

    def _on_chat_submit(self):
        text = self.chat_input.text().strip()
        if text:
            self.chat_input.clear()
            self.signals.chat_submitted.emit(text)

    def _on_listen_clicked(self):
        if self.listen_btn.text() == "Start Listening":
            self.listen_btn.setText("Stop Listening")
            self.status_label.setStyleSheet("color: #66ff99; font-size: 11px; padding: 4px 8px;")
        else:
            self.listen_btn.setText("Start Listening")
            self.status_label.setStyleSheet("color: #aaa; font-size: 11px; padding: 4px 8px;")
        self.signals.toggle_listen.emit()

    def mousePressEvent(self, e):
        if self.chat_input.geometry().contains(e.position().toPoint()):
            return
        if self.scroll_area.geometry().contains(e.position().toPoint()):
            return  # let scroll area handle scrolling
        self._drag = e.globalPosition().toPoint() - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, e):
        if self._drag:
            self.move(e.globalPosition().toPoint() - self._drag)

    def mouseReleaseEvent(self, e):
        self._drag = None
