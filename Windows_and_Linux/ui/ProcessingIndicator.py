from PySide6 import QtCore, QtGui, QtWidgets


class ProcessingIndicator(QtWidgets.QWidget):
    """
    Small floating spinner shown while an inline replacement request runs.

    The window is deliberately not focusable and ignores mouse input so the
    target application keeps focus while the AI response is generated.
    """

    def __init__(self):
        flags = (
            QtCore.Qt.WindowType.Tool
            | QtCore.Qt.WindowType.FramelessWindowHint
            | QtCore.Qt.WindowType.WindowStaysOnTopHint
            | QtCore.Qt.WindowType.WindowTransparentForInput
            | QtCore.Qt.WindowType.WindowDoesNotAcceptFocus
        )
        super().__init__(None, flags)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.setFixedSize(34, 34)

        self._angle = 0
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(50)
        self._timer.timeout.connect(self._advance)

    def _advance(self):
        self._angle = (self._angle + 30) % 360
        self.update()

    def show_at(self, point=None):
        """Show the spinner at a selection endpoint, or near the cursor."""
        anchor = point if point is not None else QtGui.QCursor.pos()
        self._position_at(anchor, point is not None)
        if not self.isVisible():
            self.show()
        self.raise_()
        if not self._timer.isActive():
            self._timer.start()

    def hide_indicator(self):
        self._timer.stop()
        self.hide()

    def _position_at(self, anchor, at_selection):
        screen = QtGui.QGuiApplication.screenAt(anchor)
        if screen is None:
            screen = QtGui.QGuiApplication.primaryScreen()
        area = screen.availableGeometry()

        if at_selection:
            # The edit-control endpoint is already the top-left of the line
            # directly after the last selected character.
            x = anchor.x()
            y = anchor.y()
        else:
            margin = 12
            x = anchor.x() + margin
            y = anchor.y() + margin
            if x + self.width() > area.right():
                x = anchor.x() - self.width() - margin
            if y + self.height() > area.bottom():
                y = anchor.y() - self.height() - margin

        x = max(area.left(), min(x, area.right() - self.width() + 1))
        y = max(area.top(), min(y, area.bottom() - self.height() + 1))
        self.move(x, y)

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)

        circle = self.rect().adjusted(3, 3, -3, -3)
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(QtGui.QColor(24, 24, 24, 190))
        painter.drawEllipse(circle)

        pen = QtGui.QPen(QtGui.QColor('#4CAF50'), 2)
        pen.setCapStyle(QtCore.Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)

        arc = circle.adjusted(5, 5, -5, -5)
        start_angle = int((90 - self._angle) * 16)
        painter.drawArc(arc, start_angle, -110 * 16)

    def closeEvent(self, event):
        self._timer.stop()
        super().closeEvent(event)
