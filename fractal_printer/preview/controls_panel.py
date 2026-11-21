import json
from collections import deque

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtGui import QDoubleValidator
from PyQt6.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QWidget,
)


class CoupledBox(QWidget):
    value_changed = pyqtSignal(float)
    editing_finished = pyqtSignal()

    def __init__(self, name: str, parent=None, max=1, min=-1, step=0.001, default=0):
        super().__init__(parent)

        self.setLayout(QHBoxLayout())
        self.layout().setContentsMargins(0, 0, 0, 0)

        self.label = QLabel(name)
        self.layout().addWidget(self.label)

        self.max = max
        self.min = min
        self.step = step
        self.default = default
        self.value = default

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.layout().addWidget(self.slider)
        steps = int((max - min) / step)
        self.slider.setMinimum(0)
        self.slider.setMaximum(steps)
        self.slider.setValue(int((self.value - min) / step))

        self.lineedit = QLineEdit()
        self.layout().addWidget(self.lineedit)
        self.lineedit.setFixedWidth(100)
        self.lineedit.setText(f"{default:.3f}")
        self.lineedit.setValidator(
            QDoubleValidator(
                min, max, 3, notation=QDoubleValidator.Notation.StandardNotation
            )
        )

        # Connect slider and lineedit
        self.slider.valueChanged.connect(
            lambda: self.update_value(value=self.slider.value() * step + min)
        )
        self.slider.sliderReleased.connect(lambda: self.editing_finished.emit())
        self.lineedit.editingFinished.connect(
            lambda: self.update_value(value=float(self.lineedit.text()), final=True)
        )

    def update_value(self, value, silent=False, final=False):
        self.value = value
        self.lineedit.setText(f"{value:.3f}")
        self.slider.setValue(int((value - self.min) / self.step))
        if not silent:
            self.value_changed.emit(self.value)
        if final:
            self.editing_finished.emit()

    def reset(self):
        self.update_value(self.default, silent=True)

    def toggle(self, state):
        self.setVisible(state)
        self.value_changed.emit(self.value)


class QuaternionSelector(QWidget):
    value_changed = pyqtSignal(list)
    editing_finished = pyqtSignal()

    def __init__(self, name: str, parent=None):
        super().__init__(parent)
        self.setMinimumSize(QSize(0, 0))
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setObjectName("quaternionSelector")
        self.setStyleSheet(
            "QWidget#quaternionSelector {"
            "  background-color: rgba(128, 128, 128, 40);"
            "  border-radius: 4px;"
            "}"
        )
        self.setLayout(QFormLayout())
        self.layout().setVerticalSpacing(2)
        self.layout().setContentsMargins(4, 4, 4, 4)

        titlebox = QHBoxLayout()

        namelabel = QLabel(name)
        namelabel.setStyleSheet("font-weight: bold;")
        titlebox.addWidget(namelabel)

        self.enabledbox = QCheckBox("Enable")
        self.enabledbox.checkStateChanged.connect(self.toggle)
        titlebox.addWidget(self.enabledbox)

        self.zerobutton = QPushButton("Clear")
        self.zerobutton.clicked.connect(self.clear)
        titlebox.addWidget(self.zerobutton)

        titlebox.addStretch(1)

        self.layout().addRow(titlebox)

        self.controls = {}
        for axis in ["x", "y", "z", "w"]:
            c = CoupledBox(axis, parent=self)
            c.value_changed.connect(lambda: self.value_changed.emit(self.components))
            c.editing_finished.connect(self.editing_finished)
            self.controls[axis] = c
            self.layout().addRow(c)

    @property
    def components(self):
        "Components of the quaterion, as a 4-element list."
        return [self.controls[name].value for name in self.controls]

    @components.setter
    def components(self, value):
        for i, n in enumerate(self.controls):
            self.controls[n].update_value(value[i], silent=True)

    def toggle(self):
        state = self.enabledbox.isChecked()
        self.zerobutton.setVisible(state)
        for n in self.controls:
            self.controls[n].toggle(state)

    def clear(self):
        for n in self.controls:
            self.controls[n].reset()
        self.update_value()


UNDO_DEQUEUE_LENGTH = 50


class ControlsPanel(QScrollArea):
    controlsChanged = pyqtSignal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.widget = QWidget()
        self.layout = QFormLayout()
        self.layout.setVerticalSpacing(2)
        self.layout.setContentsMargins(4, 4, 4, 4)
        self.widget.setLayout(self.layout)
        self.setWidget(self.widget)

        # Setup the history log
        self.history = deque(maxlen=UNDO_DEQUEUE_LENGTH)
        self.rollback = -1  # Index in history we're looking at

        # Add the coefficient controls
        self.coeffs = [QuaternionSelector(f"C{n}") for n in range(9)]

        # Add the other controls
        self.controls = {
            "slice": CoupledBox("Slice"),
            "offset": CoupledBox(
                "Offset", min=0.0001, max=0.01, step=0.0001, default=0.005
            ),
            "iterations": CoupledBox("Iterations", min=1, max=20, step=1, default=10),
        }

        for c in self.coeffs:
            self.layout.addRow(c)
            c.value_changed.connect(self.refresh_settings)
            c.editing_finished.connect(self.snapshot)
            c.enabledbox.setChecked(False)
            c.toggle()

        for c in self.controls.values():
            self.layout.addRow(c)
            c.value_changed.connect(self.refresh_settings)
            c.editing_finished.connect(self.snapshot)

        self.refresh_settings()

    def refresh_settings(self):
        settings = {}
        power = 0
        coefficients = []
        for n, c in enumerate(self.coeffs):
            if c.enabledbox.isChecked():
                power = max(power, n)
                coefficients.append(c.components)
            else:
                coefficients.append([0] * 4)

        settings["coefficients"] = coefficients
        settings["power"] = power
        settings["bailout"] = 10000

        for name, control in self.controls.items():
            settings[name] = control.value

        self.controlsChanged.emit(settings)
        self.settings = settings

    def get_controls(self):
        return self.settings

    def set_controls(self, settings, log=True):
        for i, c in enumerate(settings["coefficients"]):
            self.coeffs[i].components = c
            self.coeffs[i].enabledbox.setChecked(any(c))
            self.coeffs[i].toggle()

        for name, control in self.controls.items():
            try:
                control.update_value(settings[name], silent=True)
            except KeyError:
                pass

        self.refresh_settings()
        if log:
            self.snapshot()

    def snapshot(self):
        # If things haven't changed, ignore the update
        if (
            len(self.history) >= -self.rollback
            and self.history[self.rollback] == self.settings
        ):
            return

        # If we're rolled back, delete the rest of the log
        if self.rollback < -1:
            for _ in range(-self.rollback - 1):
                self.history.pop()
            self.rollback = -1

        self.history.append(self.settings)

    def undo(self):
        if -self.rollback < len(self.history):
            self.rollback = self.rollback - 1
            self.set_controls(self.history[self.rollback], log=False)

    def redo(self):
        if self.rollback < -1:
            self.rollback = self.rollback + 1
            self.set_controls(self.history[self.rollback], log=False)
