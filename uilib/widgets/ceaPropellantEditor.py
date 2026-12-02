"""NASA CEA propellant formulation editor.

This widget is shown by :class:`PropellantEditor` when "Use NASA CEA" is on.
Burn rate (a, n) stays in the original tabs: CEA does not predict burn rate.
"""

import copy

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QTableWidget,
    QVBoxLayout,
    QWidget,
)

from motorlib.cea import (
    CUSTOM_KEY,
    DEFAULT_P_MAX,
    DEFAULT_P_MIN,
    DEFAULT_POINTS,
    DEFAULT_T0,
    INGREDIENTS,
    PRESETS,
    CeaError,
    availability_message,
    cea_available,
    evaluate,
    format_preview,
    parse_formula,
)


class _CustomReactantDialog(QDialog):
    """Collect a reactant that is not in the NASA thermo library."""

    def __init__(self, parent, custom=None):
        super().__init__(parent)
        self.setWindowTitle("Custom CEA reactant")
        custom = custom or {}
        form = QFormLayout(self)
        self.name = self._line(custom.get("name", ""))
        formula = custom.get("formula") or {}
        if isinstance(formula, dict):
            formula_text = " ".join(f"{symbol}={count:g}" for symbol, count in formula.items())
        else:
            formula_text = str(formula)
        self.formula = self._line(formula_text)
        self.molecular_weight = QDoubleSpinBox()
        self.molecular_weight.setRange(0.0, 10000.0)
        self.molecular_weight.setDecimals(4)
        self.molecular_weight.setSpecialValueText("from formula")
        self.molecular_weight.setValue(float(custom.get("molecularWeight") or 0.0))
        self.enthalpy = QDoubleSpinBox()
        self.enthalpy.setRange(-1.0e7, 1.0e7)
        self.enthalpy.setDecimals(3)
        self.enthalpy.setValue(float(custom.get("enthalpy") or 0.0))
        self.units = QComboBox()
        self.units.addItems(["kJ/mol", "cal/mol"])
        units = str(custom.get("enthalpyUnits") or "kJ/mol")
        if units in ("kJ/mol", "cal/mol"):
            self.units.setCurrentText(units)
        self.density = QDoubleSpinBox()
        self.density.setRange(0.01, 30.0)
        self.density.setDecimals(3)
        self.density.setSuffix(" g/cm³")
        self.density.setValue(float(custom.get("density") or 1.0))
        form.addRow("Name", self.name)
        form.addRow("Formula", self.formula)
        form.addRow("Molecular weight (0 = compute)", self.molecular_weight)
        form.addRow("ΔHf", self.enthalpy)
        form.addRow("ΔHf units", self.units)
        form.addRow("Density", self.density)
        hint = QLabel(
            "Symbols are sent to CEA in uppercase (C, H, O, N, CU, CR, SR, BA, AL, CL). "
            "Cu=1 Cr=2 is stored as CU and CR. "
            "Example: C=7.075 H=10.65 O=0.223 N=0.063"
        )
        hint.setWordWrap(True)
        form.addRow(hint)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    @staticmethod
    def _line(text):
        from PyQt6.QtWidgets import QLineEdit
        editor = QLineEdit()
        editor.setText(text)
        return editor

    def values(self):
        formula = parse_formula(self.formula.text())
        custom = {
            "name": self.name.text().strip() or "CUSTOM",
            "formula": formula,
            "enthalpy": float(self.enthalpy.value()),
            "enthalpyUnits": self.units.currentText(),
            "density": float(self.density.value()),
        }
        if self.molecular_weight.value() > 0:
            custom["molecularWeight"] = float(self.molecular_weight.value())
        return custom


class CeaPropellantPanel(QWidget):
    """Preset, ingredient table, equilibrium choice, and a CEA preview."""

    referenceReady = pyqtSignal(float, float, float)
    densityReady = pyqtSignal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("ceaPropellantPanel")
        self._rows = []
        self._last_row = None
        self._loading_table = False

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        box = QGroupBox("NASA CEA thermochemistry")
        root.addWidget(box)
        layout = QVBoxLayout(box)

        self.status = QLabel(availability_message() if not cea_available() else
                             "CEA computes Tc, γ, M, and c*. Burn rate a·P^n stays in the tabs below.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        form = QFormLayout()
        self.preset = QComboBox()
        self.preset.addItem("Custom formulation", "")
        for preset in PRESETS:
            self.preset.addItem(preset["label"], preset["id"])
        self.preset.currentIndexChanged.connect(self._preset_changed)
        form.addRow("Preset", self.preset)

        self.equilibrium = QComboBox()
        self.equilibrium.addItem("Shifting equilibrium", "shifting")
        self.equilibrium.addItem("Frozen equilibrium", "frozen")
        form.addRow("Equilibrium", self.equilibrium)

        self.t0 = QDoubleSpinBox()
        self.t0.setRange(200.0, 600.0)
        self.t0.setDecimals(2)
        self.t0.setSuffix(" K")
        self.t0.setValue(DEFAULT_T0)
        form.addRow("Initial reactant temperature", self.t0)

        self.efficiency = QDoubleSpinBox()
        self.efficiency.setRange(0.5, 1.5)
        self.efficiency.setDecimals(3)
        self.efficiency.setSingleStep(0.01)
        self.efficiency.setValue(1.0)
        form.addRow("c* efficiency", self.efficiency)

        self.pmin = QDoubleSpinBox()
        self.pmin.setRange(0.1, 20.0)
        self.pmin.setDecimals(2)
        self.pmin.setSuffix(" MPa")
        self.pmin.setValue(DEFAULT_P_MIN / 1e6)
        self.pmax = QDoubleSpinBox()
        self.pmax.setRange(0.2, 40.0)
        self.pmax.setDecimals(2)
        self.pmax.setSuffix(" MPa")
        self.pmax.setValue(DEFAULT_P_MAX / 1e6)
        self.points = QSpinBox()
        self.points.setRange(4, 24)
        self.points.setValue(DEFAULT_POINTS)
        grid = QHBoxLayout()
        grid.addWidget(self.pmin)
        grid.addWidget(self.pmax)
        grid.addWidget(self.points)
        form.addRow("Pressure grid (min, max, points)", grid)
        layout.addLayout(form)

        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Ingredient", "Weight"])
        header = self.table.horizontalHeader()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setMaximumHeight(180)
        self.table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        layout.addWidget(self.table)

        buttons = QHBoxLayout()
        self.addButton = QPushButton("Add ingredient")
        self.removeButton = QPushButton("Remove")
        self.normalizeButton = QPushButton("Normalize")
        self.customButton = QPushButton("Edit custom…")
        self.addButton.clicked.connect(self._add_row)
        self.removeButton.clicked.connect(self._remove_row)
        self.normalizeButton.clicked.connect(self.normalize)
        self.customButton.clicked.connect(self._edit_selected_custom)
        for button in (self.addButton, self.removeButton, self.normalizeButton, self.customButton):
            buttons.addWidget(button)
        layout.addLayout(buttons)

        actions = QHBoxLayout()
        self.runButton = QPushButton("Run CEA")
        self.runButton.setObjectName("runCeaButton")
        self.writeButton = QPushButton("Write 1000 psi Tc, γ, M into manual tabs")
        self.densityButton = QPushButton("Set density from ρ_theo")
        self.runButton.clicked.connect(self._on_run)
        self.writeButton.clicked.connect(self._write_reference)
        self.densityButton.clicked.connect(self._use_density)
        actions.addWidget(self.runButton)
        actions.addWidget(self.writeButton)
        actions.addWidget(self.densityButton)
        layout.addLayout(actions)

        self.preview = QLabel("Click Run CEA to fill Tc, γ, M, c*, ρ_theo, and the erosion chemistry.")
        self.preview.setWordWrap(True)
        layout.addWidget(self.preview)
        note = QLabel(
            "X is the gas-phase mole fraction (condensed AL2O3(L) excluded). "
            "Y is the total-stream mass fraction. Geisler uses chamber X_H2O. "
            "Evans uses throat Y_H2O and Y_OH. Bartz uses throat μ, Pr, and cp."
        )
        note.setWordWrap(True)
        layout.addWidget(note)

    def load_block(self, block):
        """Show a saved ``propellant.cea`` dictionary. ``None`` clears the table."""
        block = block or {}
        self._rows = []
        for item in block.get("ingredients") or []:
            self._rows.append({
                "key": item.get("key") or "AP",
                "weightPercent": float(item.get("weightPercent", 0.0) or 0.0),
                "custom": copy.deepcopy(item.get("custom")) if item.get("custom") else None,
            })
        mode = str(block.get("equilibrium") or "shifting")
        self.equilibrium.setCurrentIndex(1 if mode == "frozen" else 0)
        self.t0.setValue(float(block.get("initialTemperature", DEFAULT_T0) or DEFAULT_T0))
        self.efficiency.setValue(float(block.get("cstarEfficiency", 1.0) or 1.0))
        self.pmin.setValue(float(block.get("pressureMin", DEFAULT_P_MIN) or DEFAULT_P_MIN) / 1e6)
        self.pmax.setValue(float(block.get("pressureMax", DEFAULT_P_MAX) or DEFAULT_P_MAX) / 1e6)
        self.points.setValue(int(block.get("pressurePoints", DEFAULT_POINTS) or DEFAULT_POINTS))
        self.preset.blockSignals(True)
        self.preset.setCurrentIndex(0)
        self.preset.blockSignals(False)
        self._last_row = None
        self.preview.setText("Click Run CEA to fill Tc, γ, M, c*, ρ_theo, and the erosion chemistry.")
        self._rebuild_table()

    def to_block(self, use):
        """Recipe dictionary for ``Propellant.cea``, or None when there is nothing to save."""
        ingredients = []
        for row in self._rows:
            percent = float(row.get("weightPercent") or 0.0)
            if percent <= 0 and not use:
                continue
            item = {"key": row.get("key") or "AP", "weightPercent": percent}
            if item["key"] == CUSTOM_KEY:
                item["custom"] = copy.deepcopy(row.get("custom") or {})
            ingredients.append(item)
        if not ingredients and not use:
            return None
        return {
            "useCea": bool(use),
            "equilibrium": self.equilibrium.currentData(),
            "initialTemperature": float(self.t0.value()),
            "cstarEfficiency": float(self.efficiency.value()),
            "pressureMin": float(self.pmin.value()) * 1e6,
            "pressureMax": float(self.pmax.value()) * 1e6,
            "pressurePoints": int(self.points.value()),
            "ingredients": ingredients,
        }

    def normalize(self):
        total = sum(float(row.get("weightPercent") or 0.0) for row in self._rows)
        if total <= 0:
            self.preview.setText("Enter weight percents before normalizing.")
            return
        for row in self._rows:
            row["weightPercent"] = 100.0 * float(row.get("weightPercent") or 0.0) / total
        self._rebuild_table()

    def run_cea(self):
        """Solve the current recipe and refresh the preview. Returns the reference-pressure row."""
        if not cea_available():
            self.preview.setText(availability_message())
            raise CeaError(availability_message())
        block = self.to_block(True)
        row = evaluate(block)
        self._last_row = row
        self.preview.setText(format_preview(row))
        return row

    def _on_run(self):
        try:
            self.run_cea()
        except Exception as exc:
            self.preview.setText(str(exc))
            QMessageBox.warning(self, "NASA CEA", str(exc))

    def _write_reference(self):
        try:
            row = self._last_row or self.run_cea()
        except Exception as exc:
            self.preview.setText(str(exc))
            QMessageBox.warning(self, "NASA CEA", str(exc))
            return
        self.referenceReady.emit(float(row["gamma"]), float(row["tc"]), float(row["molarMass"]))

    def _use_density(self):
        try:
            row = self._last_row or self.run_cea()
        except Exception as exc:
            self.preview.setText(str(exc))
            QMessageBox.warning(self, "NASA CEA", str(exc))
            return
        density = float(row.get("rhoTheo"))
        if density != density or density <= 0:  # NaN
            self.preview.setText("Theoretical density needs a density on every ingredient.")
            return
        self.densityReady.emit(density)

    def _preset_changed(self, index):
        if index <= 0:
            return
        preset = PRESETS[index - 1]
        self._rows = []
        for item in preset["ingredients"]:
            self._rows.append({
                "key": item["key"],
                "weightPercent": float(item["weightPercent"]),
                "custom": None,
            })
        self._rebuild_table()
        note = preset.get("notes") or ""
        if preset.get("surrogate"):
            note = "SDS SURROGATE — not the proprietary formula. " + note
        self.preview.setText(note)

    def _add_row(self):
        self._rows.append({"key": "AP", "weightPercent": 0.0, "custom": None})
        self._rebuild_table()

    def _remove_row(self):
        row = self.table.currentRow()
        if row < 0 and self._rows:
            row = len(self._rows) - 1
        if 0 <= row < len(self._rows):
            del self._rows[row]
            self._rebuild_table()

    def _edit_selected_custom(self):
        row = self.table.currentRow()
        if row < 0:
            self.preview.setText("Select an ingredient row to edit a custom reactant.")
            return
        self._rows[row]["key"] = CUSTOM_KEY
        self._edit_custom(row)
        self._rebuild_table()

    def _edit_custom(self, row):
        dialog = _CustomReactantDialog(self, self._rows[row].get("custom"))
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            self._rows[row]["custom"] = dialog.values()
            self._rows[row]["key"] = CUSTOM_KEY
        except CeaError as exc:
            QMessageBox.warning(self, "Custom reactant", str(exc))

    def _ingredient_changed(self, row):
        if self._loading_table or row >= len(self._rows):
            return
        combo = self.table.cellWidget(row, 0)
        key = combo.currentData()
        self._rows[row]["key"] = key
        if key == CUSTOM_KEY and not self._rows[row].get("custom"):
            self._edit_custom(row)
            self._rebuild_table()

    def _weight_changed(self, row, value):
        if self._loading_table or row >= len(self._rows):
            return
        self._rows[row]["weightPercent"] = float(value)

    def _rebuild_table(self):
        self._loading_table = True
        self.table.setRowCount(len(self._rows))
        for row, item in enumerate(self._rows):
            combo = QComboBox()
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(22)
            for key, spec in INGREDIENTS.items():
                combo.addItem(spec.label, key)
                if spec.notes:
                    combo.setItemData(combo.count() - 1, spec.notes, Qt.ItemDataRole.ToolTipRole)
            combo.addItem("Custom…", CUSTOM_KEY)
            index = combo.findData(item.get("key"))
            combo.setCurrentIndex(index if index >= 0 else 0)
            combo.currentIndexChanged.connect(lambda _i, r=row: self._ingredient_changed(r))
            spin = QDoubleSpinBox()
            spin.setRange(0.0, 100.0)
            spin.setDecimals(3)
            spin.setSuffix(" %")
            spin.setValue(float(item.get("weightPercent") or 0.0))
            spin.valueChanged.connect(lambda value, r=row: self._weight_changed(r, value))
            self.table.setCellWidget(row, 0, combo)
            self.table.setCellWidget(row, 1, spin)
        self._loading_table = False
