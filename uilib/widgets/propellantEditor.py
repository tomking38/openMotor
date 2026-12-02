from PyQt6.QtWidgets import QHBoxLayout, QLabel, QMessageBox, QPushButton, QWidget

import motorlib.units
from motorlib.cea import availability_message, cea_available
from motorlib.propellant import Propellant
from motorlib.temperatureEffects import pressure_exponent_sensitivity

from .ceaPropellantEditor import CeaPropellantPanel
from .collectionEditor import CollectionEditor
from .propellantPreviewWidget import PropellantPreviewWidget

class PropellantEditor(CollectionEditor):
    """Original propellant fields, plus a NASA CEA formulation mode.

    Manual mode is the historical editor (density, burn-rate tabs, k, T, M).
    CEA mode adds the formulation table. Burn rate stays empirical in both modes.
    """

    def __init__(self, parent):
        super().__init__(parent, False)
        self._cea_mode = False
        self._suspend_cea = False

        bar = QWidget(self)
        bar_layout = QHBoxLayout(bar)
        bar_layout.setContentsMargins(0, 0, 0, 4)
        bar_layout.addWidget(QLabel("Propellant editor:"))
        self.useCeaButton = QPushButton("Use NASA CEA")
        self.useCeaButton.setObjectName("useNasaCeaButton")
        self.useCeaButton.setCheckable(True)
        self.manualButton = QPushButton("Revert to Original (Manual) Editor")
        self.manualButton.setObjectName("manualEditorButton")
        self.manualButton.setCheckable(True)
        self.manualButton.setChecked(True)
        self.useCeaButton.clicked.connect(lambda: self.setCeaMode(True))
        self.manualButton.clicked.connect(lambda: self.setCeaMode(False))
        bar_layout.addWidget(self.useCeaButton)
        bar_layout.addWidget(self.manualButton)
        bar_layout.addStretch(1)

        self.ceaPanel = CeaPropellantPanel(self)
        self.ceaPanel.hide()
        self.ceaPanel.referenceReady.connect(self._write_reference_thermo)
        self.ceaPanel.densityReady.connect(self._write_theoretical_density)
        self.fallbackNote = QLabel(
            "While Use NASA CEA is on, a simulation reads γ, Tc, M, and c* from the CEA "
            "pressure table. The tabs below keep burn rate (a, n) and the manual fallback "
            "used when CEA is off or the motor's Enable NASA CEA box is unchecked."
        )
        self.fallbackNote.setWordWrap(True)
        self.fallbackNote.hide()

        self.layout().insertWidget(0, bar)
        self.bodyLayout.insertWidget(0, self.ceaPanel)
        self.bodyLayout.insertWidget(1, self.fallbackNote)

        self.piKLabel = QLabel("π_K = σ_p / (1 − n)")
        self.piKLabel.setObjectName("piKLabel")
        self.piKLabel.setWordWrap(True)
        self.stats.addWidget(self.piKLabel)

        self.propellantPreview = PropellantPreviewWidget()
        self.propellantPreview.hide()
        self.stats.addWidget(self.propellantPreview)

    def setCeaMode(self, enabled):
        """Switch between the CEA formulation editor and the original manual fields."""
        if enabled and not cea_available():
            QMessageBox.information(self, "NASA CEA", availability_message())
            enabled = False
        self._cea_mode = bool(enabled)
        self.useCeaButton.setChecked(self._cea_mode)
        self.manualButton.setChecked(not self._cea_mode)
        self.ceaPanel.setVisible(self._cea_mode)
        self.fallbackNote.setVisible(self._cea_mode)
        if not self._suspend_cea and self.propertyEditors:
            self.propertyUpdate()

    def cleanup(self):
        self.propellantPreview.hide()
        self.ceaPanel.hide()
        self.fallbackNote.hide()
        self._cea_mode = False
        super().cleanup()

    def setPreferences(self, pref):
        super().setPreferences(pref)
        self.propellantPreview.setPreferences(self.preferences)

    def propertyUpdate(self):
        self._updatePiK()
        previewProp = Propellant(self.getProperties())
        self.propellantPreview.loadPropellant(previewProp)

    def _updatePiK(self):
        sigma_editor = self.propertyEditors.get("sigmaP")
        tab_editor = self.propertyEditors.get("tabs")
        if sigma_editor is None or tab_editor is None:
            self.piKLabel.setText("π_K = σ_p / (1 − n)")
            return
        tabs = tab_editor.getValue() or []
        exponent = tabs[0]["n"] if tabs else 0.0
        sensitivity = pressure_exponent_sensitivity(sigma_editor.getValue(), exponent)
        if sensitivity is None:
            self.piKLabel.setText("π_K = σ_p / (1 − n) is undefined for n ≥ 1")
            return
        self.piKLabel.setText("π_K = σ_p / (1 − n) = {:.6g} 1/K".format(sensitivity))

    def loadProperties(self, obj):
        self._suspend_cea = True
        self._cea_mode = False
        super().loadProperties(obj)
        self.ceaPanel.load_block(getattr(obj, "cea", None))
        self._suspend_cea = False
        block = getattr(obj, "cea", None)
        self.setCeaMode(bool(isinstance(block, dict) and block.get("useCea")))
        self.propellantPreview.show()

    def getProperties(self):
        res = super().getProperties()
        if self._suspend_cea:
            return res
        block = self.ceaPanel.to_block(self._cea_mode)
        if block is not None:
            res["cea"] = block
        return res

    def _write_reference_thermo(self, gamma, temperature, molar_mass):
        tabs = self.propertyEditors.get("tabs")
        if tabs is None:
            return
        for tab_editor in tabs.editor.tabs:
            self._set_editor_si(tab_editor.propertyEditors["k"], gamma)
            self._set_editor_si(tab_editor.propertyEditors["t"], temperature)
            self._set_editor_si(tab_editor.propertyEditors["m"], molar_mass)

    def _write_theoretical_density(self, density):
        editor = self.propertyEditors.get("density")
        if editor is not None:
            self._set_editor_si(editor, density)

    @staticmethod
    def _set_editor_si(prop_editor, si_value):
        displayed = motorlib.units.convert(si_value, prop_editor.prop.unit, prop_editor.dispUnit)
        prop_editor.editor.setValue(displayed)
