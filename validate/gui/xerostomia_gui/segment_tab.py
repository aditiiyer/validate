"""Segment tab: run the AI models the dosimetric model's structures are derived from
(installing them first if needed). Structures are derived later, in the Model tab.
"""

import time

from PyQt5.QtWidgets import (
    QVBoxLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QFileDialog, QMessageBox,
    QCheckBox, QRadioButton, QButtonGroup, QWidget, QProgressBar, QInputDialog
)

from cerr.ai_models import model_list

from validate.gui.progress_and_logging import ManageRun, LABEL_WIDTH, buttonRow
from validate.gui.worker import InstallWorker, SegmentWorker
from validate.gui import theme
from validate.seg import model_registry
from validate.seg.structures import listReqdAISegModels
from validate import logs
from validate.gui import notify
from validate.core import analysis

STATUS_TEXT = {"installed": ("Installed", "#3ecf8e"),
               "no weights": ("Weights not installed", "#e0b35f"),
               "not installed": ("Not installed", "#e07a5f")}


class SegmentTab(ManageRun):
    """Run the AI models needed by the dosimetric model on every patient in the cohort."""
    TAB = "segment"
    RESULTS_LABEL = "Segment results"

    def __init__(self, host, parent=None):
        super().__init__(host, parent)
        self.installWorker = None
        self._modelRows = {}   # AI model name -> {"check": QCheckBox, "status": QLabel, "num": int}
        self._buildUi()

    def _buildUi(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 12, 2, 16)
        layout.setSpacing(theme.SECTION_SPACING // 2)     # half above, half below each divider

        self.modelsGroup, modelsLayout = theme.section("AI models")
        self.modelsHeading = QLabel("")
        modelsLayout.addWidget(self.modelsHeading)
        self.modelRowsLayout = QVBoxLayout()
        modelsLayout.addLayout(self.modelRowsLayout)

        self.useExistingRadio = QRadioButton("Use existing install:")
        self.installRadio = QRadioButton("Install to:")
        installGroup = QButtonGroup(self)
        installGroup.addButton(self.useExistingRadio)
        installGroup.addButton(self.installRadio)
        self.useExistingRadio.setChecked(True)
        defaultDir = model_registry.getDefaultInstallDir() or ""
        self.existingDirEdit = QLineEdit(defaultDir)
        self.installDirEdit = QLineEdit(defaultDir)
        for radio, edit in ((self.useExistingRadio, self.existingDirEdit), (self.installRadio, self.installDirEdit)):
            row = QHBoxLayout()
            radio.setMinimumWidth(LABEL_WIDTH)
            browseBtn = QPushButton("Browse...")
            browseBtn.clicked.connect(lambda _, e=edit: self._browseDir(e))
            row.addWidget(radio)
            row.addWidget(edit)
            row.addWidget(browseBtn)
            if radio is self.installRadio:
                self.installBtn = QPushButton("Install")
                self.installBtn.clicked.connect(self._install)
                row.addWidget(self.installBtn)
            modelsLayout.addLayout(row)
            edit.editingFinished.connect(self._refreshStatus)
        self.useExistingRadio.toggled.connect(self._refreshStatus)

        # Not saved to analysis.yaml: the link is private to the site
        urlRow = QHBoxLayout()
        urlLabel = QLabel("Weights URL:")
        urlLabel.setMinimumWidth(LABEL_WIDTH)
        self.weightsUrlEdit = QLineEdit()
        self.weightsUrlEdit.setPlaceholderText("Optional. Enter model download link.")
        self.weightsUrlEdit.setToolTip("Weights download link, as received from the model maintainers.\n"
                                       "Leave empty to use the model's default source.")
        urlRow.addWidget(urlLabel)
        urlRow.addWidget(self.weightsUrlEdit)
        modelsLayout.addLayout(urlRow)
        self.installRadio.toggled.connect(urlLabel.setEnabled)
        self.installRadio.toggled.connect(self.weightsUrlEdit.setEnabled)
        urlLabel.setEnabled(False)
        self.weightsUrlEdit.setEnabled(False)

        # Shown while installing; pyCERR's installer doesn't report how far along it is
        self.installProgress = QProgressBar()
        self.installProgress.setRange(0, 0)
        self.installProgress.setFormat("Installing...")
        self.installProgress.setVisible(False)
        modelsLayout.addWidget(self.installProgress)

        deviceRow = QHBoxLayout()
        deviceLabel = QLabel("Device:")
        deviceLabel.setMinimumWidth(LABEL_WIDTH)
        self.gpuRadio = QRadioButton("GPU")
        self.cpuRadio = QRadioButton("CPU")
        deviceGroup = QButtonGroup(self)
        deviceGroup.addButton(self.gpuRadio)
        deviceGroup.addButton(self.cpuRadio)
        self.gpuRadio.setChecked(True)
        deviceRow.addWidget(deviceLabel)
        deviceRow.addWidget(self.gpuRadio)
        deviceRow.addWidget(self.cpuRadio)
        deviceRow.addStretch()
        layout.addWidget(self.modelsGroup)

        # Optional email when the run ends (sent with this machine's sendmail; the address isn't saved)
        self.notifyBtn = QPushButton("Notify when done")
        self.notifyBtn.setObjectName("notifyButton")      # teal outline (theme.py)
        deviceRow.addWidget(self.notifyBtn)                # after the stretch, so it sits on the right
        self.notifyBtn.setToolTip("Email the run's status, run time and where to find its files "
                                  "(no patient data), using this machine's mail system (sendmail).")
        self.notifyBtn.clicked.connect(self._chooseNotifyAddress)
        self._notifyChosen = None        # address entered with Notify when done
        self._notifyAddress = None       # the address for the run in progress

        runGroup, runLayout = theme.section("Run")
        runLayout.addLayout(deviceRow)
        runLayout.addLayout(buttonRow(self._buildRunButtons()))
        self._addProgress(runLayout)
        layout.addWidget(theme.divider())
        layout.addWidget(runGroup)

        reviewGroup, reviewLayout = theme.section("Logs")
        viewOutputsBtn = QPushButton("View outputs")
        viewOutputsBtn.clicked.connect(self._openOutputFolder)
        reviewLayout.addLayout(buttonRow(self._buildLogButtons() + [viewOutputsBtn]))
        layout.addWidget(theme.divider())
        layout.addWidget(reviewGroup)

        nextGroup, nextLayout = theme.section("Finish")
        summaryBtn = QPushButton("Generate summary")
        summaryBtn.setToolTip("Write segment_summary.csv: one row per patient, AI model, output file and label.")
        summaryBtn.clicked.connect(self._generateSummary)
        nextBtn = QPushButton("Next")
        nextBtn.setToolTip("Go to the Model tab.")
        nextBtn.clicked.connect(lambda: self.host.goToTab("model"))
        theme.markPrimary(nextBtn)
        nextRow = buttonRow([summaryBtn])
        nextRow.addWidget(nextBtn)      # after the stretch, so Next sits on the right
        nextLayout.addLayout(nextRow)
        layout.addWidget(theme.divider())
        layout.addWidget(nextGroup)
        layout.addStretch()

    # Settings

    def setModel(self, modelFile, aiModels=None):
        """List the AI models the dosimetric model's structures are derived from,
        plus any others in the settings. aiModels: the ticked ones (all if None)."""
        for row in self._modelRows.values():
            row["widget"].deleteLater()
        self._modelRows = {}
        try:
            names = listReqdAISegModels(modelFile) if modelFile else []
        except Exception:
            names = []
        names += [name for name in (aiModels or []) if name not in names]

        modelName = self.host.modelName()
        if names:
            self.modelsHeading.setText(f"AI models for {modelName}:")
        else:
            self.modelsHeading.setText(f"{modelName} needs no AI models. Go to the Model tab.")
        for name in names:
            widget = QWidget()
            rowLayout = QHBoxLayout(widget)
            rowLayout.setContentsMargins(0, 0, 0, 0)
            check = QCheckBox(name)
            check.setChecked(aiModels is None or name in aiModels)
            check.toggled.connect(self._refreshStatus)
            status = QLabel("")
            rowLayout.addWidget(check)
            rowLayout.addWidget(status)
            rowLayout.addStretch()
            self.modelRowsLayout.addWidget(widget)
            try:
                num = model_list.resolveModel(name)[0]
            except ValueError:
                num = None
            self._modelRows[name] = {"widget": widget, "check": check, "status": status, "num": num}
        self._refreshStatus()

    def resetSettings(self):
        """Back to the defaults for a new analysis; the install folder is kept."""
        self.gpuRadio.setChecked(True)

    def loadSettings(self, settings):
        compute = settings.get("compute") or {}
        (self.gpuRadio if compute.get("device") == "gpu" else self.cpuRadio).setChecked(True)
        installDir = (settings.get("segment") or {}).get("install_dir")
        if installDir:
            self.existingDirEdit.setText(installDir)
            self.useExistingRadio.setChecked(True)

    def settingsPart(self):
        """This tab's part of analysis.yaml: compute.device and segment."""
        tickedModels = self._tickedModels()
        installDir = self._selectedInstallDir()
        return {"compute": {"device": "gpu" if self.gpuRadio.isChecked() else "cpu"},
                "segment": {"ai_models": tickedModels,
                            "install_dir": installDir or None}}

    def _tickedModels(self):
        return [name for name, row in self._modelRows.items() if row["check"].isChecked()]

    def _selectedInstallDir(self):
        edit = self.existingDirEdit if self.useExistingRadio.isChecked() else self.installDirEdit
        return edit.text().strip()

    def _browseDir(self, edit):
        path = QFileDialog.getExistingDirectory(self, "Select AI model install folder", edit.text())
        if path:
            edit.setText(path)
            self._refreshStatus()

    # Install

    def _statuses(self, installDir):
        """{AI model name: install status in installDir}."""
        statuses = {}
        for name, row in self._modelRows.items():
            try:
                statuses[name] = model_registry.installStatus(row["num"], installDir) if row["num"] else "not installed"
            except ValueError:
                statuses[name] = "not installed"
        return statuses

    def _refreshStatus(self, *args):
        installDir = self._selectedInstallDir()
        for name, status in self._statuses(installDir).items():
            text, color = STATUS_TEXT[status]
            self._modelRows[name]["status"].setText(f"<span style='color:{color};'>●</span> {text}")
        ticked = self._tickedModels()
        self.installBtn.setEnabled(self.installRadio.isChecked() and bool(ticked))

    def _install(self):
        if not self.host.checkIdle():      # one run or install at a time
            return
        installDir = self.installDirEdit.text().strip()
        ticked = self._tickedModels()
        if not installDir or not ticked:
            QMessageBox.warning(self, "Install", "Choose the folder to install into and the AI models to install.")
            return
        statuses = self._statuses(installDir)
        names = [name for name in ticked if statuses[name] != "installed"]
        reinstall = not names
        if reinstall:
            answer = QMessageBox.question(
                self, "Install", f"Already installed in {installDir}:\n" + "\n".join(ticked) + "\n\nRe-install?",
                QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel)
            if answer != QMessageBox.Yes:
                self.existingDirEdit.setText(installDir)
                self.useExistingRadio.setChecked(True)
                self._refreshStatus()
                return
            names = ticked
        weightsUrl = self.weightsUrlEdit.text().strip()
        if weightsUrl and len(names) > 1:
            QMessageBox.warning(self, "Install", "A weights URL applies to one AI model. "
                                "Tick only the model the link is for.")
            return
        nums = [self._modelRows[name]["num"] for name in names]
        self.installBtn.setEnabled(False)
        self.runBtn.setEnabled(False)
        self.progressBar.setVisible(False)      # the install has its own progress bar
        self.stageLabel.setText("Starting install...")
        self.stageLabel.setVisible(True)
        self.installProgress.setVisible(True)
        self.installWorker = InstallWorker(nums, installDir, force=reinstall,
                                           installOptions={"weightsUrl": weightsUrl} if weightsUrl else None)
        self.installWorker.stage.connect(self.stageLabel.setText)
        self.installWorker.finishedOk.connect(lambda results: self._onInstallFinished(results, installDir))
        self.installWorker.failed.connect(self._onInstallFailed)
        self.installWorker.start()

    def _onInstallFinished(self, results, installDir):
        self.installProgress.setVisible(False)
        self.runBtn.setEnabled(True)
        if self.installWorker.aborted:
            self._onInstallAborted()
            return
        failed = [(num, msg) for num, ok, msg in results if not ok]
        if failed:
            self.stageLabel.setText("Install failed.")
            self._refreshStatus()
            QMessageBox.critical(self, "Install failed",
                                 "\n".join(f"Model {num}: {msg}" for num, msg in failed))
            return
        self.stageLabel.setText("Installed.")
        self.existingDirEdit.setText(installDir)
        self.useExistingRadio.setChecked(True)
        self._refreshStatus()

    def _onInstallFailed(self, message):
        self.installProgress.setVisible(False)
        self.runBtn.setEnabled(True)
        if self.installWorker.aborted:
            self._onInstallAborted()
            return
        self.stageLabel.setText("Install failed.")
        self._refreshStatus()
        QMessageBox.critical(self, "Install failed", message)

    def _onInstallAborted(self):
        """No pop-up after an abort: the window is closing."""
        self.stageLabel.setText("Install aborted.")
        self._refreshStatus()

    # Run

    def _makeWorker(self, analysisDir):
        ticked = self._tickedModels()
        if not ticked:
            QMessageBox.warning(self, "Segment", "No AI models to run.")
            return None
        installDir = self._selectedInstallDir()
        notInstalled = [name for name, status in self._statuses(installDir).items()
                        if name in ticked and status != "installed"]
        if notInstalled:
            QMessageBox.warning(self, "Segment", f"Not installed in {installDir or '(no folder)'}: "
                                                 f"{', '.join(notInstalled)}. Install them first.")
            return None
        if not self._checkNotify():
            return None
        overwrite = self._askOverwrite(analysisDir, ticked)
        if overwrite is None:
            return None
        return SegmentWorker(analysisDir, overwrite=overwrite)

    # Email when done

    def _chooseNotifyAddress(self):
        """Notify when done: ask for the email address (OK sets it; Cancel or an empty
        address turns the email off)."""
        if notify.findSendmail() is None:
            QMessageBox.warning(self, "Notify when done",
                                "This machine has no mail system (sendmail), so no email can be sent.")
            return
        address, ok = QInputDialog.getText(self, "Notify when done",
                                           "Email the run's status when it finishes, to:",
                                           QLineEdit.Normal, self._notifyChosen or "")
        while ok and address.strip() and not notify.isValidAddress(address.strip()):
            address, ok = QInputDialog.getText(self, "Notify when done",
                                               "Enter one email address, e.g. name@example.org:",
                                               QLineEdit.Normal, address)
        if not ok:
            return
        self._notifyChosen = address.strip() or None
        self.notifyBtn.setText(f"Notify: {self._notifyChosen}" if self._notifyChosen else "Notify when done")

    def _checkNotify(self):
        """Before a run: keep the Notify when done address for this run, after checking
        this machine can still send mail. Returns False to cancel the run."""
        self._notifyAddress = None
        if not self._notifyChosen:
            return True
        if notify.findSendmail() is None:
            QMessageBox.warning(self, "Notify when done",
                                "This machine has no mail system (sendmail), so no email can be sent.")
            return False
        self._notifyAddress = self._notifyChosen
        return True

    def _onFinished(self, results, errorLogPath):
        super()._onFinished(results, errorLogPath)
        failedPatients = sum(any(str(r).startswith("error") for r in models.values())
                             for models in (results or {}).values())
        reasons = []
        if self.worker is not None and self.worker.aborted:
            reasons.append("aborted")
        elif self.worker is not None and self.worker._stopRequested:
            reasons.append(f"stopped after {self._done} of {self._total} patients")
        if failedPatients:
            reasons.append(f"{failedPatients} of {self._total} patients failed")
        self._sendNotification(not reasons, "; ".join(reasons) or None, errorLogPath)

    def _onFailed(self, message, errorLogPath):
        aborted = self.worker is not None and self.worker.aborted
        if self._notifyAddress:
            # Send before the failure pop-up, which waits for the user
            reason = "aborted" if aborted else "run failed: " + (message.strip().splitlines() or [""])[0][:200]
            self._sendNotification(False, reason, errorLogPath, beforeOutcome=True)
        super()._onFailed(message, errorLogPath)

    def _sendNotification(self, succeeded, reason, errorLogPath, beforeOutcome=False):
        """Email the run's outcome, if asked for, and note on the progress bar whether it was sent."""
        address, self._notifyAddress = self._notifyAddress, None
        if not address:
            return
        analysisDir = self.host.analysisDir()
        message = notify.runEmail(address, "Segment", succeeded, reason, time.monotonic() - self._runStarted,
                                  analysisDir, analysis.FILE_NAME, errorLogPath)
        try:
            notify.sendEmail(message)
            note = f"email sent to {address}"
        except RuntimeError as exc:
            note = "email not sent"
            if not (self.worker is not None and self.worker.aborted):    # the window may be closing
                QMessageBox.warning(self, "Email not sent", str(exc))
        if not beforeOutcome:
            self.progressBar.setFormat(f"{self.progressBar.format()}  ·  {note}")

    def _askOverwrite(self, analysisDir, aiModels):
        """If any patient already has outputs for aiModels, ask whether to keep
        them or run again. Returns the overwrite flag, or None if cancelled."""
        taskLog = self.host.taskLog()
        patients = self.host.patients()
        done = sum(1 for patientId in patients
                   if any(logs.isSegmented(analysisDir, taskLog, patientId, name) for name in aiModels))
        if not done:
            return False
        box = QMessageBox(self)
        box.setWindowTitle("Already segmented")
        box.setText(f"{done} of {len(patients)} patients already have outputs for "
                    f"{', '.join(aiModels)}.")
        continueBtn = box.addButton("Continue (use existing)", QMessageBox.AcceptRole)
        rerunBtn = box.addButton("Re-run and overwrite", QMessageBox.DestructiveRole)
        box.addButton(QMessageBox.Cancel)
        box.exec_()
        clicked = box.clickedButton()
        if clicked not in (continueBtn, rerunBtn):
            return None
        return clicked is rerunBtn

    def _openOutputFolder(self):
        analysisDir = self.host.analysisDir()
        if not analysisDir:
            QMessageBox.information(self, "Output folder", "Choose an analysis folder first.")
            return
        self._openPath(analysisDir)

    def _generateSummary(self):
        analysisDir = self.host.analysisDir()
        try:
            path = logs.generateSummary(analysisDir) if analysisDir else None
        except (FileNotFoundError, ValueError) as exc:
            QMessageBox.information(self, "Generate summary", str(exc))
            return
        if path is None:
            QMessageBox.information(self, "Generate summary", "Choose an analysis folder first.")
            return
        self._openPath(path)
