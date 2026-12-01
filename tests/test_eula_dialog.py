"""Zorunlu Başlangıç Yasal Uyarı / Kullanım Koşulları (EULA) Penceresi Birim Testleri."""

from __future__ import annotations

import json
import os
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication, QDialog

from core.config import AppConfig, ConfigManager
from core.gemini_models import GeminiQuotaManager
from core.portable_env import bootstrap_portable_environment
from ui.eula_dialog import EulaDialog, ensure_eula_accepted


def _ensure_qt_app() -> QApplication:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    bootstrap_portable_environment()
    return QApplication.instance() or QApplication([])


def test_eula_config_default_is_strictly_false(tmp_path: Path) -> None:
    assert AppConfig().eula_tekrar_sorma is False
    cm = ConfigManager(path=tmp_path / "ayarlar.json")
    assert cm.load().eula_tekrar_sorma is False


def test_eula_dialog_widgets_bilingual_content_and_checkbox_gating() -> None:
    app = _ensure_qt_app()
    dlg = EulaDialog()
    try:
        # Kaydırılabilir ve salt okunur metin kutusu (5 Türkçe + 5 İngilizce madde)
        assert dlg.legal_text_browser.isReadOnly() is True
        plain = dlg.legal_text_browser.toPlainText()
        for expected_phrase in (
            "Gayri-Resmi ve Bağımsız Araç Beyanı",
            "Telifli İçerik Barındırmama ve Kişisel Kullanım",
            "DRM / DMCA §1201 ve FSEK m. 72 Uyumu",
            "TMK m. 24 / KVKK",
            "EU AI Act (Madde 50)",
            "Lisans Ayrımı",
            "Unofficial & Independent Software",
            "No Copyrighted Assets & Personal Non-Commercial Use Only",
            "FSEK Art. 72",
            "EU AI Act (Article 50)",
            "License Separation",
            "CPML",
        ):
            assert expected_phrase in plain, f"Eksik yasal uyarı ifadesi: {expected_phrase}"

        # Her iki tik de varsayılan olarak işaretsiz ve Kabul butonu kilitli olmalı
        assert dlg.accept_chk.isChecked() is False
        assert dlg.dont_show_again_chk.isChecked() is False
        assert dlg.accept_btn.isEnabled() is False
        assert dlg.dont_show_again is False
        assert (
            dlg.accept_chk.text()
            == "Yukarıdaki yasal uyarıyı ve kullanım koşullarını okudum, anladım ve kabul ediyorum."
        )
        assert dlg.dont_show_again_chk.text() == "Bir daha gösterme (Tekrar sorma)"
        assert dlg.accept_btn.text() == "Kabul Et ve Devam Et"
        assert dlg.decline_btn.text() == "Reddet ve Çık"

        # Yalnızca "Bir daha gösterme" tiki kabul butonunu AÇMAMALI
        dlg.dont_show_again_chk.setChecked(True)
        app.processEvents()
        assert dlg.accept_btn.isEnabled() is False
        assert dlg.dont_show_again is False

        # Zorunlu tik işaretsizken accept() çağrısı kabul edilmemeli
        dlg.accept()
        assert dlg.result() != QDialog.DialogCode.Accepted

        # Zorunlu tik işaretlenince Kabul butonu aktif olmalı; kaldırılınca tekrar kilitlenmeli
        dlg.accept_chk.setChecked(True)
        app.processEvents()
        assert dlg.accept_btn.isEnabled() is True
        assert dlg.dont_show_again is True

        dlg.accept_chk.setChecked(False)
        app.processEvents()
        assert dlg.accept_btn.isEnabled() is False
    finally:
        dlg.close()


def test_eula_reject_close_and_escape_return_false_without_saving(
    tmp_path: Path, monkeypatch
) -> None:
    _ensure_qt_app()
    cfg_path = tmp_path / "ayarlar.json"
    cm = ConfigManager(path=cfg_path)

    # 1. "Reddet ve Çık" butonu
    def _exec_decline(self: EulaDialog) -> int:
        self.decline_btn.click()
        return self.result()

    monkeypatch.setattr(EulaDialog, "exec", _exec_decline)
    assert ensure_eula_accepted(config_mgr=cm) is False
    assert cm.load().eula_tekrar_sorma is False

    # 2. Çarpı (X) / Alt+F4 (closeEvent)
    def _exec_close_x(self: EulaDialog) -> int:
        self.accept_chk.setChecked(True)
        self.dont_show_again_chk.setChecked(True)
        self.close()
        return self.result()

    monkeypatch.setattr(EulaDialog, "exec", _exec_close_x)
    assert ensure_eula_accepted(config_mgr=cm) is False
    assert cm.load().eula_tekrar_sorma is False

    # 3. ESC tuşu
    def _exec_escape(self: EulaDialog) -> int:
        ev = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
        self.keyPressEvent(ev)
        return self.result()

    monkeypatch.setattr(EulaDialog, "exec", _exec_escape)
    assert ensure_eula_accepted(config_mgr=cm) is False
    assert cm.load().eula_tekrar_sorma is False


def test_eula_accept_once_asks_again_on_next_launch(tmp_path: Path, monkeypatch) -> None:
    _ensure_qt_app()
    cfg_path = tmp_path / "ayarlar.json"
    cm = ConfigManager(path=cfg_path)
    shown_count = 0

    def _exec_accept_once(self: EulaDialog) -> int:
        nonlocal shown_count
        shown_count += 1
        self.accept_chk.setChecked(True)
        # "Bir daha gösterme" işaretsiz bırakılıyor
        assert self.dont_show_again_chk.isChecked() is False
        self.accept_btn.click()
        return self.result()

    monkeypatch.setattr(EulaDialog, "exec", _exec_accept_once)

    assert ensure_eula_accepted(config_mgr=cm) is True
    assert shown_count == 1
    assert cm.load().eula_tekrar_sorma is False

    # İkinci açılışta tekrar sorulmalı!
    assert ensure_eula_accepted(config_mgr=cm) is True
    assert shown_count == 2
    assert cm.load().eula_tekrar_sorma is False


def test_eula_accept_dont_show_again_persists_and_survives_mainwindow_autosave(
    tmp_path: Path, monkeypatch
) -> None:
    app = _ensure_qt_app()
    cfg_path = tmp_path / "ayarlar.json"
    cm = ConfigManager(path=cfg_path)
    shown_count = 0

    def _exec_accept_forever(self: EulaDialog) -> int:
        nonlocal shown_count
        shown_count += 1
        self.accept_chk.setChecked(True)
        self.dont_show_again_chk.setChecked(True)
        self.accept_btn.click()
        return self.result()

    monkeypatch.setattr(EulaDialog, "exec", _exec_accept_forever)

    assert ensure_eula_accepted(config_mgr=cm) is True
    assert shown_count == 1
    assert cfg_path.is_file()
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert raw["eula_tekrar_sorma"] is True

    # İkinci açılışta pencere hiç açılmadan doğrudan True dönmeli!
    assert ensure_eula_accepted(config_mgr=cm) is True
    assert shown_count == 1

    # MainWindow otomatik kayıt (autosave) sırasında eula_tekrar_sorma=True korunmalı!
    from ui.main_window import MainWindow

    win = MainWindow(config_mgr=cm, quota_mgr=GeminiQuotaManager(path=tmp_path / "kota.json"))
    try:
        win._collect_config_from_ui(save=True)
        app.processEvents()
        assert cm.load().eula_tekrar_sorma is True
    finally:
        win.close()


def test_main_exits_cleanly_without_opening_mainwindow_on_eula_decline(monkeypatch) -> None:
    _ensure_qt_app()
    import main as app_main

    monkeypatch.setattr(app_main, "ensure_eula_accepted", lambda: False)
    monkeypatch.setattr(
        app_main,
        "MainWindow",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("EULA reddedildiğinde MainWindow asla oluşturulmamalı!")
        ),
    )
    # QApplication zaten mevcut olduğu için mevcut örneği döndür
    monkeypatch.setattr(app_main, "QApplication", lambda argv: QApplication.instance())

    rc = app_main.main()
    assert rc == 0
