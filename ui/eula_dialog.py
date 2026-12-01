"""SesAI Dublaj Stüdyosu — Zorunlu Başlangıç Yasal Uyarı ve Kullanım Koşulları (EULA) Penceresi.

Uygulama ana penceresi açılmadan önce kullanıcıya 5 maddelik Türkçe + 5 maddelik
İngilizce yasal uyarıyı sunar:
- "Kabul Et ve Devam Et" butonu zorunlu onay kutusu işaretlenmeden tıklanamaz.
- "Reddet ve Çık", çarpı (X), ESC veya Alt+F4 ile kapatıldığında ana pencere
  hiç açılmadan uygulama temiz şekilde sonlanır.
- Yalnızca zorunlu tik işaretlenirse uygulama açılır, ancak bir sonraki açılışta
  tekrar sorulur.
- "Bir daha gösterme (Tekrar sorma)" kutusu da işaretlenirse `./_veri/ayarlar.json`
  içine `eula_tekrar_sorma: true` kaydedilir.
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QCloseEvent, QKeyEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from core.config import ConfigManager

EULA_DISCLAIMER_HTML = """
<div style="font-family: 'Segoe UI', Arial, sans-serif; color: #E2E8F0; line-height: 1.55; font-size: 13px;">
  <h2 style="color: #FBBF24; margin-top: 2px; margin-bottom: 10px;">⚠️ Yasal Uyarı ve Kullanım Koşulları (Türkçe)</h2>
  <ol style="padding-left: 20px; margin-top: 0;">
    <li style="margin-bottom: 10px;">
      <b>Gayri-Resmi ve Bağımsız Araç Beyanı:</b> <b>SesAI Dublaj Stüdyosu</b> tamamen bağımsız, topluluk odaklı ve gayri-resmi bir yazılım aracıdır.
      IO Interactive, HITMAN, Audiokinetic Wwise, Epic Games, Google, ElevenLabs veya adı geçen diğer hiçbir şirket, oyun ya da marka ile resmi bir bağı,
      ortaklığı veya onayı yoktur. Tüm ticari markalar, oyun adları ve logolar ilgili hak sahiplerinin mülkiyetindedir.
    </li>
    <li style="margin-bottom: 10px;">
      <b>Telifli İçerik Barındırmama ve Kişisel Kullanım:</b> Bu depo <b>hiçbir telifli oyun varlığı, oyun içi ses veya diyalog dosyası, oyun arşivi
      (<code>.rpkg</code>, <code>.wwes</code>, <code>.wem</code>, <code>.wav</code>), yapay zekâ model ağırlığı (<code>.pt</code>, <code>.safetensors</code>,
      <code>.bin</code>) veya harici üçüncü parti ikili araç (<code>.exe</code>, <code>.dll</code>) barındırmaz</b>. Yazılım yalnızca kullanıcının
      <b>yasal olarak sahip olduğu</b> oyunlarda, <b>ticari olmayan kişisel kullanım</b>, erişilebilirlik ve araştırma amacıyla kullanılmak üzere tasarlanmıştır.
    </li>
    <li style="margin-bottom: 10px;">
      <b>DRM / DMCA §1201 ve FSEK m. 72 Uyumu:</b> Bu yazılım hiçbir Dijital Hak Yönetimi (DRM), şifreleme, kopya koruma, lisans doğrulama veya
      çevrimiçi anti-cheat sistemini kırmaz, devre dışı bırakmaz veya aşmaz. Yalnızca kullanıcının kendi cihazındaki erişilebilir ses/arşiv dosyaları üzerinde
      yerel ve geri alınabilir işlem yapmak üzere çalışır; çevrimiçi/çok oyunculu oyunların kullanım koşullarına uymak tamamen kullanıcının sorumluluğundadır.
    </li>
    <li style="margin-bottom: 10px;">
      <b>Ses Klonlama, Kişilik Hakları (TMK m. 24 / KVKK) ve EU AI Act (Madde 50) Uyumu:</b> Bir gerçek kişinin veya seslendirme sanatçısının açık rızası
      olmaksızın sesini klonlamak, taklit etmek, kamuya yaymak ya da yanıltıcı, hak ihlaline yol açan veya zararlı içerik üretmek hukuka aykırı olabilir ve
      doğabilecek tüm hukuki/cezai sorumluluk münhasıran kullanıcıya aittir. Bu araçla üretilen sentetik seslerin kamuya açık olarak paylaşılması halinde,
      içeriğin yapay zekâ tarafından üretildiği açık ve anlaşılır şekilde belirtilmelidir (EU AI Act Madde 50 şeffaflık yükümlülüğü kapsamında).
    </li>
    <li style="margin-bottom: 12px;">
      <b>Lisans Ayrımı:</b> Bu depoda yer alan kaynak kodları <b>MIT Lisansı</b> kapsamındadır. Ancak kullanıcı tarafından haricen indirilen yapay zekâ
      modelleri (örneğin <b>Coqui XTTS v2 — CPML ticari olmayan lisans</b>, <b>VoxCPM2</b>, <b>Chatterbox Multilingual</b>, <b>Seed-VC</b>,
      <b>faster-whisper</b>, <b>HTDemucs</b>) ve üçüncü parti araçlar (<b>FFmpeg</b>, <b>RPKG-Tool</b>, <b>vgmstream</b>, <b>ww2ogg</b>, <b>wav2wem</b> vb.)
      kendi ayrı lisans ve kullanım şartlarına tabidir.
    </li>
  </ol>

  <hr style="border: none; border-top: 1px solid #2A3548; margin: 14px 0;" />

  <h2 style="color: #60A5FA; margin-top: 4px; margin-bottom: 10px;">⚖️ English Legal Disclaimer</h2>
  <ol style="padding-left: 20px; margin-top: 0;">
    <li style="margin-bottom: 10px;">
      <b>Unofficial &amp; Independent Software:</b> <b>SesAI Dublaj Stüdyosu</b> is an independent, unofficial open-source tool. It is not affiliated with,
      endorsed by, sponsored by, or officially connected to IO Interactive, HITMAN, Audiokinetic Wwise, Epic Games, Google, ElevenLabs, or any other mentioned
      game publisher or vendor. All trademarks, game titles, and product names remain the property of their respective owners.
    </li>
    <li style="margin-bottom: 10px;">
      <b>No Copyrighted Assets &amp; Personal Non-Commercial Use Only:</b> This repository does <b>not</b> host, distribute, or bundle any copyrighted game
      assets, dialogue scripts, audio files, game archives (<code>.rpkg</code>, <code>.wwes</code>, <code>.wem</code>, <code>.wav</code>), AI model weights
      (<code>.pt</code>, <code>.safetensors</code>, <code>.bin</code>), or external third-party executables/libraries (<code>.exe</code>, <code>.dll</code>).
      The software is intended strictly for <b>non-commercial personal use</b>, accessibility, and experimentation on games legally owned by the user.
    </li>
    <li style="margin-bottom: 10px;">
      <b>DRM / DMCA §1201 &amp; Turkish Copyright Law (FSEK Art. 72) Compliance:</b> This software does <b>not</b> crack, bypass, defeat, or circumvent any
      Digital Rights Management (DRM), encryption, copy-protection, license-check, or online anti-cheat system. Users are solely responsible for complying with
      the EULA and Terms of Service of any game or online service they interact with.
    </li>
    <li style="margin-bottom: 10px;">
      <b>Voice Cloning, Personality Rights (Turkish Civil Code / TMK Art. 24 &amp; KVKK) &amp; EU AI Act (Article 50) Compliance:</b> Cloning or distributing
      the voice of any real individual or voice actor without explicit consent, or using synthetic audio for impersonation, deception, or unlawful purposes, is
      strictly the user's sole legal responsibility. Whenever synthetic speech generated with this tool is shared publicly, users must clearly disclose that the
      audio is AI-generated in accordance with applicable transparency obligations (including EU AI Act Article 50).
    </li>
    <li style="margin-bottom: 6px;">
      <b>License Separation:</b> The original source code in this repository is licensed under the <b>MIT License</b>. Externally downloaded AI models (such as
      <b>Coqui XTTS v2 under the non-commercial CPML</b>, <b>VoxCPM2</b>, <b>Chatterbox Multilingual</b>, <b>Seed-VC</b>, <b>faster-whisper</b>,
      <b>HTDemucs</b>) and third-party utilities (<b>FFmpeg</b>, <b>RPKG-Tool</b>, <b>vgmstream</b>, <b>ww2ogg</b>, <b>wav2wem</b>, etc.) are governed
      exclusively by their own respective licenses and terms.
    </li>
  </ol>
</div>
"""


class EulaDialog(QDialog):
    """Uygulama açılışından önce gösterilen koyu temalı zorunlu Yasal Uyarı (EULA) penceresi."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("SesAI Dublaj Stüdyosu — Yasal Uyarı ve Kullanım Koşulları (EULA)")
        self.setModal(True)
        self.resize(780, 640)
        self.setMinimumSize(640, 520)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        # Üst başlık
        title_lbl = QLabel("⚖️ Yasal Uyarı ve Kullanım Koşulları (EULA)")
        title_lbl.setObjectName("AppTitle")
        sub_lbl = QLabel(
            "Devam etmeden önce lütfen aşağıdaki Türkçe ve İngilizce yasal uyarı metnini okuyup onaylayın."
        )
        sub_lbl.setObjectName("AppSubtitle")
        sub_lbl.setWordWrap(True)
        root.addWidget(title_lbl)
        root.addWidget(sub_lbl)

        # Kaydırılabilir, salt okunur metin alanı
        text_card = QFrame()
        text_card.setObjectName("Card")
        tc_lay = QVBoxLayout(text_card)
        tc_lay.setContentsMargins(8, 8, 8, 8)

        self.legal_text_browser = QTextBrowser()
        self.legal_text_browser.setReadOnly(True)
        self.legal_text_browser.setOpenExternalLinks(False)
        self.legal_text_browser.setStyleSheet(
            "QTextBrowser {"
            "  background-color: #10151E;"
            "  color: #E2E8F0;"
            "  border: 1px solid #242F42;"
            "  border-radius: 6px;"
            "  padding: 10px;"
            "}"
        )
        self.legal_text_browser.setHtml(EULA_DISCLAIMER_HTML)
        tc_lay.addWidget(self.legal_text_browser)
        root.addWidget(text_card, 1)

        # Onay kutuları (her ikisi de varsayılan olarak işaretsiz)
        checks_card = QFrame()
        checks_card.setObjectName("PreviewBar")
        chk_lay = QVBoxLayout(checks_card)
        chk_lay.setContentsMargins(12, 10, 12, 10)
        chk_lay.setSpacing(8)

        self.accept_chk = QCheckBox(
            "Yukarıdaki yasal uyarıyı ve kullanım koşullarını okudum, anladım ve kabul ediyorum."
        )
        self.accept_chk.setChecked(False)
        self.accept_chk.setStyleSheet("font-weight: 600; color: #F1F5F9;")

        self.dont_show_again_chk = QCheckBox("Bir daha gösterme (Tekrar sorma)")
        self.dont_show_again_chk.setChecked(False)
        self.dont_show_again_chk.setStyleSheet("color: #94A3B8;")

        chk_lay.addWidget(self.accept_chk)
        chk_lay.addWidget(self.dont_show_again_chk)
        root.addWidget(checks_card)

        # Alt butonlar
        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        btn_row.addStretch()

        self.decline_btn = QPushButton("Reddet ve Çık")
        self.decline_btn.setObjectName("DangerBtn")
        self.decline_btn.setAutoDefault(False)
        self.decline_btn.setDefault(False)
        self.decline_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.decline_btn.clicked.connect(self.reject)

        self.accept_btn = QPushButton("Kabul Et ve Devam Et")
        self.accept_btn.setObjectName("PrimaryBtn")
        self.accept_btn.setAutoDefault(False)
        self.accept_btn.setDefault(False)
        self.accept_btn.setEnabled(False)
        self.accept_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.accept_btn.clicked.connect(self.accept)

        self.accept_chk.toggled.connect(self.accept_btn.setEnabled)

        btn_row.addWidget(self.decline_btn)
        btn_row.addWidget(self.accept_btn)
        root.addLayout(btn_row)

    @property
    def dont_show_again(self) -> bool:
        """Zorunlu kabul ve isteğe bağlı 'Bir daha gösterme' birlikte işaretliyse True döner."""
        return bool(self.accept_chk.isChecked() and self.dont_show_again_chk.isChecked())

    def accept(self) -> None:
        """Zorunlu onay kutusu işaretlenmeden kabul edilmesini kesin olarak engeller."""
        if not self.accept_chk.isChecked():
            return
        super().accept()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.reject()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event: QCloseEvent) -> None:
        # Çarpı (X) veya Alt+F4 ile kapatılınca reddedilmiş sayılır
        self.setResult(QDialog.DialogCode.Rejected)
        event.accept()


def ensure_eula_accepted(
    config_mgr: Optional[ConfigManager] = None,
    parent: Optional[QWidget] = None,
) -> bool:
    """Ana pencere açılmadan önce EULA onayını denetler.

    - `./_veri/ayarlar.json` içinde `eula_tekrar_sorma: true` varsa pencereyi açmadan `True` döner.
    - Aksi halde `EulaDialog` gösterilir:
      * Reddet / X / ESC / Alt+F4 -> `False` döner (uygulama ana pencereyi açmadan kapanır).
      * Yalnızca zorunlu tik -> `True` döner, `eula_tekrar_sorma` `False` kalır (sonraki açılışta tekrar sorar).
      * Zorunlu tik + 'Bir daha gösterme' -> `eula_tekrar_sorma: true` kaydedilir ve `True` döner.
    """
    cm = config_mgr or ConfigManager()
    cfg = cm.load()
    if bool(cfg.eula_tekrar_sorma):
        return True

    dlg = EulaDialog(parent=parent)
    result = dlg.exec()
    if result != QDialog.DialogCode.Accepted or not dlg.accept_chk.isChecked():
        return False

    if dlg.dont_show_again:
        cfg.eula_tekrar_sorma = True
        cm.save(cfg)
    return True
