
import cv2
import os
from PyQt5.QtCore import QThread, pyqtSignal, Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import QMessageBox
from model import VideoProcessor

class Controller:
    def __init__(self, view):
        self.view = view
        self.model = VideoProcessor()
        self.original_video_path = None
        self.connect_signals()
        self.loss_data = []
        self.psnr_data = []

    def connect_signals(self):
        self.view.load_video_btn.clicked.connect(self.load_original_video)
        self.view.encrypt_btn.clicked.connect(self.encrypt_video)
        self.view.decrypt_btn.clicked.connect(self.decrypt_video)
        self.view.new_training_btn.clicked.connect(self.new_training)

    def _show_message(self, title, message):
        QMessageBox.information(self.view, title, message)

    def _show_error(self, message):
        QMessageBox.critical(self.view, "Erreur", message)

    def load_original_video(self):
        path = self.view.open_file_dialog("Ouvrir la Vidéo Originale", "Fichiers Vidéo (*.mp4 *.avi)")
        if path:
            self.original_video_path = path
            self.view.status_label.setText(f"Chargé : {os.path.basename(path)}")
            self._preview_first_frame(self.original_video_path, self.view.original_video_label)

    def encrypt_video(self):
        if not self.original_video_path:
            self._show_error("Veuillez d'abord charger une vidéo originale.")
            return

        encrypted_path = self.view.save_file_dialog("Enregistrer la Vidéo Chiffrée Sous...", "Fichiers Vidéo MP4 (*.mp4)")
        if not encrypted_path: return
        key_path = encrypted_path + ".key"

        self.processing_thread = ProcessingThread(self.model, 'encrypt', self.original_video_path, encrypted_path, key_path)
        self.setup_thread_connections()
        self.processing_thread.finished.connect(lambda: self.view.status_label.setText("Chiffrement Terminé."))
        self.processing_thread.start()

    def decrypt_video(self):
        self.view.status_label.setText("Sélectionnez les fichiers pour le déchiffrement...")
        encrypted_path = self.view.open_file_dialog("1/3: Ouvrir la Vidéo CHIFFRÉE", "Fichiers Vidéo (*.mp4)")
        if not encrypted_path: return
        key_path = self.view.open_file_dialog("2/3: Ouvrir le Fichier de CLÉ", "Fichiers Clé (*.key)")
        if not key_path: return
        original_path = self.view.open_file_dialog("3/3: Ouvrir la Vidéo ORIGINALE (pour comparaison)", "Fichiers Vidéo (*.mp4 *.avi)")
        if not original_path: return
        
        decrypted_path = self.view.save_file_dialog("Enregistrer la Vidéo Déchiffrée Sous...", "Fichiers Vidéo MP4 (*.mp4)")
        if not decrypted_path: return

        self.processing_thread = ProcessingThread(self.model, 'decrypt', encrypted_path, key_path, decrypted_path, original_path)
        self.setup_thread_connections()
        self.processing_thread.start()

    def setup_thread_connections(self):
        self.loss_data, self.psnr_data = [], []
        self.processing_thread = self.processing_thread
        self.processing_thread.progress.connect(self.update_progress)
        self.processing_thread.metrics.connect(self.update_all)
        self.processing_thread.status.connect(self.view.status_label.setText)
        self.processing_thread.error.connect(self._show_error)
        self.view.encrypt_btn.setEnabled(False)
        self.view.decrypt_btn.setEnabled(False)
        self.processing_thread.finished.connect(lambda: self.view.encrypt_btn.setEnabled(True))
        self.processing_thread.finished.connect(lambda: self.view.decrypt_btn.setEnabled(True))

    def new_training(self):
        self.model = VideoProcessor()
        self.view.status_label.setText("Modèle réinitialisé. Prêt.")
        self._show_message("Réinitialisation", "Le modèle d'entraînement a été réinitialisé.")

    def update_progress(self, frame_id, total_frames):
        self.view.progress_bar.setValue(int((frame_id / total_frames) * 100))

    def update_all(self, loss, accuracy, original, processing, result):
        if loss > 0: self.loss_data.append(loss)
        psnr, _, _, _, _ = self.model.calculate_metrics(original, result)
        if psnr > 0: self.psnr_data.append(psnr)
        self.update_plots()
        self.display_frame(self.view.original_video_label, original)
        self.display_frame(self.view.encrypted_video_label, processing)
        self.display_frame(self.view.decrypted_video_label, result)
        self.update_metric_labels(original, result)

    def update_plots(self):
        self.view.loss_canvas.axes.clear()
        self.view.loss_canvas.axes.plot(self.loss_data, 'r-')
        self.view.loss_canvas.axes.set_title("Perte du Modèle par Époque")
        self.view.loss_canvas.axes.grid(True)
        self.view.loss_canvas.draw()

        self.view.accuracy_canvas.axes.clear()
        self.view.accuracy_canvas.axes.plot(self.psnr_data, 'g-')
        self.view.accuracy_canvas.axes.set_title("Qualité du Déchiffrement (PSNR)")
        self.view.accuracy_canvas.axes.grid(True)
        self.view.accuracy_canvas.draw()

    def update_metric_labels(self, original, result):
        psnr, ssim, entropy, corr, vif = self.model.calculate_metrics(original, result)
        self.view.psnr_label.setText(f"PSNR : {psnr:.2f} dB")
        self.view.ssim_label.setText(f"SSIM : {ssim:.4f}")
        self.view.entropy_label.setText(f"Entropie : {entropy:.2f}")
        self.view.correlation_label.setText(f"Corrélation : {corr:.4f}")
        self.view.vif_label.setText(f"VIF : {vif:.4f}")

    def display_frame(self, label, frame):
        qformat = QImage.Format_RGB888
        img = QImage(frame.data, frame.shape[1], frame.shape[0], frame.strides[0], qformat).rgbSwapped()
        label.setPixmap(QPixmap.fromImage(img).scaled(label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def _preview_first_frame(self, video_path, label):
        cap = cv2.VideoCapture(video_path)
        ret, frame = cap.read()
        if ret: self.display_frame(label, frame)
        cap.release()

class ProcessingThread(QThread):
    progress = pyqtSignal(int, int)
    metrics = pyqtSignal(float, float, object, object, object)
    status = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(self, model, mode, path1, path2, path3, path4=None):
        super().__init__()
        self.model, self.mode = model, mode
        self.path1, self.path2, self.path3, self.path4 = path1, path2, path3, path4

    def run(self):
        try:
            if self.mode == 'encrypt':
                self.model.encrypt_video(self.path1, self.path2, self.path3, self.progress.emit, self.metrics.emit, self.status.emit)
            elif self.mode == 'decrypt':
                self.model.decrypt_video(self.path4, self.path1, self.path2, self.path3, self.progress.emit, self.metrics.emit, self.status.emit)
        except Exception as e:
            self.error.emit(str(e))
