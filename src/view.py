
from PyQt5.QtWidgets import QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QFileDialog, QProgressBar, QFrame
from PyQt5.QtCore import Qt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

class AppView(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Outil de Chiffrement Vidéo Professionnel by Nash Tefison")
        self.setGeometry(100, 100, 1600, 900)
        self.apply_stylesheet()

        # Main layout
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.main_layout = QHBoxLayout(self.central_widget)

        # --- Sidebar --- #
        self.sidebar_frame = QFrame()
        self.sidebar_frame.setObjectName("sidebar")
        self.sidebar_frame.setFixedWidth(320) # Adjusted for longer text
        self.sidebar_layout = QVBoxLayout(self.sidebar_frame)

        # Sidebar controls
        self.load_video_btn = QPushButton("1. Charger la Vidéo Originale")
        self.encrypt_btn = QPushButton("2. Chiffrer et Générer la Clé")
        self.decrypt_btn = QPushButton("3. Déchiffrer avec la Clé")
        self.new_training_btn = QPushButton("Réinitialiser le Modèle")
        self.sidebar_layout.addWidget(self.load_video_btn)
        self.sidebar_layout.addWidget(self.encrypt_btn)
        self.sidebar_layout.addWidget(self.decrypt_btn)
        self.sidebar_layout.addStretch(1)
        self.sidebar_layout.addWidget(self.new_training_btn)
        
        # Metrics display
        self.metrics_label = QLabel("<b>Métriques de Performance</b>")
        self.metrics_label.setAlignment(Qt.AlignCenter)
        self.sidebar_layout.addWidget(self.metrics_label)
        self.psnr_label = QLabel("PSNR : N/A")
        self.ssim_label = QLabel("SSIM : N/A")
        self.entropy_label = QLabel("Entropie : N/A")
        self.correlation_label = QLabel("Corrélation : N/A")
        self.vif_label = QLabel("VIF : N/A")
        self.sidebar_layout.addWidget(self.psnr_label)
        self.sidebar_layout.addWidget(self.ssim_label)
        self.sidebar_layout.addWidget(self.entropy_label)
        self.sidebar_layout.addWidget(self.correlation_label)
        self.sidebar_layout.addWidget(self.vif_label)
        self.sidebar_layout.addStretch(1)

        # Progress bar
        self.status_label = QLabel("Statut : Prêt")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.sidebar_layout.addWidget(self.status_label)
        self.progress_bar = QProgressBar(self)
        self.sidebar_layout.addWidget(self.progress_bar)

        # Copyright
        self.sidebar_layout.addStretch(1)
        copyright_label = QLabel("Copyright © 2025 Nash Tefison (Xynorash)")
        copyright_label.setAlignment(Qt.AlignCenter)
        copyright_label.setStyleSheet("font-size: 10px; color: #bdc3c7;")
        self.sidebar_layout.addWidget(copyright_label)

        # --- Main Content Area --- #
        self.content_layout = QVBoxLayout()

        # Video displays
        self.video_layout = QHBoxLayout()
        self.original_video_label = self.create_video_label("Vidéo Originale")
        self.encrypted_video_label = self.create_video_label("Traitement...")
        self.decrypted_video_label = self.create_video_label("Résultat")
        self.video_layout.addWidget(self.original_video_label)
        self.video_layout.addWidget(self.encrypted_video_label)
        self.video_layout.addWidget(self.decrypted_video_label)
        self.content_layout.addLayout(self.video_layout)

        # Performance graphs
        self.graphs_layout = QHBoxLayout()
        self.loss_canvas = PlotCanvas(self, title="Perte du Modèle par Époque")
        self.accuracy_canvas = PlotCanvas(self, title="Qualité du Déchiffrement (PSNR)")
        self.graphs_layout.addWidget(self.loss_canvas)
        self.graphs_layout.addWidget(self.accuracy_canvas)
        self.content_layout.addLayout(self.graphs_layout)

        # Add sidebar and content to main layout
        self.main_layout.addWidget(self.sidebar_frame)
        self.main_layout.addLayout(self.content_layout)

    def create_video_label(self, title):
        label = QLabel(title)
        label.setAlignment(Qt.AlignCenter)
        return label

    def open_file_dialog(self, title, file_filter):
        options = QFileDialog.Options()
        fileName, _ = QFileDialog.getOpenFileName(self, title, "", file_filter, options=options)
        return fileName

    def save_file_dialog(self, title, file_filter):
        options = QFileDialog.Options()
        fileName, _ = QFileDialog.getSaveFileName(self, title, "", file_filter, options=options)
        return fileName

    def apply_stylesheet(self):
        style = """
            QMainWindow, QWidget {
                background-color: #2c3e50;
            }
            QFrame#sidebar {
                background-color: #34495e;
                border-radius: 5px;
            }
            QLabel {
                color: #ecf0f1;
                font-size: 14px;
            }
            QLabel[objectName*="video_label"] {
                border: 2px solid #3498db;
                background-color: #2c3e50;
            }
            QPushButton {
                background-color: #3498db;
                color: white;
                border: none;
                padding: 10px 15px;
                border-radius: 5px;
                font-size: 14px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #2980b9;
            }
            QPushButton:pressed {
                background-color: #1f618d;
            }
            QPushButton:disabled {
                background-color: #566573;
                color: #95a5a6;
            }
            QProgressBar {
                border: 2px solid #3498db;
                border-radius: 5px;
                text-align: center;
                color: #ecf0f1;
                background-color: #2c3e50;
            }
            QProgressBar::chunk {
                background-color: #3498db;
                width: 10px;
                margin: 0.5px;
            }
            QMessageBox {
                background-color: #34495e;
            }
        """
        self.setStyleSheet(style)

class PlotCanvas(FigureCanvas):
    def __init__(self, parent=None, width=5, height=4, dpi=100, title=''):
        fig = Figure(figsize=(width, height), dpi=dpi, facecolor='#2c3e50')
        self.axes = fig.add_subplot(111)
        self.axes.set_title(title, color='#ecf0f1')
        self.axes.tick_params(axis='x', colors='#ecf0f1')
        self.axes.tick_params(axis='y', colors='#ecf0f1')
        self.axes.xaxis.label.set_color('#ecf0f1')
        self.axes.yaxis.label.set_color('#ecf0f1')
        self.axes.grid(color='#34495e', linestyle='--', linewidth=0.5)
        self.axes.set_facecolor('#34495e')
        fig.tight_layout()
        super().__init__(fig)
        self.setParent(parent)
