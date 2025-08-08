
import sys
from PyQt5.QtWidgets import QApplication
from view import AppView
from controller import Controller

if __name__ == '__main__':
    app = QApplication(sys.argv)
    view = AppView()
    controller = Controller(view)
    view.show()
    sys.exit(app.exec_())
