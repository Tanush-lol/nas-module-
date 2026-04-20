import sys
from PyQt5.QtWidgets import QApplication
from laplace_app.ui import LaplaceMainWindow


def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    window = LaplaceMainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
