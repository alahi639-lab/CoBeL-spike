from PyQt5.QtWidgets import QWidget, QVBoxLayout
import os
import json



def loadFile(path):
        with open(path, 'r') as f:
            data = json.load(f)
        return data


class JSONWidget(QWidget):
    def __init__(self, originalPath, copyPath):
        super().__init__()
        
        self.originalPath = originalPath
        self.copyPath = copyPath
        
        self.copyExists = self.checkCopyExists()
        if self.copyExists:
            self.data = loadFile(self.copyPath)
        else:
            self.data = loadFile(self.originalPath)
        
        self.layout = QVBoxLayout(self)
        self.setLayout(self.layout)
        
        print(self.data)
    
    
    def checkCopyExists(self):
        return os.path.exists(self.copyPath)
    
    
    def deleteCopy(self):
        os.remove(self.copyPath)
        self.copyExists = False
        self.data = None
        
    def createWidget(self):
        pass
    
    
if __name__=='__main__':
    import sys
    from PyQt5.QtWidgets import QApplication
    
    app = QApplication(sys.argv)
    network = JSONWidget("../openfield/original_params/original_network_params_spikingnet.json",
                         "../openfield/network_params_spikingnet.json")
    network.show()
    sys.exit(app.exec_())