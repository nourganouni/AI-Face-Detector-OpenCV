'''
Camera Classifier v0.1 Alpha
Copyright (c) NeuralNine

Instagram: @neuralnine
YouTube: NeuralNine
Website: www.neuralnine.com
'''

import tkinter as tk
from tkinter import simpledialog
import cv2 as cv
import os
import PIL.Image, PIL.ImageTk
import model
import camera

class ColorOutput:
    """Class for colored terminal output"""
    
    # ANSI color codes
    COLORS = {
        'RED': '\033[91m',
        'GREEN': '\033[92m',
        'YELLOW': '\033[93m',
        'BLUE': '\033[94m',
        'MAGENTA': '\033[95m',
        'CYAN': '\033[96m',
        'WHITE': '\033[97m',
        'RESET': '\033[0m',
        'BOLD': '\033[1m',
        'UNDERLINE': '\033[4m'
    }
    
    @staticmethod
    def print_color(text, color, bold=False, underline=False):
        """Print colored text to terminal"""
        color_code = ColorOutput.COLORS.get(color.upper(), ColorOutput.COLORS['RESET'])
        bold_code = ColorOutput.COLORS['BOLD'] if bold else ''
        underline_code = ColorOutput.COLORS['UNDERLINE'] if underline else ''
        reset_code = ColorOutput.COLORS['RESET']
        
        print(f"{bold_code}{underline_code}{color_code}{text}{reset_code}")
    
    @staticmethod
    def highlight_prediction(prediction, classname):
        """Highlight prediction results with appropriate colors"""
        if prediction == 1:
            ColorOutput.print_color(f"PREDICTION: {classname}", "GREEN", bold=True)
        elif prediction == 2:
            ColorOutput.print_color(f"PREDICTION: {classname}", "BLUE", bold=True)
        else:
            ColorOutput.print_color(f"PREDICTION: {classname}", "YELLOW", bold=True)

class App:

    def __init__(self, window=tk.Tk(), window_title="Camera Classifier"):
        self.window = window
        self.window_title = window_title

        self.counters = [1, 1]

        self.model = model.Model()

        self.auto_predict = False

        self.camera = camera.Camera()

        self.init_gui()

        self.delay = 15
        self.update()

        self.window.attributes("-topmost", True)
        self.window.mainloop()

    def init_gui(self):
        self.canvas = tk.Canvas(self.window, width=self.camera.width, height=self.camera.height)
        self.canvas.pack()

        self.btn_toggleauto = tk.Button(self.window, text="Auto Prediction", width=50, command=self.auto_predict_toggle)
        self.btn_toggleauto.pack(anchor=tk.CENTER, expand=True)

        self.classname_one = simpledialog.askstring("Classname One", "Enter the name of the first class:", parent=self.window)
        self.classname_two = simpledialog.askstring("Classname Two", "Enter the name of the second class:", parent=self.window)

        self.btn_class_one = tk.Button(self.window, text=self.classname_one, width=50, 
                                      command=lambda: self.save_for_class(1), bg="lightgreen")
        self.btn_class_one.pack(anchor=tk.CENTER, expand=True)

        self.btn_class_two = tk.Button(self.window, text=self.classname_two, width=50, 
                                      command=lambda: self.save_for_class(2), bg="lightblue")
        self.btn_class_two.pack(anchor=tk.CENTER, expand=True)

        self.btn_train = tk.Button(self.window, text="Train Model", width=50, 
                                  command=lambda: self.model.train_model(self.counters), bg="lightyellow")
        self.btn_train.pack(anchor=tk.CENTER, expand=True)

        self.btn_predict = tk.Button(self.window, text="Predict", width=50, 
                                    command=self.predict, bg="lightcoral")
        self.btn_predict.pack(anchor=tk.CENTER, expand=True)

        self.btn_reset = tk.Button(self.window, text="Reset", width=50, 
                                  command=self.reset, bg="lightgrey")
        self.btn_reset.pack(anchor=tk.CENTER, expand=True)

        self.class_label = tk.Label(self.window, text="CLASS", font=("Arial", 20, "bold"))
        self.class_label.pack(anchor=tk.CENTER, expand=True)

        # Add a status label for additional feedback
        self.status_label = tk.Label(self.window, text="Ready", font=("Arial", 12))
        self.status_label.pack(anchor=tk.CENTER, expand=True)

    def auto_predict_toggle(self):
        self.auto_predict = not self.auto_predict
        status = "ON" if self.auto_predict else "OFF"
        ColorOutput.print_color(f"Auto prediction {status}", "CYAN", bold=True)
        self.status_label.config(text=f"Auto prediction: {status}")

    def save_for_class(self, class_num):
        ret, frame = self.camera.get_frame()
        if not os.path.exists("1"):
            os.mkdir("1")
        if not os.path.exists("2"):
            os.mkdir("2")

        cv.imwrite(f'{class_num}/frame{self.counters[class_num-1]}.jpg', cv.cvtColor(frame, cv.COLOR_RGB2GRAY))
        img = PIL.Image.open(f'{class_num}/frame{self.counters[class_num - 1]}.jpg')
        img.thumbnail((150, 150), PIL.Image.LANCZOS)
        img.save(f'{class_num}/frame{self.counters[class_num - 1]}.jpg')

        self.counters[class_num - 1] += 1
        
        # Colorful feedback
        classname = self.classname_one if class_num == 1 else self.classname_two
        ColorOutput.print_color(f"Saved image for {classname} (Total: {self.counters[class_num - 1] - 1})", 
                               "GREEN" if class_num == 1 else "BLUE")
        self.status_label.config(text=f"Saved image for {classname}")

    def reset(self):
        for folder in ['1', '2']:
            for file in os.listdir(folder):
                file_path = os.path.join(folder, file)
                if os.path.isfile(file_path):
                    os.unlink(file_path)

        self.counters = [1, 1]
        self.model = model.Model()
        self.class_label.config(text="CLASS")
        ColorOutput.print_color("Model reset successfully!", "MAGENTA", bold=True)
        self.status_label.config(text="Model reset")

    def update(self):
        if self.auto_predict:
            self.predict()

        ret, frame = self.camera.get_frame()

        if ret:
            self.photo = PIL.ImageTk.PhotoImage(image=PIL.Image.fromarray(frame))
            self.canvas.create_image(0, 0, image=self.photo, anchor=tk.NW)

        self.window.after(self.delay, self.update)

    def predict(self):
        frame = self.camera.get_frame()
        prediction = self.model.predict(frame)

        if prediction == 1:
            self.class_label.config(text=self.classname_one, fg="darkgreen")
            ColorOutput.highlight_prediction(prediction, self.classname_one)
            self.status_label.config(text=f"Prediction: {self.classname_one}")
            return self.classname_one
        elif prediction == 2:
            self.class_label.config(text=self.classname_two, fg="darkblue")
            ColorOutput.highlight_prediction(prediction, self.classname_two)
            self.status_label.config(text=f"Prediction: {self.classname_two}")
            return self.classname_two
        else:
            self.class_label.config(text="UNKNOWN", fg="red")
            ColorOutput.print_color("PREDICTION: UNKNOWN", "RED", bold=True)
            self.status_label.config(text="Prediction: Unknown")
            return "UNKNOWN"