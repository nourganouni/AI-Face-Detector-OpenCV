'''
Camera Classifier v0.1 Alpha
Copyright (c) NeuralNine

Instagram: @neuralnine
YouTube: NeuralNine
Website: www.neuralnine.com
'''

from sklearn.svm import LinearSVC
import numpy as np
import cv2 as cv
import PIL.Image
import PIL.ImageTk
import os

class Model:

    def __init__(self):
        self.model = LinearSVC()

    def train_model(self, counters):
        img_list = []
        class_list = []

        # Check if we have enough images to train
        if counters[0] < 2 or counters[1] < 2:
            print("ERROR: Not enough images to train! Need at least 1 image per class.")
            print(f"Class 1: {counters[0]-1} images, Class 2: {counters[1]-1} images")
            return

        for i in range(1, counters[0]):
            img_path = f'1/frame{i}.jpg'
            if os.path.exists(img_path):
                img = cv.imread(img_path)
                if img is not None:
                    # Convert to grayscale and resize to consistent size
                    img = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
                    img = cv.resize(img, (120, 140))  # 120x140 = 16800 pixels
                    img = img.reshape(16800)
                    img_list.append(img)
                    class_list.append(1)

        for i in range(1, counters[1]):
            img_path = f'2/frame{i}.jpg'
            if os.path.exists(img_path):
                img = cv.imread(img_path)
                if img is not None:
                    img = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
                    img = cv.resize(img, (120, 140))
                    img = img.reshape(16800)
                    img_list.append(img)
                    class_list.append(2)

        if len(img_list) == 0:
            print("ERROR: No valid images found for training!")
            return

        img_list = np.array(img_list)
        class_list = np.array(class_list)
        
        self.model.fit(img_list, class_list)
        print(f"Model successfully trained with {len(img_list)} images!")
        print(f"Class distribution: {np.sum(class_list == 1)} class1, {np.sum(class_list == 2)} class2")

    def predict(self, frame):
        frame = frame[1]
        cv.imwrite("frame.jpg", cv.cvtColor(frame, cv.COLOR_RGB2GRAY))
        img = PIL.Image.open("frame.jpg")
        
        # Use LANCZOS instead of ANTIALIAS (deprecated)
        img.thumbnail((150, 150), PIL.Image.LANCZOS)
        img.save("frame.jpg")

        img = cv.imread('frame.jpg')[:, :, 0]
        # Resize to match training size (120x140)
        img = cv.resize(img, (120, 140))
        img = img.reshape(16800)
        prediction = self.model.predict([img])

        return prediction[0]