import cv2

class CarDetector:
    def __init__(self, classifier_path='cars.xml'):
        # In a real scenario, ensure cars.xml is available.
        # OpenCV usually has it, otherwise we need to download it.
        self.classifier = cv2.CascadeClassifier(classifier_path)
        
    def detect(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        # Detect cars
        # scaleFactor: 1.1 -> Image size is reduced by 10% at each image scale
        # minNeighbors: 3 -> How many neighbors each candidate rectangle should have to retain it
        cars = self.classifier.detectMultiScale(gray, 1.1, 3)
        
        return cars

    def draw_detections(self, image, cars):
        for (x, y, w, h) in cars:
            cv2.rectangle(image, (x, y), (x+w, y+h), (0, 0, 255), 2)
            cv2.putText(image, 'Car', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        return image
