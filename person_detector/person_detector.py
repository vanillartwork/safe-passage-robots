from ultralytics import YOLO


class PersonDetector:
    def __init__(self, weights, device='cpu', size=640, conf=0.25, iou=0.7, max_det=100):
        self.model = YOLO(str(weights))
        self.device = device
        self.size = size
        self.conf = conf
        self.iou = iou
        self.max_det = max_det

        self.person_ids = [int(i) for i, name in self.model.names.items() if name == 'person']
        if len(self.person_ids) != 1:
            raise ValueError(f'expected 1 person class, found {len(self.person_ids)}')

    def predict(self, image):
        res = self.model.predict(
            image,
            device=self.device,
            imgsz=self.size,
            rect=False,
            conf=self.conf,
            iou=self.iou,
            classes=self.person_ids,
            max_det=self.max_det,
            half=False,
            verbose=False,
        )[0]
        return res.boxes.xyxy.cpu().tolist(), res.boxes.conf.cpu().tolist()

    def __call__(self, image):
        return self.predict(image)