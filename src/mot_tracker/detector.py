"""YOLO11 wrapper that returns plain NumPy arrays."""

import os

import certifi

os.environ.setdefault("SSL_CERT_FILE", certifi.where())  # macOS Python ships without CA files

PERSON, VEHICLES = 0, (1, 2, 3, 5, 7)  # COCO: bicycle, car, motorcycle, bus, truck
CLASS_SETS = {
    "person": (PERSON,),
    "vehicle": VEHICLES,
    "all": (PERSON, *VEHICLES),
}
# Cars, buses and trucks are easily confused, so they share a group in the tracker.
GROUPS = {2: 100, 5: 100, 7: 100}


def best_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda:0"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class Detector:
    def __init__(self, weights="yolo11n.pt", size=640, classes="all", device=None, minimum=0.1):
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.names = self.model.names
        self.options = dict(
            imgsz=size,
            conf=minimum,
            classes=list(CLASS_SETS[classes]),
            device=device or best_device(),
            verbose=False,
        )

    def batch(self, images):
        """List of BGR images -> list of (boxes xyxy, scores, class ids)."""
        out = []
        for result in self.model.predict(images, **self.options):
            data = result.boxes.data.cpu().numpy()
            out.append((data[:, :4], data[:, 4], data[:, 5].astype(int)))
        return out

    def __call__(self, image):
        return self.batch([image])[0]
