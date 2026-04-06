from ultralytics import YOLO

class VisionModule:
    def __init__(self, model_path):
        # Load the custom trained YOLO model
        self.model = YOLO(model_path)
    
    def detect(self, image_path):
        # Run inference
        results = self.model(image_path)[0]
        
        output = {
            "signature": {"present": False, "bbox": []},
            "stamp": {"present": False, "bbox": []}
        }
        
        # Parse results
        for box in results.boxes:
            cls = int(box.cls[0]) 
            bbox = box.xyxy[0].tolist()
            
            # 0=Stamp, 1=Signature (Based on your training classes)
            if cls == 0: 
                output['stamp'] = {"present": True, "bbox": bbox}
            elif cls == 1:
                output['signature'] = {"present": True, "bbox": bbox}
                
        return output