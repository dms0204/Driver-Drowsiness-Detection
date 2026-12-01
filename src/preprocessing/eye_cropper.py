from PIL import Image

class EyeCropper:
    """
    Extracts Eye Region of Interest (ROI) crops from facial images
    based on bounding box annotations.
    """
    def __init__(self, target_size=(112, 112), padding_ratio=0.05):
        self.target_size = target_size
        self.padding_ratio = padding_ratio

    def crop_eyes(self, image, eye_boxes):
        """
        Args:
            image: PIL.Image object or path to image
            eye_boxes: List of bounding box dicts with keys 'x', 'y', 'width', 'height', 'label'
            
        Returns:
            List of tuples: (cropped_pil_image, label_string)
        """
        if isinstance(image, str):
            image = Image.open(image).convert('RGB')
        elif not isinstance(image, Image.Image):
            raise TypeError("image must be a PIL Image or file path string")

        img_w, img_h = image.size
        eye_crops = []

        for box in eye_boxes:
            lbl = box.get('label', 'unknown')
            x, y = box['x'], box['y']
            w, h = box['width'], box['height']

            # Add optional slight padding
            pad_w = int(w * self.padding_ratio)
            pad_h = int(h * self.padding_ratio)

            x1 = max(0, x - pad_w)
            y1 = max(0, y - pad_h)
            x2 = min(img_w, x + w + pad_w)
            y2 = min(img_h, y + h + pad_h)

            crop = image.crop((x1, y1, x2, y2))
            if self.target_size:
                crop = crop.resize(self.target_size, Image.Resampling.BILINEAR)

            eye_crops.append((crop, lbl))

        return eye_crops
