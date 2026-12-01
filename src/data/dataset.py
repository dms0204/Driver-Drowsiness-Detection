import json
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from src.config import EYE_LABEL_MAP, MOUTH_LABEL_MAP, resolve_image_path
from src.preprocessing.eye_cropper import EyeCropper
from src.preprocessing.mouth_cropper import MouthCropper


class _ROIDataset(Dataset):
    """One sample per annotated bounding box whose label is in `label_map`."""

    def __init__(self, source, label_map, transform=None):
        """
        Args:
            source: path to a split CSV, or an equivalent DataFrame
        """
        self.df = source if isinstance(source, pd.DataFrame) else pd.read_csv(source)
        self.transform = transform

        # Flatten dataset: extract all individual boxes across all frames
        self.samples = []
        for _, row in self.df.iterrows():
            img_path = resolve_image_path(row)
            for box in json.loads(row['boxes_json']):
                if box.get('label') not in label_map:
                    continue
                self.samples.append({
                    'image_name': row['image_name'],
                    'image_path': img_path,
                    'box': box,
                    'label': label_map[box['label']],
                    'label_str': box['label'],
                    'subject': row['subject'],
                    'frame_num': int(row['frame_num'])
                })

    def __len__(self):
        return len(self.samples)

    def _crop(self, image, box):
        raise NotImplementedError

    def __getitem__(self, idx):
        item = self.samples[idx]

        with Image.open(item['image_path']) as im:
            image = im.convert('RGB')

        crop = self._crop(image, item['box'])
        if self.transform:
            crop = self.transform(crop)

        return crop, torch.tensor(item['label'], dtype=torch.long)


class EyeDataset(_ROIDataset):
    """PyTorch Dataset for Eye ROI classification."""

    def __init__(self, source, transform=None, img_size=(112, 112)):
        super().__init__(source, EYE_LABEL_MAP, transform)
        self.cropper = EyeCropper(target_size=img_size)

    def _crop(self, image, box):
        return self.cropper.crop_eyes(image, [box])[0][0]


class MouthDataset(_ROIDataset):
    """PyTorch Dataset for Mouth ROI classification."""

    def __init__(self, source, transform=None, img_size=(112, 112)):
        super().__init__(source, MOUTH_LABEL_MAP, transform)
        self.cropper = MouthCropper(target_size=img_size)

    def _crop(self, image, box):
        return self.cropper.crop_mouth(image, [box])[0][0]
