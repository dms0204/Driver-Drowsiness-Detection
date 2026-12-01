import os
import sys
import json

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import pandas as pd
from PIL import Image
import torch

from src.config import (DATA_DIR, CHECKPOINTS_DIR, SPLITS_DIR, EYE_LABEL_MAP,
                        MOUTH_LABEL_MAP, MISSING_LABEL, resolve_image_path)
from src.models.eye_cnn import EyeCNN
from src.models.mouth_cnn import MouthCNN
from src.preprocessing.eye_cropper import EyeCropper
from src.preprocessing.mouth_cropper import MouthCropper
from src.preprocessing.transforms import get_eye_transforms, get_mouth_transforms

def extract_features_for_split(source, eye_model, mouth_model, device):
    """`source` is a split CSV path or an equivalent DataFrame."""
    df = source if isinstance(source, pd.DataFrame) else pd.read_csv(source)
    eye_cropper = EyeCropper(target_size=(112, 112))
    mouth_cropper = MouthCropper(target_size=(112, 112))
    
    eye_transform = get_eye_transforms(is_train=False)
    mouth_transform = get_mouth_transforms(is_train=False)
    
    extracted_records = []
    
    for idx, row in df.iterrows():
        img_path = resolve_image_path(row)
        boxes = json.loads(row['boxes_json'])
        
        with Image.open(img_path) as im:
            image = im.convert('RGB')
            
        eye_boxes = [b for b in boxes if b.get('label') in EYE_LABEL_MAP]
        mouth_boxes = [b for b in boxes if b.get('label') in MOUTH_LABEL_MAP]
        
        # 1. Extract Eye Feature(s)
        if len(eye_boxes) > 0:
            eye_feats = []
            eye_labels = []
            for b in eye_boxes:
                crops = eye_cropper.crop_eyes(image, [b])
                crop_tensor = eye_transform(crops[0][0]).unsqueeze(0).to(device)
                with torch.no_grad():
                    f = eye_model.extract_features(crop_tensor)
                eye_feats.append(f)
                eye_labels.append(EYE_LABEL_MAP[b['label']])
            # Average eye features if 2 eyes present
            avg_eye_feat = torch.mean(torch.stack(eye_feats), dim=0).squeeze(0) # (1280,)
            # Majority or primary eye label (1 if any eye closed)
            eye_label = 1 if (1 in eye_labels) else 0
        else:
            avg_eye_feat = torch.zeros(1280, device=device)
            eye_label = MISSING_LABEL
            
        # 2. Extract Mouth Feature
        if len(mouth_boxes) > 0:
            b = mouth_boxes[0]
            crops = mouth_cropper.crop_mouth(image, [b])
            crop_tensor = mouth_transform(crops[0][0]).unsqueeze(0).to(device)
            with torch.no_grad():
                mouth_feat = mouth_model.extract_features(crop_tensor).squeeze(0) # (1280,)
            mouth_label = MOUTH_LABEL_MAP[b['label']]
        else:
            mouth_feat = torch.zeros(1280, device=device)
            mouth_label = MISSING_LABEL

        # 3. Concatenate Eye (1280) + Mouth (1280) -> Fused Feature (2560)
        fused_feat = torch.cat([avg_eye_feat, mouth_feat], dim=-1).cpu() # (2560,)
        
        extracted_records.append({
            'image_name': row['image_name'],
            'subject': row['subject'],
            'frame_num': int(row['frame_num']),
            'fused_feature': fused_feat,
            'eye_label': eye_label,
            'mouth_label': mouth_label
        })
        
    return extracted_records

def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device for feature extraction: {device}")
    
    # Load Eye Model
    eye_model_path = os.path.join(CHECKPOINTS_DIR, "best_eye_cnn.pth")
    eye_model = EyeCNN(num_classes=2, pretrained=False).to(device)
    eye_model.load_state_dict(torch.load(eye_model_path, map_location=device))
    eye_model.eval()
    print(f"Loaded Eye CNN checkpoint: {eye_model_path}")
    
    # Load Mouth Model
    mouth_model_path = os.path.join(CHECKPOINTS_DIR, "best_mouth_cnn.pth")
    mouth_model = MouthCNN(num_classes=2, pretrained=False).to(device)
    mouth_model.load_state_dict(torch.load(mouth_model_path, map_location=device))
    mouth_model.eval()
    print(f"Loaded Mouth CNN checkpoint: {mouth_model_path}")

    # Extract Train Features
    train_csv = os.path.join(SPLITS_DIR, "train.csv")
    print(f"\nExtracting features for training split: {train_csv}...")
    train_feats = extract_features_for_split(train_csv, eye_model, mouth_model, device)
    train_pt_path = os.path.join(DATA_DIR, "train_features.pt")
    torch.save(train_feats, train_pt_path)
    print(f"Saved training features ({len(train_feats)} samples) to: {train_pt_path}")

    # Extract Val Features
    val_csv = os.path.join(SPLITS_DIR, "val.csv")
    print(f"\nExtracting features for validation split: {val_csv}...")
    val_feats = extract_features_for_split(val_csv, eye_model, mouth_model, device)
    val_pt_path = os.path.join(DATA_DIR, "val_features.pt")
    torch.save(val_feats, val_pt_path)
    print(f"Saved validation features ({len(val_feats)} samples) to: {val_pt_path}")

if __name__ == "__main__":
    main()
