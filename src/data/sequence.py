import os
import torch
from torch.utils.data import Dataset
from collections import defaultdict

class SequenceDataset(Dataset):
    """
    Constructs temporal sequence tensors for GRU modeling from extracted fused features.
    Enforces strict subject session isolation: sequences are formed ONLY from
    consecutive frames belonging to the SAME subject sorted chronologically.
    """
    def __init__(self, features, sequence_length=5, step=1):
        """
        Args:
            features (str or list): Path to a .pt features file, or the list of records itself
            sequence_length (int): Number of consecutive frames per temporal sequence (T)
            step (int): Sliding window step size between consecutive sequence windows
        """
        if isinstance(features, str):
            if not os.path.exists(features):
                raise FileNotFoundError(
                    f"Features file not found: {features}. Run src/features/extract_features.py first.")
            features = torch.load(features)
            
        self.sequence_length = sequence_length
        self.step = step
        self.raw_records = features
        
        # 1. Group records by subject
        subject_groups = defaultdict(list)
        for rec in self.raw_records:
            subject_groups[rec['subject']].append(rec)
            
        # 2. Sort chronologically per subject & construct sliding sequences
        self.sequences = []
        
        for subj, recs in subject_groups.items():
            recs = sorted(recs, key=lambda x: x['frame_num'])
            
            num_frames = len(recs)
            if num_frames >= self.sequence_length:
                for i in range(0, num_frames - self.sequence_length + 1, self.step):
                    seq_window = recs[i : i + self.sequence_length]
                    # The window's target is the eye label of its last frame; skip if unannotated.
                    if seq_window[-1]['eye_label'] < 0:
                        continue
                    
                    # Stack fused feature vectors: shape (T, 2560)
                    feat_tensors = [r['fused_feature'] for r in seq_window]
                    seq_tensor = torch.stack(feat_tensors)
                    
                    eye_targets = torch.tensor([r['eye_label'] for r in seq_window], dtype=torch.long)
                    mouth_targets = torch.tensor([r['mouth_label'] for r in seq_window], dtype=torch.long)
                    
                    self.sequences.append({
                        'subject': subj,
                        'frame_numbers': [r['frame_num'] for r in seq_window],
                        'sequence': seq_tensor, # (T, 2560)
                        'eye_targets': eye_targets, # (T,)
                        'mouth_targets': mouth_targets, # (T,)
                        'last_eye_target': eye_targets[-1], # Target for sequence-level eye classification
                        'last_mouth_target': mouth_targets[-1] # Target for sequence-level mouth classification
                    })

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        item = self.sequences[idx]
        return (
            item['sequence'],
            item['last_eye_target'],
            item['last_mouth_target']
        )


def verify_sequences(pt_path, seq_len=5):
    dataset = SequenceDataset(pt_path, sequence_length=seq_len)
    print(f"--- Sequence Verification for {os.path.basename(pt_path)} ---")
    print(f"Total Constructed Sequences (T={seq_len}): {len(dataset)}")
    if len(dataset) > 0:
        sample_seq, eye_t, mouth_t = dataset[0]
        print(f"Sequence Tensor Shape: {sample_seq.shape} (Expected: ({seq_len}, 2560))")
        print(f"Sample Subject: {dataset.sequences[0]['subject']}")
        print(f"Sample Frame Window: {dataset.sequences[0]['frame_numbers']}")
        print(f"Sample Last Eye Target: {eye_t.item()}, Last Mouth Target: {mouth_t.item()}")
    return len(dataset)

if __name__ == "__main__":
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    train_pt = os.path.join(PROJECT_ROOT, "data", "train_features.pt")
    val_pt = os.path.join(PROJECT_ROOT, "data", "val_features.pt")
    
    verify_sequences(train_pt, seq_len=5)
    print()
    verify_sequences(val_pt, seq_len=5)
