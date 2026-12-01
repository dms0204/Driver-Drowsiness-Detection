from torchvision import transforms

# ImageNet normalization statistics
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def get_eye_transforms(is_train=True, img_size=(112, 112)):
    """
    Construct torchvision transforms for Eye ROI images.
    
    Args:
        is_train (bool): If True, apply training augmentation (rotation, jitter).
                         If False, apply deterministic validation/test transforms.
        img_size (tuple): Target image resolution (height, width).
    """
    if is_train:
        return transforms.Compose([
            transforms.Resize(img_size),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])
    else:
        return transforms.Compose([
            transforms.Resize(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])

def get_mouth_transforms(is_train=True, img_size=(112, 112)):
    """
    Construct torchvision transforms for Mouth ROI images.
    
    Args:
        is_train (bool): If True, apply training augmentation (flip, rotation, jitter).
                         If False, apply deterministic validation/test transforms.
        img_size (tuple): Target image resolution (height, width).
    """
    if is_train:
        return transforms.Compose([
            transforms.Resize(img_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])
    else:
        return transforms.Compose([
            transforms.Resize(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])
