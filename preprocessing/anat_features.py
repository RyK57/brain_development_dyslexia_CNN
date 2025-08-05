import os
import pandas as pd
import torch
from torch.utils.data import Dataset
import nibabel as nib
import numpy as np
from exploration.stats import create_maps
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split

def load_and_preprocess_image(image_path, target_shape=(128, 128, 128)):
    img = nib.load(image_path)
    img_data = img.get_fdata()

    def resize_or_pad(img, target_shape):
        current_shape = img.shape
        result = np.zeros(target_shape, dtype=img.dtype)
        min_shape = [min(c, t) for c, t in zip(current_shape, target_shape)]
        src_slices = [slice((c - m) // 2, (c - m) // 2 + m) for c, m in zip(current_shape, min_shape)]
        dst_slices = [slice((t - m) // 2, (t - m) // 2 + m) for t, m in zip(target_shape, min_shape)]
        result[tuple(dst_slices)] = img[tuple(src_slices)]
        return result

    img_data = resize_or_pad(img_data, target_shape)

    img_data = (img_data - np.min(img_data)) / (np.max(img_data) - np.min(img_data) + 1e-8)

    img_data = np.expand_dims(img_data, axis=0)

    return img_data

def prepare_data(root_dir, csv_path):
    df = pd.read_csv(csv_path)

    image_paths = []
    labels = []

    session_to_timepoint_map, _ = create_maps()
    timepoint_to_session_map = {v: k for k, v in session_to_timepoint_map.items()}

    for _, row in df.iterrows():
        participant_id = row['participant_id']
        timepoint = row['timepoint']
        label = row['FHD']

        session = timepoint_to_session_map.get(timepoint)
        if session is None:
            continue  

        image_path = os.path.join(
            root_dir,
            participant_id,
            session,
            'anat',
            f'{participant_id}_{session}_T1w.nii.gz'
        )

        if not os.path.isfile(image_path):
            continue  

        image_paths.append(image_path)
        labels.append(label)

    return image_paths, labels

class AnatDataset(Dataset):
    def __init__(self, image_paths, labels):
        self.image_paths = image_paths
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        image = load_and_preprocess_image(image_path)
        label = self.labels[idx]

        image = np.ascontiguousarray(image, dtype=np.float32)
        image_tensor = torch.from_numpy(image)
        label_tensor = torch.tensor(label, dtype=torch.long)

        return image_tensor, label_tensor

def anat_collate_fn(batch):
    images, labels = zip(*batch)
    images = torch.stack(images, dim=0)
    labels = torch.stack(labels, dim=0)
    return images, labels

def create_train_val_loaders(
    features,
    labels,
    val_split: float = 0.2,
    batch_size: int = 8,
    shuffle: bool = True,
    random_seed: int = 42,
    num_workers: int = 2,
):
    indices = np.arange(len(labels))
    train_idx, val_idx = train_test_split(
        indices, test_size=val_split, random_state=random_seed, stratify=labels
    )

    train_dataset = AnatDataset([features[i] for i in train_idx], [labels[i] for i in train_idx])
    val_dataset = AnatDataset([features[i] for i in val_idx], [labels[i] for i in val_idx])

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=True, collate_fn=anat_collate_fn
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True, collate_fn=anat_collate_fn
    )

    return train_loader, val_loader