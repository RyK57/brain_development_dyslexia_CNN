import os
import nibabel as nib
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D


def load_t1w_images(data_dir, df):
    images = []
    subjects = []
    sessions = []
    
    for sub in df['participant_id'].unique():
        sub_dir = os.path.join(data_dir, sub)
        if not os.path.exists(sub_dir):
            continue
            
        for ses in os.listdir(sub_dir):
            ses_dir = os.path.join(sub_dir, ses)
            if not os.path.isdir(ses_dir):
                continue
                
            anat_dir = os.path.join(ses_dir, 'anat')
            if not os.path.exists(anat_dir):
                continue
                
            for file in os.listdir(anat_dir):
                if file.endswith('T1w.nii.gz'):
                    img_path = os.path.join(anat_dir, file)
                    try:
                        img = nib.load(img_path)
                        images.append(img)
                        subjects.append(sub)
                        sessions.append(ses)
                    except:
                        print(f"Failed to load {img_path}")
    
    return images, subjects, sessions

def plot_sample_slices(images, n_samples=3):
    fig, axes = plt.subplots(n_samples, 3, figsize=(15, 5*n_samples))
    
    for i, img in enumerate(images[:n_samples]):
        data = img.get_fdata()
        axes[i, 0].imshow(data[:, :, data.shape[2]//2], cmap='gray')
        axes[i, 0].set_title(f"Coronal - Image {i+1}")
        axes[i, 1].imshow(data[:, data.shape[1]//2, :], cmap='gray')
        axes[i, 1].set_title(f"Sagittal - Image {i+1}")
        axes[i, 2].imshow(data[data.shape[0]//2, :, :], cmap='gray')
        axes[i, 2].set_title(f"Axial - Image {i+1}")
    
    plt.tight_layout()
    plt.show()

def plot_3d_brain(images, threshold=0.2):

    data = images.get_fdata()
    data = (data - data.min()) / (data.max() - data.min() + 1e-8)

    mask = data > threshold

    x, y, z = np.where(mask)

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(x, y, z, c=data[mask], cmap='gray', marker='o', s=0.5, alpha=0.1)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('3D Brain Visualization')
    plt.tight_layout()
    plt.show()
