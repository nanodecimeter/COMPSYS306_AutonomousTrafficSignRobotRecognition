from PIL import Image, ImageFilter, ImageEnhance
import random
import numpy as np
import os

#Since we need the same size for the models
def preprocessing_img(image, size=(32,32) ):
    image = image.convert("RGB").resize(size)
    array = np.array(image).astype(np.float32)
    array = array / 255.0
    return array.flatten()

#Putting the loading of the dataset into a function. Uses the preprocessing 
def load_dataset(path, size=(32,32)):
    X, y = [], []
    class_names = sorted(d for d in os.listdir(path)
                         if os.path.isdir(os.path.join(path, d)))

    #Get label and class name for each image in the dataset (where each class has an index)
    for label, class_name in enumerate(class_names):
        class_path = os.path.join(path, class_name)
        if not os.path.isdir(class_path):
            continue
        for file in os.listdir(class_path):
            if file.lower().endswith((".png", ".jpg", ".jpeg")):
                img = Image.open(os.path.join(class_path, file))
                X.append(preprocessing_img(img, size))
                y.append(label)
    return np.array(X), np.array(y), class_names

#Loading the test train split dataset. Stills and motions
def load_dataset_split(path, size=(32, 24)):
    """Stills (64x48) -> train, motion (320x240) -> test."""
    X_tr, y_tr, X_te, y_te = [], [], [], []
    class_names = sorted(d for d in os.listdir(path)
                         if os.path.isdir(os.path.join(path, d)))

    for label, class_name in enumerate(class_names):
        class_path = os.path.join(path, class_name)
        for file in os.listdir(class_path):
            if not file.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            img = Image.open(os.path.join(class_path, file))
            w, h = img.size                      # check size BEFORE resizing
            feat = preprocessing_img(img, size)
            if (w, h) == (64, 48):
                X_tr.append(feat); y_tr.append(label)
            elif (w, h) == (320, 240):
                X_te.append(feat); y_te.append(label)
            else:
                print("Skipping unexpected size", (w, h), file)

    return (np.array(X_tr), np.array(y_tr),
            np.array(X_te), np.array(y_te), class_names)

#----------------------------------------------------------------------
#Augmentation: blurred copies of the training images so the model also
#learns what signs look like when the robot is moving.

AUG_BASE = (64, 48)  # blur at a common size so stills and motion frames get the same amount

def motion_blur(img, length=5, horizontal=True):
    """Straight-line blur, like a camera moving sideways (or up/down)."""
    k = [0] * (length * length)
    mid = length // 2
    for i in range(length):
        k[mid * length + i if horizontal else i * length + mid] = 1
    return img.filter(ImageFilter.Kernel((length, length), k, scale=length))

def augment_img(image, rng):
    """Return ONE randomly distorted copy of the image."""
    img = image.convert("RGB").resize(AUG_BASE)
    choice = rng.choice(["motion", "gaussian", "motion_dark"])
    if choice == "motion":
        img = motion_blur(img, length=rng.choice([3, 5]), horizontal=rng.random() < 0.8)
    elif choice == "gaussian":
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.5, 1.2)))
    else:
        img = motion_blur(img, length=rng.choice([3, 5]))
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.6, 1.3))
    return img

def load_dataset_augmented(path, size=(32, 24), aug_prob=0.5, seed=1):
    """
    Like load_dataset, but each image also gets a blurred copy with probability aug_prob.
    Also returns groups (recording session from the filename, e.g. '20261017_1709')
    so cross-validation keeps near-identical frames and their blurred copies in the same fold.
    """
    rng = random.Random(seed)
    X, y, groups = [], [], []
    class_names = sorted(d for d in os.listdir(path)
                         if os.path.isdir(os.path.join(path, d)))

    for label, class_name in enumerate(class_names):
        class_path = os.path.join(path, class_name)
        for file in sorted(os.listdir(class_path)):
            if not file.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            img = Image.open(os.path.join(class_path, file))
            group = class_name + "_" + file[:13]

            X.append(preprocessing_img(img, size)); y.append(label); groups.append(group)
            if rng.random() < aug_prob:
                X.append(preprocessing_img(augment_img(img, rng), size)); y.append(label); groups.append(group)

    return np.array(X), np.array(y), class_names, np.array(groups)
