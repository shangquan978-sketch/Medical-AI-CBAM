import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

# ==========================================
# 1. 定义数据集类
# ==========================================
class BUSIDataset(Dataset):

    def __init__(self, root_dir, transform=None):

        self.root_dir = root_dir
        self.transform = transform

        self.images = []
        self.labels = []

        # 类别对应数字
        classes = {
            "normal": 0,
            "benign": 1,
            "malignant": 2
        }


        for class_name, label in classes.items():

            class_path = os.path.join(
                root_dir,
                class_name
            )

            for img_name in os.listdir(class_path):

                # 过滤mask
                if "_mask" in img_name:
                    continue

                img_path = os.path.join(
                    class_path,
                    img_name
                )

                self.images.append(img_path)
                self.labels.append(label)



    def __len__(self):

        return len(self.images)



    def __getitem__(self, index):

        img_path = self.images[index]

        label = self.labels[index]


        image = Image.open(
            img_path
        ).convert("RGB")


        if self.transform:

            image = self.transform(image)


        return image, label


# ==========================================
# 2. 定义 Transforms 
# ==========================================
# 训练集使用的 transform，加数据增强
    train_transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.RandomAffine(degrees=0, translate=(0.1,0.1)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485,0.456,0.406],
            [0.229,0.224,0.225]
        )
    ])
    
    # 验证集/测试集使用的 transform，做缩放和归一化
    val_transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize(
        [0.485,0.456,0.406],
        [0.229,0.224,0.225]
    )
    ])