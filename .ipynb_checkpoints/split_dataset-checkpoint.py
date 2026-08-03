import torch
from dataset import BUSIDataset
from torchvision import transforms
from torch.utils.data import random_split


transform = transforms.Compose([

    transforms.Resize((224,224)),

    transforms.ToTensor()

])


dataset = BUSIDataset(
    "dataset",
    transform
)


train_size=int(len(dataset)*0.7)

val_size=int(len(dataset)*0.15)

test_size=len(dataset)-train_size-val_size



generator=torch.Generator().manual_seed(42)


train_dataset,val_dataset,test_dataset=random_split(

    dataset,

    [
        train_size,
        val_size,
        test_size
    ],

    generator=generator

)


torch.save(
    train_dataset,
    "train_dataset.pth"
)

torch.save(
    val_dataset,
    "val_dataset.pth"
)

torch.save(
    test_dataset,
    "test_dataset.pth"
)


print(
    len(train_dataset),
    len(val_dataset),
    len(test_dataset)
)