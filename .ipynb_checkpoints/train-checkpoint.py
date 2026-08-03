import torch
import torch.nn as nn

from torch.utils.data import DataLoader

from torchvision import transforms

from dataset import BUSIDataset

from models.resnet18 import get_resnet18_cbam



# =====================
# 参数
# =====================

BATCH_SIZE = 16
EPOCHS = 50
LR = 0.0003



device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


print("Device:",device)



# =====================
# 数据增强
# =====================

transform = transforms.Compose([

    transforms.Resize(
        (224,224)
    ),

    transforms.RandomHorizontalFlip(),

    transforms.RandomRotation(10),

    transforms.RandomAffine(
        degrees=0,
        translate=(0.05,0.05)
    ),

    transforms.ToTensor(),

    transforms.Normalize(

        [0.485,0.456,0.406],

        [0.229,0.224,0.225]

    )

])



# =====================
# Dataset
# =====================

dataset = BUSIDataset(
    "dataset",
    transform
)


train_dataset=torch.load(
    "train_dataset.pth",
     weights_only=False
)

val_dataset=torch.load(
    "val_dataset.pth",
     weights_only=False
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)


val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)



print(
    "Train:",
    len(train_dataset)
)

print(
    "Val:",
    len(val_dataset)
)



# =====================
# Model
# =====================


model = get_resnet18_cbam()

model.to(device)


class_weights = torch.tensor(
    [2.0,1.0,1.3]
).to(device)

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)


optimizer = torch.optim.Adam(

    model.parameters(),

    lr=LR,

    weight_decay=1e-4

)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='max',
    factor=0.5,
    patience=5
)



best_acc = 0
patience = 10
counter = 0
train_losses = []
train_accs = []
val_accs = []


# =====================
# Training
# =====================


for epoch in range(EPOCHS):


    model.train()


    total_loss = 0


    for images,labels in train_loader:


        images = images.to(device)

        labels = labels.to(device)


        optimizer.zero_grad()


        outputs = model(images)


        loss = criterion(
            outputs,
            labels
        )


        loss.backward()


        optimizer.step()


        total_loss += loss.item()



    # validation

    model.eval()


    correct = 0

    total = 0


    with torch.no_grad():


        for images,labels in val_loader:


            images=images.to(device)

            labels=labels.to(device)


            outputs=model(images)


            _,pred=torch.max(
                outputs,
                1
            )


            total += labels.size(0)

            correct += (
                pred==labels
            ).sum().item()



    acc = correct/total

    epoch_loss = total_loss / len(train_loader)

    train_losses.append(epoch_loss)
    
    train_accs.append(acc)
    
    val_accs.append(acc)


    print(
        f"Epoch {epoch+1}/{EPOCHS}",
        "Loss:",
        total_loss,
        "Acc:",
        acc
    )

    scheduler.step(acc)

    #增加Early Stopping防止过拟合
    if acc > best_acc:
    
        best_acc = acc
    
        counter = 0
    
        # 保存当前最佳模型
        torch.save(
            model.state_dict(),
            "results/best_model_cbam.pth"
        )
    
        print("Best model saved!")
    
    
    else:
    
        counter += 1
    
    
    if counter >= patience:
    
        print("Early stopping")
    
        break


print(
    "Best Accuracy:",
    best_acc
)

import matplotlib.pyplot as plt


plt.figure(figsize=(8,5))

plt.plot(
    train_losses,
    label="Loss"
)

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.title(
    "Training Loss Curve"
)

plt.legend()

plt.savefig(
    "results/training_loss.png",
    dpi=300
)

plt.close()



plt.figure(figsize=(8,5))


plt.plot(
    train_accs,
    label="Accuracy"
)


plt.xlabel(
    "Epoch"
)

plt.ylabel(
    "Accuracy"
)


plt.title(
    "Training Accuracy Curve"
)


plt.legend()


plt.savefig(
    "results/training_accuracy.png",
    dpi=300
)


plt.close()