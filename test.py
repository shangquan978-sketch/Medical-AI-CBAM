import torch
import torch.nn as nn

from torch.utils.data import DataLoader, random_split
from torchvision import transforms

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt

from dataset import BUSIDataset
from models.resnet18 import get_resnet18_cbam



device=torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


transform=transforms.Compose([

    transforms.Resize((224,224)),

    transforms.ToTensor(),

    transforms.Normalize(

        [0.485,0.456,0.406],

        [0.229,0.224,0.225]

    )
])


test_dataset=torch.load(
    "test_dataset.pth",
     weights_only=False
)



test_loader=DataLoader(

    test_dataset,

    batch_size=16

)



model=get_resnet18_cbam()

model.load_state_dict(

    torch.load(
        "results/best_model_cbam.pth",
        map_location=device
    )

)


model.to(device)

model.eval()



preds=[]

labels=[]



with torch.no_grad():

    for images,y in test_loader:


        images=images.to(device)


        output=model(images)


        _,pred=torch.max(
            output,
            1
        )


        preds.extend(
            pred.cpu().numpy()
        )

        labels.extend(
            y.numpy()
        )



target_names=[

    "normal",

    "benign",

    "malignant"

]


# =====================
# 分类报告
# =====================


report = classification_report(

    labels,

    preds,

    target_names=target_names

)


print(report)



with open(

    "results/classification_report.txt",

    "w",

    encoding="utf-8"

) as f:

    f.write(report)



# =====================
# 混淆矩阵
# =====================


cm = confusion_matrix(

    labels,

    preds

)


print(cm)



disp = ConfusionMatrixDisplay(

    confusion_matrix=cm,

    display_labels=target_names

)


disp.plot()


plt.title(

    "ResNet18-CBAM Confusion Matrix"

)


plt.savefig(

    "results/confusion_matrix.png",

    dpi=300,

    bbox_inches="tight"

)


plt.close()



print(
    "Results saved!"
)