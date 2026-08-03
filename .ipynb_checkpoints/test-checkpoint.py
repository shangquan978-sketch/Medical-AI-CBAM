import torch
import torch.nn as nn

from torch.utils.data import DataLoader, random_split
from torchvision import transforms

from sklearn.metrics import classification_report, confusion_matrix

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



dataset=BUSIDataset(
    "dataset",
    transform
)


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



print(

classification_report(

    labels,

    preds,

    target_names=[

        "normal",

        "benign",

        "malignant"

    ]

)

)



print(

confusion_matrix(

    labels,

    preds

)

)