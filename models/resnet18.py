import torch.nn as nn
import torchvision.models as models

from models.cbam import CBAM



class ResNet18_CBAM(nn.Module):

    def __init__(self, num_classes=3, use_cbam=True):

        super().__init__()


        backbone=models.resnet18(
            weights="DEFAULT"
        )


        self.stage1=nn.Sequential(

            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2

        )


        # layer2输出128通道
        self.cbam = CBAM(channels=128) if use_cbam else nn.Identity()


        self.layer3=backbone.layer3

        self.layer4=backbone.layer4


        self.avgpool=backbone.avgpool


        self.fc=nn.Linear(

            512,

            num_classes

        )


    def forward(self,x):


        x=self.stage1(x)


        x=self.cbam(x)


        x=self.layer3(x)


        x=self.layer4(x)


        x=self.avgpool(x)


        x=x.view(
            x.size(0),
            -1
        )


        x=self.fc(x)


        return x



def get_resnet18_cbam(num_classes=3, use_cbam=True):

    return ResNet18_CBAM(
        num_classes,
        use_cbam=use_cbam,
    )
