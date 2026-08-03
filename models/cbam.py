import torch
import torch.nn as nn


class ChannelAttention(nn.Module):

    def __init__(self, channels, ratio=16):
        super().__init__()

        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        self.max_pool = nn.AdaptiveMaxPool2d(1)


        self.fc = nn.Sequential(

            nn.Linear(channels, channels//ratio),

            nn.ReLU(),

            nn.Linear(channels//ratio, channels)

        )


        self.sigmoid = nn.Sigmoid()



    def forward(self,x):

        b,c,_,_ = x.size()


        avg = self.avg_pool(x).view(b,c)

        max = self.max_pool(x).view(b,c)


        out = self.fc(avg)+self.fc(max)

        out = self.sigmoid(out)

        out = out.view(b,c,1,1)


        return x*out




class SpatialAttention(nn.Module):

    def __init__(self):

        super().__init__()

        self.conv = nn.Conv2d(

            2,

            1,

            kernel_size=7,

            padding=3

        )

        self.sigmoid=nn.Sigmoid()



    def forward(self,x):

        avg=torch.mean(

            x,

            dim=1,

            keepdim=True

        )


        max,_=torch.max(

            x,

            dim=1,

            keepdim=True

        )


        out=torch.cat(

            [avg,max],

            dim=1

        )


        out=self.conv(out)


        return x*self.sigmoid(out)




class CBAM(nn.Module):

    def __init__(self,channels):

        super().__init__()

        self.channel=ChannelAttention(channels)

        self.spatial=SpatialAttention()



    def forward(self,x):

        x=self.channel(x)

        x=self.spatial(x)

        return x