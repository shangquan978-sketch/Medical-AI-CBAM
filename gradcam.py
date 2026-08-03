import os
import torch
import cv2
import numpy as np
from PIL import Image
from torchvision import transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from models.resnet18 import get_resnet18_cbam

# =====================
# 参数 & 模型加载
# =====================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = get_resnet18_cbam()
model.load_state_dict(
    torch.load("results/best_model_cbam.pth", map_location=device)
)
model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

target_layers = [model.layer4[-1]]
cam = GradCAM(model=model, target_layers=target_layers)

os.makedirs("results", exist_ok=True)


# =====================
# 单张图片的 Grad-CAM 生成函数
# =====================
def generate_gradcam(img_path, save_path):
    img = Image.open(img_path).convert("RGB")

    rgb_img = np.array(img.resize((224, 224))) / 255.0

    input_tensor = transform(img).unsqueeze(0).to(device)

    # 预测
    output = model(input_tensor)
    pred = torch.argmax(output, dim=1)
    print(f"[{img_path}] Prediction: {pred.item()}")

    # Grad-CAM
    grayscale_cam = cam(input_tensor=input_tensor)[0]
    visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

    cv2.imwrite(save_path, cv2.cvtColor(visualization, cv2.COLOR_RGB2BGR))
    print(f"Saved: {save_path}")


# =====================
# 从每个类别文件夹里挑一张图
# =====================
def pick_one_image(folder):
    valid_ext = (".png", ".jpg", ".jpeg", ".bmp")
    files = [f for f in os.listdir(folder) if f.lower().endswith(valid_ext)]
    if not files:
        raise FileNotFoundError(f"{folder} 下没有找到图片")
    return os.path.join(folder, files[0])


# =====================
# 三个类别分别生成
# =====================
categories = {
    "benign": "dataset/benign",
    "malignant": "dataset/malignant",
    "normal": "dataset/normal",
}

for label, folder in categories.items():
    img_path = pick_one_image(folder)
    save_path = f"results/gradcam_{label}.jpg"
    generate_gradcam(img_path, save_path)

print("三张 Grad-CAM 展示图已全部生成!")