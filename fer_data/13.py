import os
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms, models
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
import warnings
import math
import urllib.request
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
import albumentations as A
from albumentations.pytorch import ToTensorV2

warnings.filterwarnings('ignore')

# 环境配置
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"当前使用设备: {device}")
scaler = GradScaler()  # 混合精度训练

# 标签映射
label_mapping = {
    'Angry': 0, 'Fear': 1, 'Happy': 2, 'Sad': 3, 'Surprise': 4, 'Neutral': 5
}
label_mapping_rev = {v: k for k, v in label_mapping.items()}
num_classes = len(label_mapping)


# ===================== 自动下载OpenCV人脸检测器（无需手动下载） =====================
def get_haarcascade_path():
    """自动获取/下载OpenCV Haar人脸检测级联文件，无需手动下载"""
    # 优先找本地OpenCV内置路径
    cv2_data_paths = [
        cv2.data.haarcascades,
        os.path.join(os.path.dirname(cv2.__file__), 'data'),
        './haarcascades/'
    ]
    cascade_filename = 'haarcascade_frontalface_default.xml'
    cascade_url = 'https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml'

    # 检查本地是否存在
    for path in cv2_data_paths:
        cascade_path = os.path.join(path, cascade_filename)
        if os.path.exists(cascade_path):
            return cascade_path

    # 本地无则自动下载
    os.makedirs('./haarcascades/', exist_ok=True)
    cascade_path = f'./haarcascades/{cascade_filename}'
    print(f"自动下载人脸检测模型到: {cascade_path}")
    urllib.request.urlretrieve(cascade_url, cascade_path)
    return cascade_path


# 初始化人脸检测器（自动获取文件）
CASCADE_PATH = get_haarcascade_path()
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)


# ===================== 1. 人脸对齐适配224×224输入 =====================
def align_face_opencv(img, target_size=(224, 224), padding=0.2):  # 核心修改：64→224
    """
    基于OpenCV Haar检测的轻量级人脸对齐（适配224×224输入）
    :param img: 灰度输入图像
    :param target_size: 目标尺寸（224×224）
    :param padding: 人脸框外扩展比例
    :return: 对齐后的图像
    """
    # 确保是灰度图
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    else:
        gray = img.copy()

    # 直方图均衡化增强检测效果
    gray = cv2.equalizeHist(gray)

    # 检测人脸
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40),  # 适配224尺寸，调大最小检测框
        flags=cv2.CASCADE_SCALE_IMAGE
    )

    # 无检测到人脸时，直接resize并返回
    if len(faces) == 0:
        return cv2.resize(img, target_size)

    # 取最大的人脸框（避免多脸干扰）
    (x, y, w, h) = max(faces, key=lambda rect: rect[2] * rect[3])

    # 扩展人脸框（增加padding，包含更多面部区域）
    x_pad = int(w * padding)
    y_pad = int(h * padding)
    x1 = max(0, x - x_pad)
    y1 = max(0, y - y_pad)
    x2 = min(img.shape[1], x + w + x_pad)
    y2 = min(img.shape[0], y + h + y_pad)

    # 裁剪人脸区域
    face_roi = img[y1:y2, x1:x2]

    # 保持长宽比的resize（避免拉伸）
    h_roi, w_roi = face_roi.shape[:2]
    scale = min(target_size[0] / w_roi, target_size[1] / h_roi)
    new_w = int(w_roi * scale)
    new_h = int(h_roi * scale)
    face_resized = cv2.resize(face_roi, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    # 创建目标画布，居中放置人脸
    aligned_img = np.zeros((target_size[1], target_size[0]), dtype=img.dtype) if len(img.shape) == 2 else \
        np.zeros((target_size[1], target_size[0], 3), dtype=img.dtype)
    offset_x = (target_size[0] - new_w) // 2
    offset_y = (target_size[1] - new_h) // 2
    aligned_img[offset_y:offset_y + new_h, offset_x:offset_x + new_w] = face_resized

    return aligned_img


# ===================== 2. 保留CBAM（适配ResNet34通道） =====================
class CBAM(nn.Module):
    def __init__(self, channel, reduction=16, spatial_kernel=7):
        super(CBAM, self).__init__()
        # 通道注意力
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction),
            nn.ReLU(inplace=False),
            nn.Dropout(0.1),
            nn.Linear(channel // reduction, channel)
        )
        # 空间注意力 + BN增强稳定性
        self.spatial = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=spatial_kernel, padding=spatial_kernel // 2, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.sigmoid = nn.Sigmoid()
        self.bn = nn.BatchNorm2d(channel)  # 输出BN

    def forward(self, x):
        b, c, h, w = x.size()
        # 通道注意力
        avg_out = self.fc(self.avg_pool(x).view(b, c)).view(b, c, 1, 1)
        max_out = self.fc(self.max_pool(x).view(b, c)).view(b, c, 1, 1)
        channel_att = self.sigmoid(avg_out + max_out)
        x = x * channel_att

        # 空间注意力
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial_att = self.spatial(torch.cat([avg_out, max_out], dim=1))
        x = x * spatial_att
        x = self.bn(x)  # 输出BN
        return x


# Mish激活（保留，可选切换）
class Mish(nn.Module):
    def __init__(self):
        super(Mish, self).__init__()

    def forward(self, x):
        return x * torch.tanh(F.softplus(x))


# ===================== 3. 替换为ResNet34 + CBAM（适配224×224） =====================
class ResNet34_CBAM_FER(nn.Module):
    def __init__(self, num_classes=6, pretrained=True):
        super(ResNet34_CBAM_FER, self).__init__()
        # 核心修改：替换为ResNet34预训练骨干
        self.backbone = models.resnet34(pretrained=pretrained)

        # 适配224×224输入：修改第一层卷积（ResNet34原生conv1是7x7 stride=2，适配224输入）
        # 灰度转RGB后是3通道，因此conv1输入通道保持3
        self.backbone.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        # 保留maxpool（ResNet34原生maxpool适配224输入，无需移除）
        # self.backbone.maxpool = nn.Identity()  # 注释掉，恢复原生maxpool

        # 替换激活函数（ReLU更稳定）
        for name, module in self.backbone.named_modules():
            if isinstance(module, nn.ReLU):
                setattr(self.backbone, name.split('.')[-1], nn.ReLU(inplace=False))

        # 嵌入CBAM到每个残差块（ResNet34的layer1-4通道数与ResNet18一致，无需修改）
        for i, layer in enumerate(
                [self.backbone.layer1, self.backbone.layer2, self.backbone.layer3, self.backbone.layer4]):
            ch = 64 * (2 ** i)
            for j, block in enumerate(layer):
                block.add_module(f"cbam_{j}", CBAM(ch))

        # 分类头增强：Dropout + BN + 全连接（适配ResNet34的fc输入维度：512）
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.BatchNorm1d(self.backbone.fc.in_features),  # ResNet34的fc.in_features=512
            nn.Linear(self.backbone.fc.in_features, 256),
            nn.ReLU(inplace=False),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)


# ===================== 4. 新增Mixup增强函数 =====================
def mixup_data(x, y, alpha=0.2, device='cuda'):
    """
    Mixup增强：对batch内的图像和标签做插值
    :param x: 输入图像 (batch, 3, 224, 224)
    :param y: 标签 (batch,)
    :param alpha: Beta分布参数（alpha=0.2是经验最优值）
    :param device: 设备
    :return: 混合后的图像、标签1、标签2、插值系数
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(device)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """
    Mixup对应的损失函数：加权计算两个标签的损失
    """
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# ===================== 5. 数据集适配224×224 =====================
class FastFERDataset(Dataset):
    def __init__(self, image_paths, labels=None, is_test=False, is_training=False):
        self.image_paths = image_paths
        self.labels = labels
        self.is_test = is_test
        self.is_training = is_training

        # 核心修改：增强尺寸改为224×224
        # 训练集增强：CLAHE + 多种随机增强
        self.train_transform = A.Compose([
            A.CLAHE(clip_limit=2.0, p=0.8),  # 自适应直方图均衡
            A.HorizontalFlip(p=0.5),
            A.RandomRotate90(p=0.3),
            A.Rotate(limit=15, border_mode=cv2.BORDER_REPLICATE, p=0.5),
            A.RandomResizedCrop(size=(224, 224), scale=(0.85, 1.0), p=0.4),  # 64→224
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
            A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=15, val_shift_limit=10, p=0.2),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])

        # 验证/测试集增强：仅CLAHE + 归一化
        self.val_transform = A.Compose([
            A.CLAHE(clip_limit=2.0, p=1.0),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])

        # TTA专用变换（测试集）
        self.tta_transform = A.Compose([
            A.CLAHE(clip_limit=2.0, p=1.0),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        # 读取灰度图
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            img = np.zeros((224, 224), dtype=np.uint8)  # 64→224

        # 人脸对齐（目标尺寸224×224）
        img = align_face_opencv(img, target_size=(224, 224))  # 64→224

        # 灰度转RGB（适配ResNet的3通道输入）
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

        if self.is_test:
            # TTA阶段返回原始图 + 文件名
            filename = os.path.basename(img_path)
            return img, filename
        else:
            if self.is_training:
                img = self.train_transform(image=img)['image']
            else:
                img = self.val_transform(image=img)['image']

            label = self.labels[idx]
            return img, torch.tensor(label, dtype=torch.long)


# ===================== 6. 增强版TTA（适配224×224） =====================
def tta_transforms_v2(img_np):
    """增强版TTA：10种变换，适配224×224"""
    transforms_list = []
    # 基础变换
    transforms_list.append(A.Compose([
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])(image=img_np)['image'])

    # 水平翻转
    transforms_list.append(A.Compose([
        A.HorizontalFlip(p=1.0),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])(image=img_np)['image'])

    # 亮度+10%
    transforms_list.append(A.Compose([
        A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0, p=1.0),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])(image=img_np)['image'])

    # 亮度-10%
    transforms_list.append(A.Compose([
        A.RandomBrightnessContrast(brightness_limit=-0.1, contrast_limit=0, p=1.0),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])(image=img_np)['image'])

    # 旋转+10度
    transforms_list.append(A.Compose([
        A.Rotate(limit=10, border_mode=cv2.BORDER_REPLICATE, p=1.0),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])(image=img_np)['image'])

    # 旋转-10度
    transforms_list.append(A.Compose([
        A.Rotate(limit=-10, border_mode=cv2.BORDER_REPLICATE, p=1.0),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])(image=img_np)['image'])

    # 对比度+10%
    transforms_list.append(A.Compose([
        A.RandomBrightnessContrast(brightness_limit=0, contrast_limit=0.1, p=1.0),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])(image=img_np)['image'])

    # 对比度-10%
    transforms_list.append(A.Compose([
        A.RandomBrightnessContrast(brightness_limit=0, contrast_limit=-0.1, p=1.0),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])(image=img_np)['image'])

    # 缩放（裁剪区域占原图95%~100%）
    transforms_list.append(A.Compose([
        A.RandomResizedCrop(size=(224, 224), scale=(0.95, 1.0), p=1.0),  # 64→224
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])(image=img_np)['image'])

    # 缩放（裁剪区域占原图90%~100%）
    transforms_list.append(A.Compose([
        A.RandomResizedCrop(size=(224, 224), scale=(0.9, 1.0), p=1.0),  # 64→224
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])(image=img_np)['image'])

    return transforms_list


def tta_predict_v2(model, img_np, device):
    """加权平均TTA：原始图权重0.4，其他各0.06"""
    tta_imgs = tta_transforms_v2(img_np)
    tta_imgs_batch = torch.stack(tta_imgs).to(device)

    with torch.no_grad():
        logits = model(tta_imgs_batch)

    # 加权平均：原始图权重更高
    weights = torch.tensor([0.4] + [0.06] * 9).to(device)
    avg_logits = torch.sum(logits * weights.unsqueeze(1), dim=0) / weights.sum()
    pred = torch.argmax(avg_logits).cpu().item()
    return pred


# ===================== 7. 工具函数（集成Mixup） =====================
def calculate_class_accuracy(predictions, labels, num_classes):
    class_correct = np.zeros(num_classes)
    class_total = np.zeros(num_classes)
    for pred, label in zip(predictions, labels):
        label = label.cpu().item() if isinstance(label, torch.Tensor) else label
        pred = pred.cpu().item() if isinstance(pred, torch.Tensor) else pred
        class_total[label] += 1
        if pred == label:
            class_correct[label] += 1
    class_accuracy = {i: class_correct[i] / class_total[i] if class_total[i] > 0 else 0.0 for i in range(num_classes)}
    return class_accuracy, class_total


def train_epoch(model, loader, criterion, optimizer, device, epoch, mixup_alpha=0.2):  # 新增mixup_alpha参数
    model.train()
    total_loss, total_correct, total_samples = 0.0, 0, 0
    all_preds, all_labels = [], []

    for images, labels in tqdm(loader, desc=f"Epoch {epoch + 1} 训练中"):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()

        # 核心修改：训练时应用Mixup增强
        if mixup_alpha > 0:
            images, labels_a, labels_b, lam = mixup_data(images, labels, mixup_alpha, device)
        else:
            labels_a = labels_b = labels
            lam = 1.0

        # 混合精度训练
        with autocast():
            outputs = model(images)
            # 计算Mixup损失
            if mixup_alpha > 0:
                loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
            else:
                loss = criterion(outputs, labels)

        # 梯度反向传播
        scaler.scale(loss).backward()
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        # 计算准确率（取lam加权的标签）
        if mixup_alpha > 0:
            total_correct += (lam * (preds == labels_a).sum().item() + (1 - lam) * (preds == labels_b).sum().item())
        else:
            total_correct += (preds == labels).sum().item()
        total_samples += images.size(0)

        # 记录预测和真实标签（非Mixup场景）
        if mixup_alpha == 0:
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples
    # Mixup场景下，类别准确率统计用非Mixup批次（或跳过，这里简化为仅非Mixup时统计）
    if mixup_alpha == 0:
        class_accuracy, class_total = calculate_class_accuracy(all_preds, all_labels, num_classes)
    else:
        class_accuracy, class_total = {i: 0.0 for i in range(num_classes)}, {i: 0 for i in range(num_classes)}
    return avg_loss, accuracy, class_accuracy, class_total


def val_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, total_correct, total_samples = 0.0, 0, 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="验证中"):
            images, labels = images.to(device), labels.to(device)

            with autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            total_correct += (preds == labels).sum().item()
            total_samples += images.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples
    class_accuracy, class_total = calculate_class_accuracy(all_preds, all_labels, num_classes)
    return avg_loss, accuracy, class_accuracy, class_total


def print_class_accuracy(class_accuracy, class_total, phase="训练"):
    print(f"\n{phase}集各类别准确率:")
    print("-" * 60)
    print(f"{'标签':<6} {'表情':<10} {'样本数':<8} {'准确率':<10}")
    print("-" * 60)
    for label_idx in range(num_classes):
        emotion_name = label_mapping_rev[label_idx]
        count = int(class_total[label_idx])
        acc = class_accuracy[label_idx]
        print(f"{label_idx:<6} {emotion_name:<10} {count:<8} {acc:.4f} ({acc * 100:.1f}%)")
    print("-" * 60)


def predict_test_set_with_tta(model, loader, device):
    model.eval()
    all_filenames = []
    all_predictions = []
    print("\n正在预测测试集（启用增强版TTA，共10种增强版本）...")

    with torch.no_grad():
        for img_np, filenames in tqdm(loader, desc="TTA预测中"):
            for i in range(len(img_np)):
                img = img_np[i].cpu().numpy() if torch.is_tensor(img_np) else img_np[i]
                filename = filenames[i]
                pred = tta_predict_v2(model, img, device)
                all_filenames.append(filename)
                all_predictions.append(pred)

    return all_filenames, all_predictions


def stratified_split(dataset, test_size=0.15, random_state=42):
    labels = np.array([dataset.labels[i] for i in range(len(dataset))])
    indices_per_label = {}
    for idx, label in enumerate(labels):
        if label not in indices_per_label:
            indices_per_label[label] = []
        indices_per_label[label].append(idx)

    train_indices = []
    val_indices = []
    np.random.seed(random_state)
    for label in indices_per_label:
        indices = indices_per_label[label]
        np.random.shuffle(indices)
        split_idx = int(len(indices) * (1 - test_size))
        train_indices.extend(indices[:split_idx])
        val_indices.extend(indices[split_idx:])

    np.random.shuffle(train_indices)
    return train_indices, val_indices


# ===================== 8. 主函数（适配ResNet34+Mixup） =====================
def main():
    # 路径配置
    TRAIN_ROOT = r"C:\pythonproject\pythonProject4\fer_data\fer_data\train"
    TEST_ROOT = r"C:\pythonproject\pythonProject4\fer_data\fer_data\test"
    OUTPUT_DIR = r"C:\pythonproject\pythonProject4\fer_data\fer_data"
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("正在加载数据...")
    # 加载训练数据
    train_image_paths = []
    train_labels = []
    for emotion in os.listdir(TRAIN_ROOT):
        emotion_dir = os.path.join(TRAIN_ROOT, emotion)
        if not os.path.isdir(emotion_dir) or emotion not in label_mapping:
            continue
        label = label_mapping[emotion]
        for img_name in os.listdir(emotion_dir):
            img_path = os.path.join(emotion_dir, img_name)
            train_image_paths.append(img_path)
            train_labels.append(label)

    print(f"训练集数据: {len(train_image_paths)} 张图像")

    # 优化类别权重计算（使用sqrt(1/count)更温和）
    label_counts = np.bincount(train_labels, minlength=num_classes)
    print("\n类别样本分布:")
    for i in range(num_classes):
        print(f"{label_mapping_rev[i]}: {label_counts[i]} 张 ({label_counts[i] / len(train_labels) * 100:.1f}%)")

    class_weights = np.sqrt(len(train_labels) / (num_classes * label_counts))
    class_weights = torch.tensor(class_weights, dtype=torch.float).to(device)
    print(f"\n优化后类别权重: {class_weights.cpu().numpy()}")

    # 数据集划分
    full_train_dataset = FastFERDataset(train_image_paths, train_labels, is_training=True)
    train_indices, val_indices = stratified_split(full_train_dataset, test_size=0.15, random_state=42)
    train_dataset = Subset(full_train_dataset, train_indices)
    val_dataset = FastFERDataset(
        [train_image_paths[i] for i in val_indices],
        [train_labels[i] for i in val_indices],
        is_training=False
    )

    # 加载测试集
    test_image_paths = [os.path.join(TEST_ROOT, img_name) for img_name in os.listdir(TEST_ROOT)]
    print(f"\n测试集数据: {len(test_image_paths)} 张图像")
    test_dataset = FastFERDataset(test_image_paths, is_test=True, is_training=False)

    # 核心修改：适配224×224，调小batch size（避免OOM）
    train_batch_size = 32  # 128→32（224×224显存占用更高）
    test_batch_size = 8
    num_workers = 0 if os.name == 'nt' else 4

    train_loader = DataLoader(train_dataset, batch_size=train_batch_size, shuffle=True, num_workers=num_workers,
                              pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=train_batch_size, shuffle=False, num_workers=num_workers,
                            pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=test_batch_size, shuffle=False, num_workers=num_workers,
                             pin_memory=True)

    # 核心修改：初始化ResNet34+CBAM模型
    model = ResNet34_CBAM_FER(num_classes=6, pretrained=True).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n融合模型初始化完成 | 总参数: {total_params:,} | 可训练参数: {trainable_params:,}")

    # 损失函数（优化标签平滑系数）
    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=0.05
    )

    # 优化器
    optimizer = optim.AdamW(
        model.parameters(),
        lr=5e-4,  # ResNet34可适当调小lr，比如3e-4
        weight_decay=5e-4,
        betas=(0.9, 0.999)
    )

    # 学习率调度器
    scheduler = CosineAnnealingWarmRestarts(
        optimizer,
        T_0=10,
        T_mult=2,
        eta_min=1e-6
    )

    # 训练配置优化
    num_epochs = 50
    best_val_acc = 0.0
    best_model_path = os.path.join(OUTPUT_DIR, 'best_resnet34_cbam_fer_mixup.pth')
    patience_counter = 0
    max_patience = 10
    mixup_alpha = 0.2  # Mixup参数（经验最优值）

    print(f"\n开始优化模型训练（{num_epochs}轮，ResNet34+Mixup，混合精度训练）...")
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs} | 当前LR: {optimizer.param_groups[0]['lr']:.6f}")
        print("=" * 80)

        # 核心修改：训练时传入mixup_alpha
        train_loss, train_acc, train_class_acc, train_class_total = train_epoch(model, train_loader, criterion,
                                                                                optimizer, device, epoch, mixup_alpha)
        # 验证
        val_loss, val_acc, val_class_acc, val_class_total = val_epoch(model, val_loader, criterion, device)

        # 学习率调度
        scheduler.step()

        # 打印性能
        print(f"\n【整体性能】")
        print(f"训练 - 损失: {train_loss:.4f}, 准确率: {train_acc:.4f}")
        print(f"验证 - 损失: {val_loss:.4f}, 准确率: {val_acc:.4f}")

        # Mixup训练时跳过训练集类别准确率（无意义），仅打印验证集
        print_class_accuracy(val_class_acc, val_class_total, "验证")

        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_model_path)
            print(f"\n✅ 保存最佳模型（验证准确率: {best_val_acc:.4f}）")
            patience_counter = 0
        else:
            patience_counter += 1
            print(f"\n⏳ 验证准确率未提升（{patience_counter}/{max_patience}）")

        if patience_counter >= max_patience:
            print(f"\n⚠️  早停触发，最佳验证准确率: {best_val_acc:.4f}")
            break

    print(f"\n训练完成！最佳验证准确率: {best_val_acc:.4f}")

    # 加载最佳模型并预测
    model.load_state_dict(torch.load(best_model_path))
    test_filenames, test_preds = predict_test_set_with_tta(model, test_loader, device)

    # 保存预测结果
    submission_df = pd.DataFrame({
        'ID': test_filenames,
        'Emotion': test_preds
    })
    submission_df = submission_df.sort_values('ID').reset_index(drop=True)
    submission_path = os.path.join(OUTPUT_DIR, 'submission_resnet34_cbam_mixup_tta.csv')
    submission_df.to_csv(submission_path, index=False, encoding='utf-8')

    print(f"\n✅ TTA预测结果已保存至: {submission_path}")
    print(f"📊 总计预测: {len(submission_df)} 张测试图像")

    # 预测分布统计
    print(f"\n预测分布统计:")
    for label_idx in range(num_classes):
        count = (submission_df['Emotion'] == label_idx).sum()
        percentage = (count / len(submission_df)) * 100
        print(f"{label_idx} ({label_mapping_rev[label_idx]}): {count} 张 ({percentage:.1f}%)")


if __name__ == '__main__':
    main()