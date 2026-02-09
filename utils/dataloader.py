import os
import yaml
import cv2
import numpy as np
import torch
from typing import Dict
from PIL import Image
from torch.utils.data.dataset import Dataset

# 导入外部工具函数
from utils.utils import cvtColor, preprocess_input


# -------------------------- 1. 配置读取函数 --------------------------
def read_config(config_path: str) -> Dict:
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件不存在：{config_path}（请检查路径是否正确）")
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        required_sections = ["dataset", "model", "loss"]
        for section in required_sections:
            if section not in config:
                raise KeyError(f"配置文件缺少必要章节：{section}（参考示例配置补充）")
        required_anno_keys = ["train_annotations", "val_annotations", "test_annotations"]
        for key in required_anno_keys:
            if key not in config["dataset"]:
                raise KeyError(f"配置'dataset'章节缺少标注文件路径键：{key}（需补充标注文件路径）")
        return config
    except yaml.YAMLError as e:
        raise ValueError(f"配置文件格式错误（YAML语法）：{str(e)}")


# -------------------------- 2. Deeplab数据集类（修复标注读取问题） --------------------------
class DeeplabDataset(Dataset):
    def __init__(self, annotation_lines, input_shape, num_classes, split, dataset_config,
                 debug=False, debug_print_limit=5, debug_epoch_interval=1, debug_print_interval=20):
        super(DeeplabDataset, self).__init__()
        self.annotation_lines = annotation_lines
        self.length = len(annotation_lines)
        self.input_shape = input_shape  # [h, w]
        self.num_classes = num_classes  # 含背景
        self.split = split
        self.train = (split == 'train')

        # 调试相关配置
        self.debug = debug
        self.debug_print_limit = debug_print_limit
        self.debug_epoch_interval = debug_epoch_interval
        self.debug_print_interval = debug_print_interval
        self.current_epoch = 0

        # 路径配置
        self.image_key = f"{split}_images"
        self.label_key = f"{split}_labels"
        for key in [self.image_key, self.label_key]:
            if key not in dataset_config:
                raise KeyError(f"配置'dataset'章节缺少键：{key}（补充{split}集路径）")
        self.image_dir = dataset_config[self.image_key]
        self.label_dir = dataset_config[self.label_key]

        # 路径验证
        if not os.path.exists(self.image_dir):
            raise NotADirectoryError(f"{split}集图像路径不存在：{self.image_dir}")
        if not os.path.exists(self.label_dir):
            raise NotADirectoryError(f"{split}集标签路径不存在：{self.label_dir}")

        self.supported_image_exts = ['.bmp', '.jpg', '.JPG', '.png', '.PNG', '.jpeg', '.JPEG']
        self.minority_samples = []
        self.ignore_value = self.num_classes  # 边界填充用的忽略值

    def set_current_epoch(self, epoch):
        self.current_epoch = epoch

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        # 解析标注行（核心修复：使用整行内容作为样本名称，不按空格分割）
        annotation_line = self.annotation_lines[index].strip()
        if not annotation_line:
            raise ValueError(f"标注文件第{index + 1}行为空，请清理标注文件")
        name = annotation_line  # 修复点：直接使用整行作为样本名称（不含扩展名）

        # -------------------------- 读取图像 --------------------------
        image_path = None
        for ext in self.supported_image_exts:
            temp_path = os.path.join(self.image_dir, name + ext)
            if os.path.exists(temp_path):
                image_path = temp_path
                break
        if image_path is None:
            raise FileNotFoundError(
                f"在{self.split}集图像路径 {self.image_dir} 中，未找到 {name}（支持格式：{self.supported_image_exts}）"
            )
        try:
            image = Image.open(image_path).convert("RGB")
        except Exception as e:
            raise IOError(f"读取图像 {image_path} 失败：{str(e)}")

        # -------------------------- 读取标签 --------------------------
        label_path = os.path.join(self.label_dir, name + ".png")
        if not os.path.exists(label_path):
            raise FileNotFoundError(f"{self.split}集标签不存在：{label_path}（仅支持PNG）")
        try:
            label = Image.open(label_path)
        except Exception as e:
            raise IOError(f"读取标签 {label_path} 失败：{str(e)}")

        # 处理索引色PNG（P模式）
        if label.mode == "P":
            label_np = np.array(label, dtype=np.uint8)
            if np.any((label_np < 0) | (label_np >= self.num_classes)):
                invalid_values = np.unique(label_np[(label_np < 0) | (label_np >= self.num_classes)])
                raise ValueError(
                    f"标签 {label_path} 含无效索引值 {invalid_values}，预期仅0~{self.num_classes - 1}！"
                )
        else:
            label_np = np.array(label.convert("L"), dtype=np.uint8)
            if not set(np.unique(label_np)).issubset(range(self.num_classes)):
                raise ValueError(
                    f"非索引色标签 {label_path} 含异常像素值 {np.unique(label_np)}，预期仅0~{self.num_classes - 1}！"
                )

        # 转为PIL图像用于增强
        label_pil = Image.fromarray(label_np)

        # -------------------------- 数据增强 --------------------------
        image_aug, label_aug_pil = self.get_random_data(
            image, label_pil, self.input_shape,
            random=self.train,
            has_minority=np.sum((label_np > 0) & (label_np < self.num_classes)) > 0
        )

        # -------------------------- 预处理 --------------------------
        image = np.array(image_aug, dtype=np.float64)
        image = preprocess_input(image)
        image = np.transpose(image, [2, 0, 1])  # [C, H, W]

        label_aug_np = np.array(label_aug_pil, dtype=np.int64)
        label_aug_np[label_aug_np >= self.num_classes] = self.num_classes
        seg_labels = np.eye(self.num_classes + 1)[label_aug_np.reshape(-1)]
        seg_labels = seg_labels.reshape((int(self.input_shape[0]), int(self.input_shape[1]), self.num_classes + 1))

        return image, label_aug_np, seg_labels

    def rand(self, a=0, b=1):
        return np.random.rand() * (b - a) + a

    def get_random_data(self, image, label, input_shape, random=True, has_minority=False):
        image = cvtColor(image)
        iw, ih = image.size
        h, w = input_shape

        # 调整尺寸
        scale = min(w / iw, h / ih)
        nw, nh = int(iw * scale), int(ih * scale)
        image = image.resize((nw, nh), Image.BICUBIC)
        new_image = Image.new('RGB', (w, h), (128, 128, 128))
        new_image.paste(image, ((w - nw) // 2, (h - nh) // 2))

        label = label.resize((nw, nh), Image.NEAREST)
        new_label = Image.new('L', (w, h), self.ignore_value)
        new_label.paste(label, ((w - nw) // 2, (h - nh) // 2))

        if not random:
            return new_image, new_label

        # 水平翻转
        if self.rand() < 0.5:
            image = new_image.transpose(Image.FLIP_LEFT_RIGHT)
            label = new_label.transpose(Image.FLIP_LEFT_RIGHT)
        else:
            image, label = new_image, new_label

        # 旋转增强
        if self.rand() < 0.3:
            center = (w // 2, h // 2)
            rotation = np.random.randint(-5, 6)  # -5到5度随机旋转
            M = cv2.getRotationMatrix2D(center, -rotation, 1)
            
            image_np = np.array(image, dtype=np.uint8)
            image_rot = cv2.warpAffine(
                image_np, M, (w, h),
                flags=cv2.INTER_CUBIC,
                borderValue=(128, 128, 128)
            )
            
            label_np = np.array(label, dtype=np.uint8)
            label_rot = cv2.warpAffine(
                label_np, M, (w, h),
                flags=cv2.INTER_NEAREST,
                borderValue=self.ignore_value
            )
            
            image = Image.fromarray(image_rot)
            label = Image.fromarray(label_rot)

        return image, label


# -------------------------- 3. DataLoader拼接函数 --------------------------
def deeplab_dataset_collate(batch):
    images = []
    labels = []
    seg_labels = []
    for img, lab, seg_lab in batch:
        images.append(img)
        labels.append(lab)
        seg_labels.append(seg_lab)

    images = torch.from_numpy(np.array(images)).type(torch.FloatTensor)
    labels = torch.from_numpy(np.array(labels)).long()
    seg_labels = torch.from_numpy(np.array(seg_labels)).type(torch.FloatTensor)
    return images, labels, seg_labels


# -------------------------- 4. 数据集验证 --------------------------
if __name__ == "__main__":
    CONFIG_PATH = "../SemanticSeg_config.yaml"
    config = read_config(CONFIG_PATH)
    dataset_config = config["dataset"]
    model_config = config["model"]

    TRAIN_ANNO_PATH = dataset_config["train_annotations"]
    VAL_ANNO_PATH = dataset_config["val_annotations"]
    TEST_ANNO_PATH = dataset_config["test_annotations"]


    def load_annotations(anno_path: str) -> list:
        if not os.path.exists(anno_path):
            raise FileNotFoundError(f"标注文件不存在：{anno_path}")
        with open(anno_path, 'r', encoding='utf-8') as f:
            return [line.strip() for line in f if line.strip()]


    # 加载标注
    train_annotations = load_annotations(TRAIN_ANNO_PATH)
    val_annotations = load_annotations(VAL_ANNO_PATH)
    test_annotations = load_annotations(TEST_ANNO_PATH)

    # 创建数据集实例
    train_dataset = DeeplabDataset(
        annotation_lines=train_annotations,
        input_shape=model_config["input_shape"],
        num_classes=model_config["num_classes"],
        split='train',
        dataset_config=dataset_config,
        debug=True
    )
    val_dataset = DeeplabDataset(
        annotation_lines=val_annotations,
        input_shape=model_config["input_shape"],
        num_classes=model_config["num_classes"],
        split='val',
        dataset_config=dataset_config,
        debug=False
    )

    # 模拟多轮训练验证
    for epoch in range(3):
        train_dataset.set_current_epoch(epoch)
        print(f"\n===== 模拟第{epoch}轮训练 =====")
        for idx in range(min(2, len(train_dataset))):
            try:
                train_dataset[idx]
                print(f"样本{idx}读取成功")
            except Exception as e:
                print(f"样本{idx}读取失败：{str(e)}")
