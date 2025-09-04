import glob
import cv2
import torch
from torch.utils.data import Dataset, DataLoader, dataloader
import random
import numpy as np
import matplotlib

import os
import pandas as pd
from PIL import Image, ImageFilter
from torchvision import transforms
import matplotlib.pyplot as plt
# from torchvision.datasets import CIFAR10
# from torchvision import transforms


class JCDataset(Dataset):
    """
    超分辨率数据集加载器
    直接读取指定目录下的所有图片作为低分辨率输入
    """

    def __init__(self, lr_dir, transform=None, apply_sharpen=False):
        """
        初始化数据集

        参数:
        lr_dir: 低分辨率图像目录
        transform: 数据增强变换
        apply_sharpen: 是否应用轻度锐化（针对模糊图像）
        """
        self.lr_dir = lr_dir
        self.apply_sharpen = apply_sharpen

        # 获取目录中的所有图片文件
        self.image_files = [f for f in os.listdir(lr_dir) if
                            f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]

        if not self.image_files:
            raise ValueError(f"在目录 {lr_dir} 中没有找到图像文件")

        print(f"找到 {len(self.image_files)} 张低分辨率图像")

        # 默认转换（如果没有提供）
        if transform is None:
            self.transform = transforms.Compose([
                transforms.ToTensor(),
            ])
        else:
            self.transform = transform

    def __len__(self):
        """返回数据集大小"""
        return len(self.image_files)

    def _load_image(self, path):
        """改进的图像加载方法"""
        # 使用PIL以高质量方式加载图像
        img = Image.open(path).convert('RGB')

        # 可选应用轻度锐化
        if self.apply_sharpen:
            img = img.filter(ImageFilter.SHARPEN)

        # 转换为tensor并归一化到[-1,1]范围
        img = self.transform(img) if self.transform else transforms.ToTensor()(img)

        # 更精细的归一化处理
        if img.max() > 1:
            img = img / 255.0
        img = (img - 0.5) / 0.5  # 归一化到[-1,1]

        return img.float()

    def __getitem__(self, idx):
        """获取单个样本"""
        # 获取文件名
        file_name = self.image_files[idx]

        # 构建完整路径
        lr_path = os.path.join(self.lr_dir, file_name)

        # 加载图像
        lq = self._load_image(lr_path)

        # 返回包含图像数据和文件名的字典
        return {
            'lq': lq,
            'path': file_name  # 返回文件名（不含路径）
        }

class SRDataset(Dataset):
    """
    超分辨率数据集加载器
    用于加载HR/LR图像对，优化避免模糊/雾蒙蒙问题
    """

    def __init__(self, index_file, hr_dir, lr_dir, transform=None, test_mode=False, apply_sharpen=False):
        """
        初始化数据集

        参数:
        index_file: 索引文件路径
        hr_dir: HR图像目录
        lr_dir: LR图像目录
        transform: 数据增强变换
        test_mode: 测试模式（禁用数据增强）
        apply_sharpen: 是否应用轻度锐化（针对模糊图像）
        """
        # 读取索引文件（跳过注释行）
        self.index_df = pd.read_csv(index_file, comment='#', header=None,
                                    names=['hr_file', 'lr_file', 'source', 'x', 'y'],
                                    skipinitialspace=True)

        self.hr_dir = hr_dir
        self.lr_dir = lr_dir
        self.test_mode = test_mode
        self.apply_sharpen = apply_sharpen

        # 默认转换（如果没有提供）
        if transform is None:
            self.transform = transforms.Compose([
                transforms.ToTensor(),
            ])
        else:
            self.transform = transform

    def __len__(self):
        """返回数据集大小"""
        return len(self.index_df)

    def _load_image(self, path, is_hr=False):
        """改进的图像加载方法"""
        # 使用PIL以高质量方式加载图像
        img = Image.open(path).convert('RGB')

        # 可选应用轻度锐化（主要对LR图像）
        if self.apply_sharpen and not is_hr:
            img = img.filter(ImageFilter.SHARPEN)

        # 转换为tensor并归一化到[-1,1]范围
        img = self.transform(img) if self.transform else transforms.ToTensor()(img)

        # 更精细的归一化处理
        if img.max() > 1:
            img = img / 255.0
        img = (img - 0.5) / 0.5  # 归一化到[-1,1]

        return img.float()

    def __getitem__(self, idx):
        """获取单个样本"""
        row = self.index_df.iloc[idx]

        # 加载LR图像
        lr_path = os.path.join(self.lr_dir, row.lr_file)
        lq = self._load_image(lr_path, is_hr=False)

        # 加载HR图像
        hr_path = os.path.join(self.hr_dir, row.hr_file)
        gt = self._load_image(hr_path, is_hr=True)

        return {'gt': gt, 'lq': lq}

class DataloaderSimpleTest(Dataset):
    """
    输出维度[b, c, h, w]，颜色 rgb， 图像值域 [-1, 1]
    """
    def __init__(self, opt):
        self.paths = opt['paths']
        self.data_paths = []
        self.sf = opt['sf']
        self.ds = 1.0/(self.sf)
        self.gt_size = 512 # opt['gt_size']
        for path in self.paths:
            self.data_paths.extend(glob.glob(path + '/*.png') + glob.glob(path + '/*.jpg') + glob.glob(path + '/*.JPEG'))

    def __len__(self):
        return len(self.data_paths)

    def __getitem__(self, index):
        img = cv2.imread(self.data_paths[index])
        img = cv2.resize(img, dsize=None, fx=0.5, fy=0.5)
        w,h,_ = img.shape
        i, j  = random.randint(0, (w - 1 - self.gt_size)>0), random.randint(0, (h - 1 - self.gt_size)>0)
        gt = img[256:256+self.gt_size, 512:512+self.gt_size, ::-1]/255.0

        matplotlib.image.imsave(f'/media/hjw/Lexar/ResShift/ResShift_sample/logs/sr_{index}.png', gt)

        lq = cv2.resize(gt, dsize=None, fx=self.ds, fy=self.ds)
        newimg1 = cv2.resize(lq, dsize=None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        newimg1=(255*newimg1).astype(np.uint8)
        newimg1=cv2.cvtColor(newimg1,cv2.COLOR_RGB2BGR)
        newimg2 = newimg1[:,:,::-1]
        # plt.imshow(newimg2)
        matplotlib.image.imsave(f'/media/hjw/Lexar/ResShift/ResShift_sample/logs/bic_{index}.png', newimg2)

        gt = np.transpose(gt, (2, 0, 1))
        lq = np.transpose(lq, (2, 0, 1))

        gt = torch.from_numpy(gt.copy())
        lq = torch.from_numpy(lq.copy())

        gt = (gt-0.5)/0.5
        lq = (lq-0.5)/0.5

        gt = gt.float()
        lq = lq.float()

        return {'gt': gt, 'lq': lq}