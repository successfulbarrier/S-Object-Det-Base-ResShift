import argparse
from omegaconf import OmegaConf

# from model.model_ResShift import ResShiftTrainer
import os
import torch

parser = argparse.ArgumentParser(description="sr jc")
parser.add_argument("--input_dir", type=str, default='/media/hjw/D_Project/LHT/code/yolov11/ResShift_jc/data/LR',
                    help="path to input")
parser.add_argument("--output_dir", type=str, default='/media/hjw/D_Project/datasets/VisDrone/val_HR2/images',
                    help="path to output")
arg = parser.parse_args()

if __name__ == "__main__":
    from model.ResShift_model import ResShiftTrainer
    path = "ResShift_jc/config/realsr_swinunet_realesrgan256_journal_simple.yaml"
    configs = OmegaConf.load(path)
    Trainer = ResShiftTrainer(configs=configs)
    Trainer.evaluate() ##测试模型推理
    # Trainer.train()  ##重新训练模型



