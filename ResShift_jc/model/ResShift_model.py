import os
from copy import deepcopy
import numpy as np
import torch
import tqdm
import math
import cv2
import torch.nn.functional as F
import torchvision as thv
from torchvision.utils import save_image
from Diffusion.Diffusion_ResShift import DiffusionResShift
from ldm.models.autoencoder import VQModelTorch
from arch.unet import UNetModelSwin
from dataset_loader.dataloader import DataloaderSimpleTest, SRDataset, JCDataset
from torch.utils.data import DataLoader

import matplotlib.pyplot as plt

from main import arg
from os.path import basename, splitext
from torch.utils.tensorboard import SummaryWriter
writer=SummaryWriter('logs')

class ResShiftTrainer:
    def __init__(self, configs):
        self.configs = configs
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.epochs = self.configs.train['epochs']
        self.num_timesteps = self.configs.diffusion.params.get("steps")
        self.diffusion_sf = self.configs.diffusion.params.get("sf")
        self.diffusion_scale_factor = self.configs.diffusion.params.get("scale_factor")

        self.train_dataloader = self.build_training_dataloader()
        self.val_dataloader = self.build_val_dataloader()
        self.build_model()
        self.build_diffusion_model()
        self.setup_optimization()

    def setup_optimization(self):
        # self.optimizer = torch.optim.Adam(self.unet_model.parameters(), lr=self.configs.train.get('lr'))
        self.optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, self.unet_model.parameters()), lr=self.configs.train.get('lr'))


    def build_model(self):
        params = self.configs.model.get('params', dict)
        unet_model = UNetModelSwin(**params)
        unet_model.cuda()
        if self.configs.model.ckpt_path is not None:
            state = torch.load(self.configs.model.ckpt_path, map_location=f"cuda:0")
            if 'state_dict' in state:
                state = state['state_dict']
            reload_model(unet_model, state)
        self.unet_model = unet_model


        if self.configs.autoencoder is not None:
            print('using autoencoder')
            params_autoencoder = self.configs.autoencoder.get('params', dict)
            autoencoder = VQModelTorch(**params_autoencoder)
            autoencoder.cuda()

            state = torch.load(self.configs.autoencoder.ckpt_path, map_location=f"cuda:0")
            if 'state_dict' in state:
                state = state['state_dict']
            reload_model(autoencoder, state)

            self.freeze_model(autoencoder)
            autoencoder.eval()
            self.autoencoder = autoencoder
        else:
            self.autoencoder = None


    def build_diffusion_model(self):
        diffusion_opt = self.configs.get('diffusion', dict)
        self.DiffusionResShift_Model = DiffusionResShift(diffusion_opt)



    def build_training_dataloader(self):
        opt = {}
        opt['paths'] = self.configs.data.train.params['dir_paths']
        opt['sf'] = self.configs.diffusion.params.get("sf")
        opt['gt_size'] = self.configs.data.train.params.get('gt_size')
        batch_size = self.configs.train.get('batch')[0]
        num_workers = self.configs.train.get('num_workers')
        base_dir = 'ResShift_jc/data'  # 之前生成的输出目录
        index_file = os.path.join(base_dir, "image_index.txt")
        hr_dir = os.path.join(base_dir, "HR")
        lr_dir = os.path.join(base_dir, "LR")
        full_dataset = SRDataset(index_file, hr_dir, lr_dir, transform=None)  # 初始使用基本转换)
        return DataLoader(full_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    def build_val_dataloader(self):
        opt = {}
        opt['paths'] = self.configs.data.val.params['dir_paths']
        opt['sf'] = self.configs.diffusion.params.get("sf")
        opt['gt_size'] = self.configs.data.train.params.get('gt_size')
        batch_size = self.configs.train.get('batch')[1]
        num_workers = self.configs.train.get('num_workers')
        val_dir = arg.input_dir  # 之前生成的输出目录
        # index_file = os.path.join(test_base_dir, "image_index.txt")
        # hr_dir = os.path.join(test_base_dir, "HR")
        # lr_dir = os.path.join(test_base_dir, "LR")
        val_dataset = JCDataset(val_dir, transform=None , apply_sharpen=False)  # 初始使用基本转换
        return DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    def train_step(self, epoch):
        batch = -1

        # 获取裁剪的图片总数

        for data in self.train_dataloader:
            batch += 1
            # print('gt',data['lq'].shape)
            current_batchsize = data['gt'].shape[0]
            micro_batchsize = self.configs.train.microbatch
            num_grad_accumulate = math.ceil(current_batchsize / micro_batchsize)
            self.optimizer.zero_grad()
            loss_vis = [0 for _ in range(self.num_timesteps)]
            num_loss_vis = [1 for _ in range(self.num_timesteps)]
            for jj in range(0, current_batchsize, micro_batchsize):
                ##数据准备##
                micro_data = {key:value[jj:jj+micro_batchsize,] for key, value in data.items()}
                gt, lq = micro_data['gt'].to(self.device), micro_data['lq'].to(self.device)
                lq_ori = deepcopy(lq)

                if self.autoencoder is not None:
                    with torch.no_grad():
                        if self.diffusion_sf != 1:
                            lq = F.interpolate(lq, scale_factor=self.diffusion_sf, mode='bicubic')
                            gt, lq = self.autoencoder.encode(gt)*self.diffusion_scale_factor, self.autoencoder.encode(lq)*self.diffusion_scale_factor
                        else:
                            gt, lq = self.autoencoder.encode(gt), self.autoencoder.encode(lq)

                tt = torch.randint(
                    0, self.num_timesteps,
                    size=(lq.shape[0],),
                    device=lq.device,
                )
                noise = torch.randn(
                    size= lq.shape,
                    device=lq.device,
                )

                ##网络模型预测##
                x_t = self.DiffusionResShift_Model.forward_addnoise(x_start=gt, y=lq, t=tt, noise=noise)
                # state_dict = torch.load(self.configs.model.ckpt_path, map_location=f"cuda:0")
                # self.model_unet=self.model_unet.load_state_dict(state_dict, strict=False)
                # self.unet_model.load_state_dict(state_dict, strict=False)
                network_output = self.unet_model(self.DiffusionResShift_Model.scale_input_resshift(inputs=x_t, t=tt), timesteps=tt, lq=lq_ori)


                ##计算Losss##
                error = (gt - network_output)**2
                loss = error.mean(dim=list(range(1, len(error.shape))))

                for i in range(len(loss)):
                    loss_vis[tt[i]] += loss[i].item()
                    num_loss_vis[tt[i]] += 1
                loss_vis = [loss_vis[i]/num_loss_vis[i] for i in range(len(loss_vis))]
                loss = torch.mean(loss)/num_grad_accumulate
                writer.add_scalar('train_loss', loss.item(), epoch+1)



                loss.backward()

            self.optimizer.step()


            if batch % self.configs.train.log_freq[0] == 0:
                print(f"Epoch {epoch}, Batch {batch}, Loss {loss.item()}, loss_step:{loss_vis}")

                with open('/media/hjw/Lexar/ResShift/ResShift_sample/model/log/loss.txt', 'a') as f:
                    f.write(f"Epoch {epoch}, Batch {batch}, Loss {loss.item()}, loss_step:{loss_vis}\n")

    def train(self):
        for epoch in range(self.epochs):
            print("Epoch {}/{}".format(self.epochs, epoch))
            self.train_step(epoch)
            if epoch % self.configs.train.log_freq[1] == 0:
                print(f"evaluating epoch {epoch}")
                # self.evaluate()
            if epoch % self.configs.train.log_freq[2] == 0:
                torch.save(self.unet_model.state_dict(), f'/media/hjw/Lexar/ResShift/ResShift_sample/logs/{epoch}.pth')

    # def evaluate(self):
    #     idx = 0  # 全局索引，确保每张图片有唯一编号
    #     for data in self.val_dataloader:
    #         lq = data['lq'].to(self.device)
    #         hr = data['gt']
    #         lq2 = deepcopy(lq)
    #
    #         ##encoder编码
    #         if self.autoencoder is not None:
    #             with torch.no_grad():
    #                 if self.diffusion_sf != 1:
    #                     lq = F.interpolate(lq, scale_factor=self.diffusion_sf, mode='bicubic')
    #                     lq = self.autoencoder.encode(lq) * self.diffusion_scale_factor
    #                 else:
    #                     lq = self.autoencoder.encode(lq)
    #         else:
    #             print('without autoencoder')
    #
    #         indices = list(range(self.num_timesteps))[::-1]
    #         noise = torch.randn_like(lq)
    #         x_t = self.DiffusionResShift_Model.prior_sample(lq, noise)
    #
    #         indices = tqdm.auto.tqdm(indices)
    #         results = []
    #
    #         for t in indices:
    #             tt = torch.tensor([t] * x_t.shape[0], device=x_t.device)
    #             with torch.no_grad():
    #                 x_pred = self.unet_model(self.DiffusionResShift_Model.scale_input_resshift(inputs=x_t, t=tt),
    #                                          timesteps=tt, lq=lq2)
    #                 noise = torch.randn_like(x_pred)
    #                 x_t = self.DiffusionResShift_Model.inverse_denoise(x_start=x_pred, x_t=x_t, t=tt, noise=noise)
    #                 results.append(deepcopy(x_t))
    #
    #         # 解码所有结果
    #         decoded_results = []
    #         for i in range(len(results)):
    #             img = results[i]
    #             if self.autoencoder is not None:
    #                 with torch.no_grad():
    #                     if self.diffusion_sf != 1:
    #                         # 确保缩放因子对称
    #                         img = self.autoencoder.decode(img / self.diffusion_scale_factor)
    #                     else:
    #                         img = self.autoencoder.decode(img)
    #
    #             # 更严格的数值裁剪
    #             img = torch.clamp(img, -1.0, 1.0)
    #             decoded_results.append(img)
    #
    #         def save_image(tensor, path):
    #             tensor = tensor.float()
    #             tensor = (tensor.clamp(-1, 1) + 1) / 2  # 确保在[0,1]范围
    #             img = tensor.cpu().numpy()
    #             if img.shape[0] == 3:  # C,H,W -> H,W,C
    #                 img = np.transpose(img, (1, 2, 0))
    #             img = (img * 255).astype(np.uint8)  # 转为8位图像
    #             plt.imsave(path, img)
    #
    #         # 保存结果
    #         batch_size = lq2.shape[0]
    #         for j in range(batch_size):
    #             # 保存HR
    #             save_image(hr[j], f'/media/hjw/Lexar/ResShift/jc_data/jc_val/{idx}_hr.png')
    #
    #             # 保存SR结果
    #             for i, res in enumerate(decoded_results):
    #                 if (i + 1) % 4 == 0:  # 按需保存
    #                     save_image(res[j], f'/media/hjw/Lexar/ResShift/jc_data/jc_val/{idx}_sr.png')
    #
    #             idx += 1

    import os
    from os.path import basename, splitext

    def evaluate(self):
        for data in self.val_dataloader:
            lq = data['lq'].to(self.device)
            # 获取原始文件名列表
            file_names = data['path']  # 假设dataloader返回'path'字段包含文件名
            lq2 = deepcopy(lq)

            ## encoder编码
            if self.autoencoder is not None:
                with torch.no_grad():
                    if self.diffusion_sf != 1:
                        lq = F.interpolate(lq, scale_factor=self.diffusion_sf, mode='bicubic')
                        lq = self.autoencoder.encode(lq) * self.diffusion_scale_factor
                    else:
                        lq = self.autoencoder.encode(lq)
            else:
                print('without autoencoder')

            indices = list(range(self.num_timesteps))[::-1]
            noise = torch.randn_like(lq)
            x_t = self.DiffusionResShift_Model.prior_sample(lq, noise)

            indices = tqdm.auto.tqdm(indices)
            results = []

            for t in indices:
                tt = torch.tensor([t] * x_t.shape[0], device=x_t.device)
                with torch.no_grad():
                    x_pred = self.unet_model(self.DiffusionResShift_Model.scale_input_resshift(inputs=x_t, t=tt),
                                             timesteps=tt, lq=lq2)
                    noise = torch.randn_like(x_pred)
                    x_t = self.DiffusionResShift_Model.inverse_denoise(x_start=x_pred, x_t=x_t, t=tt, noise=noise)
                    results.append(deepcopy(x_t))

            # 解码所有结果
            decoded_results = []
            for i in range(len(results)):
                img = results[i]
                if self.autoencoder is not None:
                    with torch.no_grad():
                        if self.diffusion_sf != 1:
                            img = self.autoencoder.decode(img / self.diffusion_scale_factor)
                        else:
                            img = self.autoencoder.decode(img)
                img = torch.clamp(img, -1.0, 1.0)
                decoded_results.append(img)

            def save_image(tensor, path):
                tensor = tensor.float()
                tensor = (tensor.clamp(-1, 1) + 1) / 2
                img = tensor.cpu().numpy()
                if img.shape[0] == 3:
                    img = np.transpose(img, (1, 2, 0))
                img = (img * 255).astype(np.uint8)
                plt.imsave(path, img)

            # 保存结果
            batch_size = lq2.shape[0]
            for j in range(batch_size):
                # 从文件路径中提取基础文件名（不含扩展名）
                base_name = splitext(basename(file_names[j]))[0]

                # 只保存最终的超分结果（最后一个时间步）
                save_dir = arg.output_dir
                img_name = f'{base_name}.png'
                save_path = os.path.join(save_dir, img_name)
                save_image(decoded_results[-1][j], save_path)

    def freeze_model(self, net):
        for params in net.parameters():
            params.requires_grad = False


def reload_model(model, ckpt):
    module_flag = list(ckpt.keys())[0].startswith('module.')
    compile_flag = '_orig_mod' in list(ckpt.keys())[0]

    for source_key, source_value in model.state_dict().items():
        target_key = source_key
        if compile_flag and (not '_orig_mod.' in source_key):
            target_key = '_orig_mod.' + target_key
        if module_flag and (not source_key.startswith('module')):
            target_key = 'module.' + target_key

        assert target_key in ckpt
        source_value.copy_(ckpt[target_key])