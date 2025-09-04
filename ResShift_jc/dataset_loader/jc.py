from PIL import Image
import os
import sys
import uuid

import os
import sys
from PIL import Image


def create_image_pairs(input_path, output_base_dir, scale_factor=4):
    """
    处理单个图像文件或整个目录中的图像文件，生成HR/LR图像对

    参数:
    input_path: 输入图像文件路径或目录路径
    output_base_dir: 输出基础目录
    scale_factor: 下采样比例 (默认4倍)
    """
    # 支持的图像扩展名
    img_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']

    # 创建HR和LR目录
    hr_dir = os.path.join(output_base_dir, "HR")
    lr_dir = os.path.join(output_base_dir, "LR")
    os.makedirs(hr_dir, exist_ok=True)
    os.makedirs(lr_dir, exist_ok=True)

    # 创建索引文件路径
    index_file = os.path.join(output_base_dir, "image_index.txt")

    # 打开索引文件
    with open(index_file, 'w') as f:
        # 写入索引文件头
        f.write(f"# 图像处理索引 - HR/LR对\n")
        f.write(f"# HR目标尺寸: 1024x512\n")
        f.write(f"# LR目标尺寸: {1024 // scale_factor}x{512 // scale_factor}\n")
        f.write(f"# 下采样比例: {scale_factor}x\n")
        f.write(f"# 格式: HR文件名, LR文件名, 原始图像, 原图X坐标, 原图Y坐标\n")

        # 判断输入是文件还是目录
        if os.path.isfile(input_path):
            # 处理单个文件
            process_single_image(input_path, hr_dir, lr_dir, f, scale_factor)
        elif os.path.isdir(input_path):
            # 处理目录中的所有图像文件
            for filename in os.listdir(input_path):
                if any(filename.lower().endswith(ext) for ext in img_extensions):
                    img_path = os.path.join(input_path, filename)
                    process_single_image(img_path, hr_dir, lr_dir, f, scale_factor)
        else:
            print(f"错误: 输入路径 '{input_path}' 既不是文件也不是目录")

    print(f"\n处理完成!")
    print(f"HR目录: {hr_dir} (1024x512)")
    print(f"LR目录: {lr_dir} ({1024 // scale_factor}x{512 // scale_factor})")
    print(f"索引文件: {index_file}")


def process_single_image(img_path, hr_dir, lr_dir, index_file, scale_factor):
    """
    处理单个图像文件，生成HR/LR图像对
    """
    try:
        img = Image.open(img_path)
        orig_width, orig_height = img.size
        img_name = os.path.splitext(os.path.basename(img_path))[0]  # 获取不带扩展名的文件名

        # 直接使用原始文件名添加后缀
        hr_filename = f"{img_name}.png"
        lr_filename = f"{img_name}.png"

        # 转换为RGB（处理可能存在的RGBA或灰度图）
        if img.mode != 'RGB':
            img = img.convert('RGB')

        # 创建HR图像：直接拉伸到1024x512大小
        hr_img = img.resize((1024, 512), Image.BICUBIC)
        hr_img.save(os.path.join(hr_dir, hr_filename))

        # 创建对应的LR图像：下采样
        lr_size = (1024 // scale_factor, 512 // scale_factor)
        lr_img = hr_img.resize(lr_size, Image.BICUBIC)
        lr_img.save(os.path.join(lr_dir, lr_filename))

        # 写入索引
        index_file.write(f"{hr_filename}, {lr_filename}, {os.path.basename(img_path)}, 0, 0\n")

        print(
            f"处理图像: {os.path.basename(img_path)} ({orig_width}x{orig_height}) → HR:1024x512, LR:{lr_size[0]}x{lr_size[1]}")

    except Exception as e:
        print(f"处理图像 {img_path} 时出错: {str(e)}")


# 使用示例
if __name__ == "__main__":
    # 设置默认路径
    input_path = r'/media/hjw/Lexar/ResShift/ResShift_jc/data/images'
    output_base_dir = r'/media/hjw/Lexar/ResShift/ResShift_jc/data'

    # 从命令行获取参数（如果有）
    if len(sys.argv) > 1:
        input_path = sys.argv[1]
    if len(sys.argv) > 2:
        output_base_dir = sys.argv[2]

    # 设置默认参数
    scale_factor = 4
    if len(sys.argv) > 3:
        scale_factor = int(sys.argv[3])

    create_image_pairs(input_path, output_base_dir, scale_factor)

# import os
# import argparse
# from PIL import Image
# import numpy as np
#
#
# def process_images(input_dir, output_dir):
#     """
#     处理图像并直接调整为512x512大小，生成HR/LR对
#
#     参数:
#         input_dir: 输入图像目录
#         output_dir: 输出目录
#     """
#     # 创建输出目录结构
#     hr_dir = os.path.join(output_dir, 'HR')
#     lr_dir = os.path.join(output_dir, 'LR')
#     os.makedirs(hr_dir, exist_ok=True)
#     os.makedirs(lr_dir, exist_ok=True)
#
#     # 记录文件路径
#     record_file = os.path.join(output_dir, 'image_index.txt')
#
#     # 支持的图片格式
#     valid_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
#
#     # 获取输入目录中的所有图片文件
#     image_files = [f for f in os.listdir(input_dir)
#                    if f.lower().endswith(valid_exts)]
#
#     with open(record_file, 'w') as record:
#         # 写入文件头信息
#         record.write("# 图像处理索引 - HR/LR对\n")
#         record.write("# 目标尺寸: 512x512\n")
#         record.write("# 下采样比例: 4x\n")
#         record.write("# 格式: HR文件名, LR文件名, 原始图像, 原图坐标, 原图坐标\n")
#
#         for img_file in image_files:
#             img_path = os.path.join(input_dir, img_file)
#
#             try:
#                 # 打开原始图像
#                 with Image.open(img_path) as img:
#                     original_size = img.size
#
#                     # 转换为RGB（处理可能存在的RGBA或灰度图）
#                     if img.mode != 'RGB':
#                         img = img.convert('RGB')
#
#                     # 生成文件名基础部分
#                     base_name = os.path.splitext(img_file)[0]
#
#                     # 生成唯一标识符
#                     unique_str = f"{hash(img_file) & 0xFFFFFFF:07x}"[:7]
#
#                     # 生成文件名
#                     hr_filename = f"{base_name}_{unique_str}_HR.png"
#                     lr_filename = f"{base_name}_{unique_str}_LR.png"
#
#                     # 生成HR图像：直接调整为512x512
#                     hr_img = resize_to_512(img)
#
#                     # 生成LR图像：缩小4倍后放大回512x512
#                     lr_img = hr_img.resize((128, 128), Image.BICUBIC)
#                     lr_img = lr_img.resize((512, 512), Image.BICUBIC)
#
#                     # 保存图像
#                     hr_img.save(os.path.join(hr_dir, hr_filename))
#                     lr_img.save(os.path.join(lr_dir, lr_filename))
#
#                     # 写入记录 (格式: HR文件名, LR文件名, 原始图像, 原图坐标, 原图坐标)
#                     record.write(f"{hr_filename}, {lr_filename}, {img_file}, 0, 0\n")
#
#                     print(f"处理完成: {img_file} -> {hr_filename}/{lr_filename}")
#
#             except Exception as e:
#                 print(f"处理 {img_file} 时出错: {str(e)}")
#
#     print(f"\n处理完成! 共处理 {len(image_files)} 张图片")
#     print(f"HR图像保存在: {hr_dir}")
#     print(f"LR图像保存在: {lr_dir}")
#     print(f"记录文件保存在: {record_file}")
#
#
# def resize_to_512(img):
#     """将图像调整为512x512大小，保持比例并填充"""
#     target_size = (512, 512)
#
#     # 计算调整比例
#     ratio = min(target_size[0] / img.width, target_size[1] / img.height)
#     new_size = (int(img.width * ratio), int(img.height * ratio))
#
#     # 调整图像大小
#     img = img.resize(new_size, Image.LANCZOS)
#
#     # 创建新图像并粘贴
#     new_img = Image.new('RGB', target_size, (0, 0, 0))
#     offset = ((target_size[0] - new_size[0]) // 2,
#               (target_size[1] - new_size[1]) // 2)
#     new_img.paste(img, offset)
#
#     return new_img
#
#
# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description='图像超分辨率处理工具')
#     parser.add_argument('--input', type=str,  default='D:\电科院项目\VisDrone2019-DET-val\images' ,
#                         help='输入图像目录路径')
#     parser.add_argument('--output', type=str, default='D:\电科院项目\VisDrone2019-DET-val' ,
#                         help='输出目录路径')
#
#     args = parser.parse_args()
#
#     process_images(args.input, args.output)

# from PIL import Image
# import os
# import sys
# import uuid
#
#
# def create_image_pairs(input_path, output_base_dir, scale_factor=4):
#     """
#     处理单个图像文件或整个目录中的图像文件，生成HR/LR图像对
#
#     参数:
#     input_path: 输入图像文件路径或目录路径
#     output_base_dir: 输出基础目录
#     scale_factor: 下采样比例 (默认4倍)
#     """
#     # 支持的图像扩展名
#     img_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']
#
#     # 创建HR和LR目录
#     hr_dir = os.path.join(output_base_dir, "HR")
#     lr_dir = os.path.join(output_base_dir, "LR")
#     os.makedirs(hr_dir, exist_ok=True)
#     os.makedirs(lr_dir, exist_ok=True)
#
#     # 创建索引文件路径
#     index_file = os.path.join(output_base_dir, "image_index.txt")
#
#     # 打开索引文件
#     with open(index_file, 'w') as f:
#         # 写入索引文件头
#         f.write(f"# 图像处理索引 - HR/LR对\n")
#         f.write(f"# HR目标尺寸: 512x512\n")
#         f.write(f"# LR目标尺寸: {512//scale_factor}x{512//scale_factor}\n")
#         f.write(f"# 下采样比例: {scale_factor}x\n")
#         f.write(f"# 格式: HR文件名, LR文件名, 原始图像, 原图X坐标, 原图Y坐标\n")
#
#         # 判断输入是文件还是目录
#         if os.path.isfile(input_path):
#             # 处理单个文件
#             process_single_image(input_path, hr_dir, lr_dir, f, scale_factor)
#         elif os.path.isdir(input_path):
#             # 处理目录中的所有图像文件
#             for filename in os.listdir(input_path):
#                 if any(filename.lower().endswith(ext) for ext in img_extensions):
#                     img_path = os.path.join(input_path, filename)
#                     process_single_image(img_path, hr_dir, lr_dir, f, scale_factor)
#         else:
#             print(f"错误: 输入路径 '{input_path}' 既不是文件也不是目录")
#
#     print(f"\n处理完成!")
#     print(f"HR目录: {hr_dir} (512x512)")
#     print(f"LR目录: {lr_dir} ({512//scale_factor}x{512//scale_factor})")
#     print(f"索引文件: {index_file}")
#
#
# def process_single_image(img_path, hr_dir, lr_dir, index_file, scale_factor):
#     """
#     处理单个图像文件，生成HR/LR图像对
#     """
#     try:
#         img = Image.open(img_path)
#         orig_width, orig_height = img.size
#         img_name = os.path.splitext(os.path.basename(img_path))[0]
#
#         # 转换为RGB（处理可能存在的RGBA或灰度图）
#         if img.mode != 'RGB':
#             img = img.convert('RGB')
#
#         # 生成唯一文件名（避免冲突）
#         unique_id = uuid.uuid4().hex[:8]  # 使用UUID前8位确保唯一性
#         hr_filename = f"{img_name}_{unique_id}_HR.png"
#         lr_filename = f"{img_name}_{unique_id}_LR.png"
#
#         # 创建HR图像：调整到512x512大小（保持比例并填充）
#         hr_img = resize_with_padding(img, (1024, 512))
#         hr_img.save(os.path.join(hr_dir, hr_filename))
#
#         # 创建对应的LR图像：仅下采样，不进行放大
#         lr_size = (1024 // scale_factor, 512 // scale_factor)
#         lr_img = hr_img.resize(lr_size, Image.BICUBIC)
#         lr_img.save(os.path.join(lr_dir, lr_filename))
#
#         # 写入索引
#         index_file.write(f"{hr_filename}, {lr_filename}, {os.path.basename(img_path)}, 0, 0\n")
#
#         print(f"处理图像: {os.path.basename(img_path)} ({orig_width}x{orig_height}) → HR:512x512, LR:{lr_size[0]}x{lr_size[1]}")
#
#     except Exception as e:
#         print(f"处理图像 {img_path} 时出错: {str(e)}")
#
#
# def resize_with_padding(img, target_size, fill_color=(0, 0, 0)):
#     """
#     调整图像大小并保持比例，使用填充使图像居中
#
#     参数:
#         img: PIL图像对象
#         target_size: 目标尺寸 (宽度, 高度)
#         fill_color: 填充颜色 (默认黑色)
#
#     返回:
#         调整大小后的图像
#     """
#     target_w, target_h = target_size
#
#     # 计算缩放比例
#     ratio = min(target_w / img.width, target_h / img.height)
#     new_w = int(img.width * ratio)
#     new_h = int(img.height * ratio)
#
#     # 调整图像大小
#     img = img.resize((new_w, new_h), Image.LANCZOS)
#
#     # 创建新图像并粘贴
#     new_img = Image.new('RGB', (target_w, target_h), fill_color)
#     offset = ((target_w - new_w) // 2, (target_h - new_h) // 2)
#     new_img.paste(img, offset)
#
#     return new_img
#
#
# # 使用示例
# if __name__ == "__main__":
#     input_path = r'D:\电科院项目\VisDrone2019-DET-val\images'
#     output_base_dir = r'D:\电科院项目\VisDrone2019-DET-val'
#
#     # 设置默认参数
#     scale_factor = 4
#
#     # 从命令行获取可选参数
#     if len(sys.argv) > 3:
#         scale_factor = int(sys.argv[3])
#
#     create_image_pairs(input_path, output_base_dir, scale_factor)