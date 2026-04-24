"""
照片定位演示脚本
运行此脚本之前，请确保:
1. 已安装依赖: pip install -r requirements.txt
2. 在 images 文件夹中放入测试图片
"""

import os
from pathlib import Path
from photo_locator import PhotoLocator


def demo_single_image():
    """演示单张图片定位"""
    print("\n" + "=" * 60)
    print("演示 1: 单张图片定位")
    print("=" * 60)
    
    script_dir = Path(__file__).parent
    image_dir = script_dir / "images"
    
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp'}
    image_files = []
    
    if image_dir.exists():
        for ext in image_extensions:
            image_files.extend(image_dir.glob(f"*{ext}"))
            image_files.extend(image_dir.glob(f"*{ext.upper()}"))
    
    if not image_files:
        print(f"未找到测试图片。请在 {image_dir} 文件夹中放入图片。")
        return
    
    test_image = str(image_files[0])
    print(f"测试图片: {test_image}")
    
    try:
        locator = PhotoLocator(use_gpu=True)
        predictions = locator.predict_single(test_image, top_k=5)
        locator.print_results(Path(test_image).name, predictions)
        
    except ImportError as e:
        print(f"\n错误: {e}")
        print("\n请先安装依赖:")
        print("  pip install geoclip reverse_geocoder geopy pillow torch")
    except Exception as e:
        print(f"发生错误: {e}")


def demo_batch_images():
    """演示批量图片定位"""
    print("\n" + "=" * 60)
    print("演示 2: 批量图片定位")
    print("=" * 60)
    
    script_dir = Path(__file__).parent
    image_dir = script_dir / "images"
    
    if not image_dir.exists():
        print(f"图片文件夹不存在: {image_dir}")
        return
    
    try:
        locator = PhotoLocator(use_gpu=True)
        results = locator.predict_batch(str(image_dir), top_k=3)
        
        for image_name, predictions in results.items():
            if predictions:
                locator.print_results(image_name, predictions)
                
    except ImportError as e:
        print(f"\n错误: {e}")
    except Exception as e:
        print(f"发生错误: {e}")


def show_info():
    """显示项目信息"""
    print("\n" + "=" * 60)
    print("照片定位小程序 - 项目信息")
    print("=" * 60)
    
    print("""
【项目介绍】
这是一个基于 PyTorch 的照片定位小程序，可以根据照片内容预测拍摄位置。

【技术方案】
1. 图像地理定位模型: GeoCLIP
   - 基于 CLIP ViT-B/32 模型
   - 模型大小: 约 337MB (远小于 1B 参数)
   - 适合边缘设备部署
   - 首次运行时会自动下载模型权重

2. 反向地理编码: 支持多种后端（自动选择）
   - reverse_geocoder: 离线运行，纯 Python，无需编译，推荐使用
   - geopy: 在线服务，需要网络，数据更新
   - 如果都不可用，程序仍可运行，但只能显示 GPS 坐标
   - 支持全球 258 个国家和地区

【输出格式】
国家-省级行政区域 (例如: 中国-北京, 美国-加利福尼亚)

【使用方法】
1. 安装依赖:
   pip install -r requirements.txt

2. 准备测试图片:
   将图片放入 images 文件夹

3. 运行程序:
   python photo_locator.py          # 使用默认 images 文件夹
   python photo_locator.py --image test.jpg    # 单张图片
   python photo_locator.py --dir ./images      # 批量处理

【注意事项】
- 首次运行会下载 GeoCLIP 模型权重 (约 337MB)
- 建议使用 GPU 加速 (CUDA)
- 模型预测具有不确定性，仅供参考
- 推荐安装 reverse_geocoder（纯 Python，无需编译）
    """)
    print("=" * 60)


if __name__ == "__main__":
    show_info()
    
    script_dir = Path(__file__).parent
    image_dir = script_dir / "images"
    
    if not image_dir.exists():
        image_dir.mkdir(parents=True)
        print(f"\n已创建图片文件夹: {image_dir}")
        print("请将测试图片放入该文件夹后运行程序。")
    else:
        print(f"\n图片文件夹已存在: {image_dir}")
        
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp'}
        image_files = []
        for ext in image_extensions:
            image_files.extend(image_dir.glob(f"*{ext}"))
            image_files.extend(image_dir.glob(f"*{ext.upper()}"))
        
        if image_files:
            print(f"找到 {len(image_files)} 张图片，开始演示...")
            demo_single_image()
        else:
            print(f"图片文件夹为空，请放入测试图片。")
