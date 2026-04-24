# 照片定位小程序

一个基于 PyTorch 的照片定位小程序，可以根据照片内容预测拍摄位置。实验版。

## 功能特点

- **图像地理定位**：使用 GeoCLIP 模型根据照片内容预测拍摄位置
- **批量处理**：支持单张图片定位和批量图片处理
- **离线反向地理编码**：将 GPS 坐标转换为国家/城市/行政区域信息
- **GPU 加速**：支持 CUDA GPU 加速，提升处理速度
- **轻量级模型**：使用 CLIP ViT-B/32 模型（约 337MB，远小于 1B 参数），适合边缘设备部署

## 技术栈

| 技术/库              | 用途         | 版本要求             | 说明             |
| ----------------- | ---------- | ---------------- | -------------- |
| PyTorch           | 深度学习框架     | >=1.9.0          | 必需             |
| transformers      | 模型处理       | >=4.20.0, <5.0.0 | 必需，GeoCLIP 依赖  |
| GeoCLIP           | 图像地理定位模型   | >=1.0.0          | 必需             |
| reverse\_geocoder | 反向地理编码（首选） | >=1.5.0          | 离线，纯 Python，推荐 |
| geopy             | 反向地理编码（备选） | >=2.0.0          | 在线服务，需要网络      |
| Pillow            | 图像处理       | >=8.0.0          | 必需             |
| NumPy             | 数值计算       | >=1.19.0         | 必需             |

**反向地理编码后端说明**：

- 程序会自动检测并使用可用的后端，优先级为：`reverse_geocoder_whl` > `reverse_geocoder` > `geopy`
- 如果都不可用，程序仍可运行，但只能显示 GPS 坐标，无法显示国家/城市名称

**重要：transformers 版本兼容性**：

- 由于 GeoCLIP 库与 transformers 5.x 存在兼容性问题，我们推荐使用 transformers 4.x 版本
- `requirements.txt` 中已指定版本约束：`transformers>=4.20.0,<5.0.0`
- 如果您已经安装了 transformers 5.x，程序会自动应用兼容性补丁（monkey patch）
- 建议：如果遇到问题，请降级到 transformers 4.x 版本：`pip install "transformers>=4.20.0,<5.0.0"`

## 安装指南

### 1. 环境要求

- Python 3.7+
- pip 包管理器
- （可选）CUDA 支持的 GPU 和驱动

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

或者手动安装各个依赖：

```bash
# 核心依赖（必需）
pip install torch>=1.9.0 torchvision>=0.10.0 pillow>=8.0.0 numpy>=1.19.0
pip install geoclip>=1.0.0

# 反向地理编码（推荐安装至少一个）
# 选项1：reverse_geocoder（离线，纯 Python，推荐）
pip install reverse_geocoder>=1.5.0

# 选项2：geopy（在线服务，需要网络）
pip install geopy>=2.0.0
```

**注意**：

1. 首次运行时会自动下载 GeoCLIP 模型权重（约 337MB），请确保网络连接正常。
2. 建议安装 `reverse_geocoder`（纯 Python，无需编译，离线可用）。

## 使用方法

### 1. 准备图片

将需要定位的图片放入 `images` 文件夹中，或者使用任意路径的图片。

支持的图片格式：`.jpg`, `.jpeg`, `.png`, `.bmp`, `.gif`, `.webp`

### 2. 命令行使用

#### 单张图片定位

```bash
python photo_locator.py --image path/to/your/image.jpg
```

#### 批量图片定位

```bash
python photo_locator.py --dir path/to/your/images/
```

#### 使用默认图片文件夹

如果 `images` 文件夹存在且包含图片，直接运行：

```bash
python photo_locator.py
```

#### 高级选项

- `--top_k`: 返回前 K 个预测结果（默认值：5）
- `--no_gpu`: 不使用 GPU 加速

示例：

```bash
# 返回前 3 个预测结果，不使用 GPU
python photo_locator.py --image test.jpg --top_k 3 --no_gpu
```

### 3. 编程使用

#### 单张图片定位

```python
from photo_locator import PhotoLocator

# 初始化定位器
locator = PhotoLocator(use_gpu=True)

# 预测单张图片
predictions = locator.predict_single("path/to/image.jpg", top_k=5)

# 打印结果
locator.print_results("image.jpg", predictions)

# 获取结果数据
for pred in predictions:
    print(f"排名: {pred['rank']}")
    print(f"置信度: {pred['probability']:.4f}")
    print(f"国家: {pred['country']}")
    print(f"城市: {pred['city']}")
    print(f"坐标: ({pred['latitude']:.6f}, {pred['longitude']:.6f})")
```

#### 批量图片定位

```python
from photo_locator import PhotoLocator

# 初始化定位器
locator = PhotoLocator(use_gpu=True)

# 批量预测
results = locator.predict_batch("path/to/images/", top_k=5)

# 处理结果
for image_name, predictions in results.items():
    if predictions:
        locator.print_results(image_name, predictions)
```

## 输出示例

运行程序后，您将看到类似以下的输出：

```
============================================================
照片定位小程序
基于 GeoCLIP 模型 (CLIP ViT-B/32, ~337MB)
============================================================
设备: cuda
PyTorch 版本: 2.2.0
正在加载 GeoCLIP 模型...
模型信息: 基于 CLIP ViT-B/32 (约 337MB, 远小于 1B 参数)
首次运行时会自动下载模型权重，请耐心等待...
✓ 模型加载成功！

============================================================
图片: IMG_0142.jpg
============================================================
[预测 1] 置信度: 0.1234 | 位置: 中国-北京 | 坐标: (39.904214, 116.407413)
[预测 2] 置信度: 0.0987 | 位置: 中国-上海 | 坐标: (31.230416, 121.473701)
[预测 3] 置信度: 0.0765 | 位置: 中国-广东 | 坐标: (23.129110, 113.264385)
[预测 4] 置信度: 0.0654 | 位置: 美国-加利福尼亚 | 坐标: (36.778261, -119.417932)
[预测 5] 置信度: 0.0543 | 位置: 日本-东京 | 坐标: (35.676192, 139.650311)

★ 最可能位置: 中国-北京
============================================================
```

## 预测结果说明

每个预测结果包含以下字段：

| 字段             | 类型    | 说明                 |
| -------------- | ----- | ------------------ |
| `rank`         | int   | 预测排名（从 1 开始）       |
| `probability`  | float | 置信度（0.0-1.0 之间）    |
| `country`      | str   | 国家名称               |
| `country_code` | str   | 国家代码（如 CN, US, JP） |
| `city`         | str   | 城市名称               |
| `admin1`       | str   | 一级行政区域（如省/州）       |
| `admin2`       | str   | 二级行政区域             |
| `latitude`     | float | 纬度                 |
| `longitude`    | float | 经度                 |

## 注意事项

1. **模型下载**：首次运行时会自动下载 GeoCLIP 模型权重（约 337MB），请确保网络连接正常且有足够的磁盘空间。
2. **GPU 加速**：建议使用支持 CUDA 的 GPU 以获得更好的性能。如果没有 GPU，程序会自动使用 CPU 运行。
3. **预测精度**：模型预测具有不确定性，置信度越高表示模型越确定。结果仅供参考，不应作为精确定位依据。
4. **图片要求**：
   - 图片内容应包含地理相关的特征（建筑、风景、地标等）
   - 支持常见图片格式（JPG, PNG, BMP, GIF, WebP）
   - 图片尺寸建议不小于 224x224 像素
5. **反向地理编码后端选择**：
   - `reverse_geocoder`：离线运行，纯 Python，无需编译，推荐使用
   - `geopy`：在线服务，需要网络，数据更新但可能较慢
   - 如果都不可用，程序仍可运行，但只能显示 GPS 坐标

## 性能参考

| 硬件配置           | 单张图片处理时间    |
| -------------- | ----------- |
| GPU (RTX 3090) | \~0.1-0.2 秒 |
| CPU (Intel i7) | \~0.5-1 秒   |

**反向地理编码速度比较**：

- `reverse_geocoder`：离线，极快（毫秒级）
- `geopy`：在线，较慢（取决于网络，通常 1-3 秒/次）

## 常见问题

### Q1: 如何检查 GPU 是否可用？

```python
import torch
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU")
```

### Q2: 模型下载失败怎么办？

检查网络连接，或者尝试手动下载模型并放置到正确的路径。GeoCLIP 会使用 `torch.hub` 自动缓存模型。

### Q3: 如何提高预测准确性？

- 使用更高质量的图片
- 确保图片内容包含明显的地理特征
- 查看多个预测结果，置信度高的结果更可靠

### Q4: 支持哪些国家和地区？

全球 258 个国家和地区，包括：

- 中国、美国、日本、韩国等主要国家
- 欧洲、美洲、非洲、大洋洲等地区

### Q5: 为什么安装时出现 "Microsoft Visual C++ 14.0 or greater is required" 错误？

这是因为旧版本使用了 `reverse-geocoder-whl` 包，它需要编译 C 扩展。

**解决方案**：

1. 我们已将依赖更新为 `reverse_geocoder`（纯 Python 版本，无需编译）
2. 运行 `pip install -r requirements.txt` 即可
3. 如果仍有问题，可以单独安装：`pip install reverse_geocoder` 或 `pip install geopy`

### Q6: 可以离线使用吗？

是的，如果安装了 `reverse_geocoder` 包：

- GeoCLIP 模型首次下载后可以离线使用
- `reverse_geocoder` 是离线的，无需网络
- 只有 `geopy` 需要网络连接

### Q7: 为什么出现 "linear(): argument 'input' (position 1) must be Tensor, not BaseModelOutputWithPooling" 错误？

这是 **transformers 5.x 版本的破坏性变更** 导致的问题：

- 在 **transformers 4.x** 中，`CLIPModel.get_image_features()` 返回的是 `torch.Tensor`
- 在 **transformers 5.x** 中，这些方法返回的是 `BaseModelOutputWithPooling` 对象

**解决方案**：

1. **推荐方案**：降级到 transformers 4.x 版本
   ```bash
   pip install "transformers>=4.20.0,<5.0.0"
   ```
2. **备选方案**：程序已包含自动兼容性补丁
   - 如果检测到 transformers 5.x，程序会自动应用 monkey patch 来修复
   - 但这种方式可能不如降级版本稳定

**注意**：`requirements.txt` 中已指定版本约束，使用 `pip install -r requirements.txt` 会自动安装兼容的版本。

## 项目结构

```
test_location/
├── images/              # 存放测试图片的文件夹
│   ├── IMG_0142.jpg
│   └── IMG_0143.jpg
├── photo_locator.py     # 主程序文件
├── test_demo.py         # 演示脚本
├── requirements.txt     # 依赖文件
└── README.md           # 本使用说明
```

## 相关链接

- [GeoCLIP GitHub](https://github.com/VicenteVivan/geo-clip)
- [PyTorch 官方文档](https://pytorch.org/docs/)
- [CLIP 模型介绍](https://openai.com/research/clip)

## 许可证

本项目仅供学习和研究使用。

***

**提示**：运行 `python test_demo.py` 可以查看项目介绍和演示功能。
