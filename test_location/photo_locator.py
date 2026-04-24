import os
import torch
from PIL import Image
from pathlib import Path
from typing import List, Tuple, Optional

try:
    from geoclip import GeoCLIP
    GEOCLIP_AVAILABLE = True
except ImportError:
    GEOCLIP_AVAILABLE = False
    print("Warning: geoclip not installed. Run 'pip install geoclip' to install.")

GEOCODER_BACKEND = None
GEOCODER_AVAILABLE = False

# 尝试多种反向地理编码后端
# 优先级: reverse_geocoder_whl > reverse_geocoder > geopy

# 1. 尝试 reverse_geocoder_whl（需要编译，最快）
try:
    import reverse_geocoder_whl as rg
    GEOCODER_BACKEND = "reverse_geocoder_whl"
    GEOCODER_AVAILABLE = True
    print("✓ 使用 reverse_geocoder_whl 作为地理编码后端（离线，最快）")
except ImportError:
    pass

# 2. 尝试 reverse_geocoder（纯 Python，离线）
if not GEOCODER_AVAILABLE:
    try:
        import reverse_geocoder as rg
        GEOCODER_BACKEND = "reverse_geocoder"
        GEOCODER_AVAILABLE = True
        print("✓ 使用 reverse_geocoder 作为地理编码后端（离线，纯 Python）")
    except ImportError:
        pass

# 3. 尝试 geopy（需要网络，在线服务）
if not GEOCODER_AVAILABLE:
    try:
        from geopy.geocoders import Nominatim
        GEOCODER_BACKEND = "geopy"
        GEOCODER_AVAILABLE = True
        print("✓ 使用 geopy 作为地理编码后端（需要网络）")
        geolocator = Nominatim(user_agent="photo_locator")
    except ImportError:
        pass

# 如果都不可用，打印警告
if not GEOCODER_AVAILABLE:
    print("警告: 未找到可用的反向地理编码库。")
    print("   - 推荐安装: pip install reverse_geocoder（离线，纯 Python）")
    print("   - 或者: pip install geopy（需要网络）")
    print("   - 程序将继续运行，但只能显示 GPS 坐标，无法显示国家/城市名称。")


class PhotoLocator:
    """
    照片定位器 - 基于图像内容预测拍摄位置
    
    使用 GeoCLIP 模型进行图像地理定位，支持边缘设备（模型 < 1B 参数）
    """
    
    COUNTRY_NAMES = {
        'AD': '安道尔', 'AE': '阿联酋', 'AF': '阿富汗', 'AG': '安提瓜和巴布达',
        'AI': '安圭拉', 'AL': '阿尔巴尼亚', 'AM': '亚美尼亚', 'AN': '荷属安的列斯',
        'AO': '安哥拉', 'AQ': '南极洲', 'AR': '阿根廷', 'AS': '美属萨摩亚',
        'AT': '奥地利', 'AU': '澳大利亚', 'AW': '阿鲁巴', 'AZ': '阿塞拜疆',
        'BA': '波斯尼亚和黑塞哥维那', 'BB': '巴巴多斯', 'BD': '孟加拉国', 'BE': '比利时',
        'BF': '布基纳法索', 'BG': '保加利亚', 'BH': '巴林', 'BI': '布隆迪',
        'BJ': '贝宁', 'BL': '圣巴泰勒米', 'BM': '百慕大', 'BN': '文莱',
        'BO': '玻利维亚', 'BQ': '博纳尔', 'BR': '巴西', 'BS': '巴哈马',
        'BT': '不丹', 'BV': '布韦岛', 'BW': '博茨瓦纳', 'BY': '白俄罗斯',
        'BZ': '伯利兹', 'CA': '加拿大', 'CC': '科科斯群岛', 'CD': '刚果民主共和国',
        'CF': '中非共和国', 'CG': '刚果', 'CH': '瑞士', 'CI': '科特迪瓦',
        'CK': '库克群岛', 'CL': '智利', 'CM': '喀麦隆', 'CN': '中国',
        'CO': '哥伦比亚', 'CR': '哥斯达黎加', 'CU': '古巴', 'CV': '佛得角',
        'CW': '库拉索', 'CX': '圣诞岛', 'CY': '塞浦路斯', 'CZ': '捷克',
        'DE': '德国', 'DJ': '吉布提', 'DK': '丹麦', 'DM': '多米尼克',
        'DO': '多米尼加', 'DZ': '阿尔及利亚', 'EC': '厄瓜多尔', 'EE': '爱沙尼亚',
        'EG': '埃及', 'EH': '西撒哈拉', 'ER': '厄立特里亚', 'ES': '西班牙',
        'ET': '埃塞俄比亚', 'FI': '芬兰', 'FJ': '斐济', 'FK': '福克兰群岛',
        'FM': '密克罗尼西亚', 'FO': '法罗群岛', 'FR': '法国', 'GA': '加蓬',
        'GB': '英国', 'GD': '格林纳达', 'GE': '格鲁吉亚', 'GF': '法属圭亚那',
        'GG': '根西岛', 'GH': '加纳', 'GI': '直布罗陀', 'GL': '格陵兰',
        'GM': '冈比亚', 'GN': '几内亚', 'GP': '瓜德罗普', 'GQ': '赤道几内亚',
        'GR': '希腊', 'GS': '南乔治亚岛和南桑威奇群岛', 'GT': '危地马拉', 'GU': '关岛',
        'GW': '几内亚比绍', 'GY': '圭亚那', 'HK': '香港', 'HM': '赫德岛和麦克唐纳群岛',
        'HN': '洪都拉斯', 'HR': '克罗地亚', 'HT': '海地', 'HU': '匈牙利',
        'ID': '印度尼西亚', 'IE': '爱尔兰', 'IL': '以色列', 'IM': '马恩岛',
        'IN': '印度', 'IO': '英属印度洋领地', 'IQ': '伊拉克', 'IR': '伊朗',
        'IS': '冰岛', 'IT': '意大利', 'JE': '泽西岛', 'JM': '牙买加',
        'JO': '约旦', 'JP': '日本', 'KE': '肯尼亚', 'KG': '吉尔吉斯斯坦',
        'KH': '柬埔寨', 'KI': '基里巴斯', 'KM': '科摩罗', 'KN': '圣基茨和尼维斯',
        'KP': '朝鲜', 'KR': '韩国', 'KW': '科威特', 'KY': '开曼群岛',
        'KZ': '哈萨克斯坦', 'LA': '老挝', 'LB': '黎巴嫩', 'LC': '圣卢西亚',
        'LI': '列支敦士登', 'LK': '斯里兰卡', 'LR': '利比里亚', 'LS': '莱索托',
        'LT': '立陶宛', 'LU': '卢森堡', 'LV': '拉脱维亚', 'LY': '利比亚',
        'MA': '摩洛哥', 'MC': '摩纳哥', 'MD': '摩尔多瓦', 'ME': '黑山',
        'MF': '圣马丁', 'MG': '马达加斯加', 'MH': '马绍尔群岛', 'MK': '北马其顿',
        'ML': '马里', 'MM': '缅甸', 'MN': '蒙古', 'MO': '澳门',
        'MP': '北马里亚纳群岛', 'MQ': '马提尼克', 'MR': '毛里塔尼亚', 'MS': '蒙特塞拉特',
        'MT': '马耳他', 'MU': '毛里求斯', 'MV': '马尔代夫', 'MW': '马拉维',
        'MX': '墨西哥', 'MY': '马来西亚', 'MZ': '莫桑比克', 'NA': '纳米比亚',
        'NC': '新喀里多尼亚', 'NE': '尼日尔', 'NF': '诺福克岛', 'NG': '尼日利亚',
        'NI': '尼加拉瓜', 'NL': '荷兰', 'NO': '挪威', 'NP': '尼泊尔',
        'NR': '瑙鲁', 'NU': '纽埃', 'NZ': '新西兰', 'OM': '阿曼',
        'PA': '巴拿马', 'PE': '秘鲁', 'PF': '法属波利尼西亚', 'PG': '巴布亚新几内亚',
        'PH': '菲律宾', 'PK': '巴基斯坦', 'PL': '波兰', 'PM': '圣皮埃尔和密克隆',
        'PN': '皮特凯恩群岛', 'PR': '波多黎各', 'PS': '巴勒斯坦', 'PT': '葡萄牙',
        'PW': '帕劳', 'PY': '巴拉圭', 'QA': '卡塔尔', 'RE': '留尼汪',
        'RO': '罗马尼亚', 'RS': '塞尔维亚', 'RU': '俄罗斯', 'RW': '卢旺达',
        'SA': '沙特阿拉伯', 'SB': '所罗门群岛', 'SC': '塞舌尔', 'SD': '苏丹',
        'SE': '瑞典', 'SG': '新加坡', 'SH': '圣赫勒拿', 'SI': '斯洛文尼亚',
        'SJ': '斯瓦尔巴和扬马延', 'SK': '斯洛伐克', 'SL': '塞拉利昂', 'SM': '圣马力诺',
        'SN': '塞内加尔', 'SO': '索马里', 'SR': '苏里南', 'SS': '南苏丹',
        'ST': '圣多美和普林西比', 'SV': '萨尔瓦多', 'SX': '圣马丁', 'SY': '叙利亚',
        'SZ': '斯威士兰', 'TC': '特克斯和凯科斯群岛', 'TD': '乍得', 'TF': '法属南部领地',
        'TG': '多哥', 'TH': '泰国', 'TJ': '塔吉克斯坦', 'TK': '托克劳',
        'TL': '东帝汶', 'TM': '土库曼斯坦', 'TN': '突尼斯', 'TO': '汤加',
        'TR': '土耳其', 'TT': '特立尼达和多巴哥', 'TV': '图瓦卢', 'TW': '台湾',
        'TZ': '坦桑尼亚', 'UA': '乌克兰', 'UG': '乌干达', 'UM': '美国本土外小岛屿',
        'US': '美国', 'UY': '乌拉圭', 'UZ': '乌兹别克斯坦', 'VA': '梵蒂冈',
        'VC': '圣文森特和格林纳丁斯', 'VE': '委内瑞拉', 'VG': '英属维尔京群岛', 'VI': '美属维尔京群岛',
        'VN': '越南', 'VU': '瓦努阿图', 'WF': '瓦利斯和富图纳', 'WS': '萨摩亚',
        'YE': '也门', 'YT': '马约特', 'ZA': '南非', 'ZM': '赞比亚', 'ZW': '津巴布韦'
    }
    
    def __init__(self, use_gpu: bool = True):
        """
        初始化照片定位器
        
        Args:
            use_gpu: 是否使用 GPU 加速（如果可用）
        """
        self.device = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")
        self.model = None
        self.geocoder_initialized = False
        
        print(f"设备: {self.device}")
        print(f"PyTorch 版本: {torch.__version__}")
        
        self._load_model()
    
    def _load_model(self):
        """加载 GeoCLIP 模型"""
        if not GEOCLIP_AVAILABLE:
            raise ImportError(
                "GeoCLIP 未安装。请运行: pip install geoclip\n"
                "或者从源码安装: pip install git+https://github.com/VicenteVivan/geo-clip.git"
            )
        
        print("正在加载 GeoCLIP 模型...")
        print("模型信息: 基于 CLIP ViT-B/32 (约 337MB, 远小于 1B 参数)")
        print("首次运行时会自动下载模型权重，请耐心等待...")
        
        try:
            self.model = GeoCLIP()
            self.model = self.model.to(self.device)
            self.model.eval()
            print("✓ 模型加载成功！")
        except Exception as e:
            print(f"✗ 模型加载失败: {e}")
            raise
    
    def _gps_to_location(self, lat: float, lon: float) -> dict:
        """
        将 GPS 坐标转换为地理位置信息
        
        Args:
            lat: 纬度
            lon: 经度
            
        Returns:
            包含国家、城市、行政区域信息的字典
        """
        if not GEOCODER_AVAILABLE:
            return {
                "country": "未知",
                "country_code": "??",
                "city": "未知",
                "admin1": "未知",
                "admin2": "未知",
                "latitude": lat,
                "longitude": lon
            }
        
        try:
            # 根据不同的后端使用不同的方法
            if GEOCODER_BACKEND in ["reverse_geocoder_whl", "reverse_geocoder"]:
                coordinates = (lat, lon)
                results = rg.search([coordinates])
                
                if results and len(results) > 0:
                    result = results[0]
                    country_code = result.get('cc', '??')
                    country = self.COUNTRY_NAMES.get(country_code, result.get('name', '未知'))
                    
                    return {
                        "country": country,
                        "country_code": country_code,
                        "city": result.get('name', '未知'),
                        "admin1": result.get('admin1', '未知'),
                        "admin2": result.get('admin2', '未知'),
                        "latitude": float(result.get('lat', lat)),
                        "longitude": float(result.get('lon', lon))
                    }
            
            elif GEOCODER_BACKEND == "geopy":
                # 使用 geopy 的 Nominatim 服务
                location = geolocator.reverse(f"{lat}, {lon}", exactly_one=True, language='zh-CN')
                
                if location:
                    address = location.raw.get('address', {})
                    
                    # 从地址信息中提取国家、城市等
                    country = address.get('country', '未知')
                    country_code = address.get('country_code', '??').upper() if address.get('country_code') else '??'
                    
                    # 尝试获取城市信息
                    city = address.get('city', address.get('town', address.get('village', address.get('county', '未知'))))
                    
                    # 尝试获取行政区域
                    admin1 = address.get('state', address.get('province', '未知'))
                    admin2 = address.get('county', address.get('district', '未知'))
                    
                    return {
                        "country": country,
                        "country_code": country_code,
                        "city": city,
                        "admin1": admin1,
                        "admin2": admin2,
                        "latitude": lat,
                        "longitude": lon
                    }
                    
        except Exception as e:
            print(f"反向地理编码出错: {e}")
        
        return {
            "country": "未知",
            "country_code": "??",
            "city": "未知",
            "admin1": "未知",
            "admin2": "未知",
            "latitude": lat,
            "longitude": lon
        }
    
    def predict_single(self, image_path: str, top_k: int = 5) -> List[dict]:
        """
        预测单张照片的拍摄位置
        
        Args:
            image_path: 图片文件路径
            top_k: 返回前 K 个预测结果
            
        Returns:
            包含位置信息的字典列表
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"图片文件不存在: {image_path}")
        
        print(f"\n正在处理图片: {os.path.basename(image_path)}")
        
        try:
            with torch.no_grad():
                top_pred_gps, top_pred_prob = self.model.predict(image_path, top_k=top_k)
        except Exception as e:
            print(f"预测出错: {e}")
            raise
        
        results = []
        for i in range(top_k):
            lat, lon = top_pred_gps[i]
            prob = top_pred_prob[i]
            
            location = self._gps_to_location(lat.item(), lon.item())
            location["probability"] = prob.item()
            location["rank"] = i + 1
            
            results.append(location)
        
        return results
    
    def predict_batch(self, image_dir: str, top_k: int = 5) -> dict:
        """
        批量预测文件夹中所有照片的拍摄位置
        
        Args:
            image_dir: 图片文件夹路径
            top_k: 返回前 K 个预测结果
            
        Returns:
            以图片文件名为键的字典
        """
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp'}
        
        image_dir = Path(image_dir)
        if not image_dir.exists():
            raise FileNotFoundError(f"图片文件夹不存在: {image_dir}")
        
        image_files = []
        for ext in image_extensions:
            image_files.extend(image_dir.glob(f"*{ext}"))
            image_files.extend(image_dir.glob(f"*{ext.upper()}"))
        
        if not image_files:
            print(f"警告: 在 {image_dir} 中未找到图片文件")
            return {}
        
        print(f"找到 {len(image_files)} 张图片\n")
        
        results = {}
        for image_file in image_files:
            try:
                predictions = self.predict_single(str(image_file), top_k=top_k)
                results[image_file.name] = predictions
            except Exception as e:
                print(f"处理 {image_file.name} 时出错: {e}")
                results[image_file.name] = None
        
        return results
    
    def format_output(self, predictions: List[dict]) -> str:
        """
        将预测结果格式化为输出字符串
        
        Args:
            predictions: 预测结果列表
            
        Returns:
            格式化的字符串
        """
        output = []
        
        for pred in predictions:
            country = pred["country"]
            admin1 = pred["admin1"]
            
            if admin1 and admin1 != "未知":
                location_str = f"{country}-{admin1}"
            else:
                location_str = f"{country}-{pred['city']}"
            
            output.append(
                f"[预测 {pred['rank']}] 置信度: {pred['probability']:.4f} | "
                f"位置: {location_str} | "
                f"坐标: ({pred['latitude']:.6f}, {pred['longitude']:.6f})"
            )
        
        return "\n".join(output)
    
    def print_results(self, image_name: str, predictions: List[dict]):
        """
        打印预测结果
        
        Args:
            image_name: 图片文件名
            predictions: 预测结果列表
        """
        print(f"\n{'='*60}")
        print(f"图片: {image_name}")
        print(f"{'='*60}")
        
        if predictions:
            print(self.format_output(predictions))
            
            best_pred = predictions[0]
            country = best_pred["country"]
            admin1 = best_pred["admin1"]
            
            if admin1 and admin1 != "未知":
                print(f"\n★ 最可能位置: {country}-{admin1}")
            else:
                print(f"\n★ 最可能位置: {country}-{best_pred['city']}")
        else:
            print("无预测结果")
        
        print(f"{'='*60}\n")


def main():
    """
    主函数 - 演示照片定位功能
    """
    print("=" * 60)
    print("照片定位小程序")
    print("基于 GeoCLIP 模型 (CLIP ViT-B/32, ~337MB)")
    print("=" * 60)
    
    import argparse
    
    parser = argparse.ArgumentParser(description='照片定位小程序')
    parser.add_argument('--image', type=str, help='单张图片路径')
    parser.add_argument('--dir', type=str, help='图片文件夹路径')
    parser.add_argument('--top_k', type=int, default=5, help='返回前 K 个预测结果')
    parser.add_argument('--no_gpu', action='store_true', help='不使用 GPU')
    
    args = parser.parse_args()
    
    try:
        locator = PhotoLocator(use_gpu=not args.no_gpu)
    except ImportError as e:
        print(f"\n错误: {e}")
        print("\n请先安装依赖:")
        print("  pip install geoclip reverse-geocoder-whl pillow torch")
        return
    
    script_dir = Path(__file__).parent
    default_image_dir = script_dir / "images"
    
    if args.image:
        predictions = locator.predict_single(args.image, top_k=args.top_k)
        locator.print_results(Path(args.image).name, predictions)
        
    elif args.dir:
        results = locator.predict_batch(args.dir, top_k=args.top_k)
        for image_name, predictions in results.items():
            if predictions:
                locator.print_results(image_name, predictions)
                
    elif default_image_dir.exists():
        print(f"\n使用默认图片文件夹: {default_image_dir}")
        results = locator.predict_batch(str(default_image_dir), top_k=args.top_k)
        for image_name, predictions in results.items():
            if predictions:
                locator.print_results(image_name, predictions)
    else:
        print(f"\n提示: 请提供图片路径或文件夹路径")
        print(f"  例如: python photo_locator.py --image test.jpg")
        print(f"  或者: python photo_locator.py --dir ./images")
        print(f"\n或者在 {default_image_dir} 文件夹中放置图片")
        
        if not default_image_dir.exists():
            default_image_dir.mkdir(parents=True)
            print(f"\n已创建图片文件夹: {default_image_dir}")
            print("请将图片放入该文件夹后重新运行程序")


if __name__ == "__main__":
    main()
