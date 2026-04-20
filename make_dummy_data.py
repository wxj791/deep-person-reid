import os
import numpy as np
from PIL import Image

def create_dummy_dataset(base_dir="./dummy_evreid"):
    """瞬间生成一个迷你的假 EvReID 数据集"""
    rgb_dir = os.path.join(base_dir, "rgb", "train")
    event_dir = os.path.join(base_dir, "event", "train")
    
    os.makedirs(rgb_dir, exist_ok=True)
    os.makedirs(event_dir, exist_ok=True)

    # 伪造几个极其刁钻的文件名，测试你的 Dataset 解析逻辑
    # 包含：不同的ID、不同的摄像头、跳帧（错开的帧号）
    mock_filenames = [
        "0001C1T0001F001.bmp",
        "0001C1T0001F002.bmp",
        "0001C2T0002F001.bmp",
        "0002C1T0003F001.bmp",
        "0002C1T0003F005.bmp", # 模拟 Event 和 RGB 帧号大幅错开
    ]

    print("正在生成 Dummy 数据...")
    for fname in mock_filenames:
        # 生成一张 256x128 的随机彩色噪点图
        random_pixels = np.random.randint(0, 255, (256, 128, 3), dtype=np.uint8)
        img = Image.fromarray(random_pixels)
        
        # 同时保存到 rgb 和 event 文件夹下
        img.save(os.path.join(rgb_dir, fname))
        img.save(os.path.join(event_dir, fname))

    print(f" 成功，假数据已生成在当前目录的 {base_dir} 文件夹下 ")
    print(f"RGB 路径: {os.path.abspath(rgb_dir)}")
    print(f"Event 路径: {os.path.abspath(event_dir)}")

if __name__ == "__main__":
    create_dummy_dataset()