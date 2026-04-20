import os
import random
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

class EvReID_DualStream_Dataset(Dataset):
    def __init__(self, rgb_dir, event_dir, is_training=True):
        self.rgb_dir = rgb_dir
        self.event_dir = event_dir
        self.is_training = is_training
        
        def get_all_images(root_dir):
            img_paths = []
            for root, _, files in os.walk(root_dir):
                for f in files:
                    if f.endswith(('.bmp', '.jpg', '.png')):
                        img_paths.append(os.path.join(root, f))
            return img_paths
            
        rgb_paths = get_all_images(rgb_dir)
        event_paths = get_all_images(event_dir)
        
        # ==========================================
        # 核心改动：按“轨迹 (Tracklet)”分组，而不是按 PID 分组
        # 假设文件名是 0001C1T0000F000.bmp
        # 我们用 0001C1T0000 作为 Key，保证视角和场景绝对一致！
        # ==========================================
        self.rgb_dict = {}
        self.event_dict = {}
        self.pid_set = set() # 记录出现的有效 PID
        
        def get_track_key(filename):
            # 截取 'F' 之前的部分作为轨迹标识，例如 '0001C1T0000'
            f_idx = filename.find('F')
            return filename[:f_idx] if f_idx != -1 else filename[:4]

        for path in rgb_paths:
            filename = os.path.basename(path)
            t_key = get_track_key(filename)
            if t_key not in self.rgb_dict: self.rgb_dict[t_key] = []
            self.rgb_dict[t_key].append(path)
            
        for path in event_paths:
            filename = os.path.basename(path)
            t_key = get_track_key(filename)
            if t_key not in self.event_dict: self.event_dict[t_key] = []
            self.event_dict[t_key].append(path)
            
        # 求交集：只保留双边都存在的“轨迹”
        valid_track_keys = set(self.rgb_dict.keys()) & set(self.event_dict.keys())
        
        # 展平有效路径，并收集有效的 PID
        self.valid_rgb_paths = []
        for t_key in valid_track_keys:
            self.valid_rgb_paths.extend(self.rgb_dict[t_key])
            self.pid_set.add(t_key[:4]) # 前4位是 PID
            
        self.valid_pids = sorted(list(self.pid_set))
        self.pid2label = {pid: label for label, pid in enumerate(self.valid_pids)}
            
        print(f"[{'Train' if is_training else 'Test'}] 找到有效对齐图片数量: {len(self.valid_rgb_paths)}, 有效 PID 数量: {len(self.valid_pids)}")

        self.transform = T.Compose([
            T.Resize((256, 128)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.valid_rgb_paths)

    def __getitem__(self, idx):
        rgb_path = self.valid_rgb_paths[idx]
        filename = os.path.basename(rgb_path)
        pid_str = filename[:4]
        
        # 提取轨迹标识
        f_idx = filename.find('F')
        t_key = filename[:f_idx] if f_idx != -1 else pid_str
        
        # 在“同镜头、同轨迹”的 Event 集合里随机抽！
        # 就算帧号有微小错开，至少保证了视角一样、背景一样、人物姿态接近！
        event_path = random.choice(self.event_dict[t_key])
        
        label = self.pid2label[pid_str] 
        
        try:
            c_idx = filename.find('C')
            t_idx = filename.find('T')
            camid = int(filename[c_idx+1 : t_idx]) - 1 
        except:
            camid = 0 
        
        img_rgb = Image.open(rgb_path).convert('RGB')
        img_event = Image.open(event_path).convert('RGB')
        
        img_rgb = self.transform(img_rgb)
        img_event = self.transform(img_event)
        
        return img_rgb, img_event, label, camid