import numpy as np
import torch

try:
    from PIL import Image as pil_image
except ImportError:
    pil_image = None

"""def generate_palette(num_classes):
    # 
    # 动态生成调色板:
    #   - 逐级灰度，从黑到白
    #   - 背景=黑(0,0,0)，类别越大颜色越亮
    # 
    if num_classes < 1:
        return [(0, 0, 0)]

    palette = []
    step = 255 // max(1, num_classes - 1)  # 保证最后一个接近白色
    for i in range(num_classes):
        val = i * step
        palette.append((val, val, val))
    return palette"""
"""palette = [ [0, 0, 0],
            [255, 255, 255],
            [0, 0, 255],
            [0, 255, 0],
            [255, 0, 0],
            [0, 255, 255],
            [255, 0, 255],
            [255, 255, 0]]"""

def generate_palette(num_classes,style):
    palette = None
    if style=='gray':
        # 动态生成调色板:
        #   - 逐级灰度，从黑到白
        #   - 背景=黑(0,0,0)，类别越大颜色越亮
        #
        if num_classes < 1:
            return [(0, 0, 0)]

        palette = []
        step = 255 // max(1, num_classes - 1)  # 保证最后一个接近白色
        for i in range(num_classes):
            val = i * step
            palette.append((val, val, val))
        return palette
    elif style=='color':
        # 动态生成调色板:
        #   - 背景=黑色 (0,0,0)
        #   - 其余类别分配不同RGB颜色 (区分度高)
        #   - 返回 List[(R,G,B)]

        if num_classes < 1:
            return [(0, 0, 0)]

        palette = [(0, 0, 0)]  # 背景固定黑色

        if num_classes > 1:
            import colorsys
            # 从红 -> 橙 -> 黄 -> 绿 -> 蓝 -> 紫
            for i in range(1, num_classes):
                hue = (i - 1) / (num_classes - 1)  # 均匀分布色相
                r, g, b = [int(255 * x) for x in colorsys.hsv_to_rgb(hue, 1, 1)]
                palette.append((r, g, b))
    return palette

def onehot_to_mask(mask, palette):
    """
    One-hot mask (H, W, K) → 彩色 mask (H, W, 3)
    """
    x = np.argmax(mask, axis=-1)  # (H, W)
    colour_codes = np.array(palette)
    return colour_codes[x.astype(np.uint8)]


def mask_to_onehot(mask, num_classes,palette):
    """
    RGB mask → one-hot (num_classes, H, W)

    参数:
        mask: (H, W, 3) RGB 图像
        num_classes: 总类别数
        color_mapping: {class_id: (R,G,B)}

    返回:
        onehot: (num_classes, H, W) tensor, 每个通道 0/1
    """
    if mask.ndim==3:
        H, W, _ = mask.shape
        class_id = 0
        onehot = np.zeros((num_classes, H, W), dtype=np.float32)
        for color in palette:
            matches = np.all(mask == np.array(color, dtype=np.uint8), axis=-1)
            onehot[class_id] = matches.astype(np.float32)
            class_id = class_id + 1
    elif mask.ndim==2:
        H, W = mask.shape
        onehot = np.zeros((num_classes, H, W), dtype=np.float32)
        for i, g in enumerate(palette):
            onehot[i] = (mask == g).astype(np.float32)
    return torch.from_numpy(onehot)


def array_to_img(x, scale=True):
    """
    numpy array (H,W,C) or (H,W) → PIL Image
    """
    if pil_image is None:
        raise ImportError('Need PIL.Image')

    x = np.asarray(x, dtype="float32")
    if scale:
        x = x - np.min(x)
        if np.max(x) > 0:
            x /= np.max(x)
        x *= 255

    if x.ndim == 2:
        return pil_image.fromarray(x.astype('uint8'), 'L')
    elif x.ndim == 3 and x.shape[2] == 3:
        return pil_image.fromarray(x.astype('uint8'), 'RGB')
    else:
        raise ValueError(f"Unsupported shape {x.shape}")
