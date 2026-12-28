"""Classify a local photo using the trained dog-breed head and pinned visual encoders."""
import argparse
import hashlib
import math
from pathlib import Path

import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image, ImageOps
from safetensors.torch import load_file
from torchvision.transforms import v2


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('photo', type=Path)
    parser.add_argument('--checkpoint', type=Path, default=Path(__file__).with_name('breed_head.pt'))
    parser.add_argument('--cache', type=Path, default=Path('breed_cache'))
    parser.add_argument('--top', type=int, default=3)
    return parser.parse_args()


def file_sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


ARCH = 'vit_small_patch14_dinov2.lvd142m'
SIZE = 224
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
MODEL_SHA = '04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081'
B0_SHA = '7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934'
REVISION = '4610ca143709d58a633b6397a74412c2c3842454'


def get_weights(kind):
    if kind == 'dino':
        path = CACHE / 'dinov2.safetensors'
        url = f'https://huggingface.co/timm/{ARCH}/resolve/{REVISION}/model.safetensors'
        sha = MODEL_SHA
    else:
        url = torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1.url
        path, sha = CACHE / url.split('/')[-1], B0_SHA
    if not path.exists():
        torch.hub.download_url_to_file(url, str(path), hash_prefix=sha)
    if file_sha(path) != sha:
        raise ValueError(f'Pretrained weight checksum mismatch for {path}')
    return path


def make_encoder(weights_path):
    encoder = timm.create_model(ARCH, pretrained=False, num_classes=0)
    encoder.load_state_dict(load_file(str(weights_path)))
    encoder.set_input_size(img_size=SIZE)
    return encoder.requires_grad_(False).eval().to(DEVICE)


def image_transform():
    return v2.Compose([
        v2.Resize(SIZE, interpolation=v2.InterpolationMode.BICUBIC, antialias=True),
        v2.CenterCrop(SIZE), v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(MEAN, STD),
    ])


def read_rgb(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert('RGB')


def embed(encoder, batch):
    # Four class tokens plus the spatial mean of the final patch tokens.
    layers = encoder.forward_intermediates(
        batch, indices=4, return_prefix_tokens=True, norm=True,
        output_fmt='NLC', intermediates_only=True)
    tokens = [prefix[:, 0] for patches, prefix in layers]
    tokens.append(layers[-1][0].float().mean(1))
    return torch.cat([F.normalize(t.float(), dim=1) for t in tokens], dim=1)


def make_b0(weights_path):
    encoder = torchvision.models.efficientnet_b0(weights=None)
    state = torch.load(weights_path, map_location='cpu', weights_only=True)
    encoder.load_state_dict(state)
    encoder.classifier = nn.Identity()
    return encoder.eval().requires_grad_(False).to(DEVICE, memory_format=torch.channels_last)


def b0_transform():
    return torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1.transforms()


def embed_b0(encoder, batch):
    return F.normalize(encoder(batch.contiguous(memory_format=torch.channels_last)).float(), dim=1)


def design(raw, center, kinds):
    # Center on training data only. Each branch contributes equal vector length.
    blocks = [F.normalize(raw[k] - center[k], dim=1) for k in kinds]
    return torch.cat(blocks, dim=1) * (10.0 / math.sqrt(len(blocks)))


def logits_for(model_record, raw):
    x = design(raw, model_record['centers'], model_record['branches'])
    return F.linear(x, model_record['weight'], model_record['bias'])


@torch.inference_mode()
def predict_photo(path, record, encoders, top_k=3):
    image = read_rgb(path)
    raw = {}
    with torch.autocast(DEVICE.type, dtype=AMP_DTYPE, enabled=AMP_DTYPE is not None):
        for kind in record['branches']:
            transform = image_transform() if kind == 'dino' else b0_transform()
            encode = embed if kind == 'dino' else embed_b0
            batch = transform(image).unsqueeze(0).to(DEVICE)
            if record.get('mirror', False):
                batch = torch.cat([batch, batch.flip(-1)])
            raw[kind] = encode(encoders[kind], batch).cpu()
    p = (logits_for(record, raw).mean(0) / record['temperature']).softmax(0)
    values, indices = p.topk(min(top_k, len(record['classes'])))
    if values[0].item() < record.get('review_below', 0.90):
        print('Low confidence. Review the shortlist before choosing a breed.')
    return pd.DataFrame({'breed': [record['classes'][i] for i in indices.tolist()],
                         'probability': values.tolist()})

if __name__ == '__main__':
    args = parse()
    if args.top < 1:
        raise ValueError('--top must be positive')
    CACHE = args.cache
    CACHE.mkdir(parents=True, exist_ok=True)
    record = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    info = record['encoder_info']
    if (info['arch'], info['dino_sha'], info['b0_sha']) != (ARCH, MODEL_SHA, B0_SHA):
        raise ValueError('This checkpoint needs different encoders.')
    SIZE, MEAN, STD = info['size'], info['mean'], info['std']
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(min(2, torch.get_num_threads()))
    AMP_DTYPE = None
    if DEVICE.type == 'cuda':
        AMP_DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif (info['precision'] == 'torch.bfloat16' and Path('/proc/cpuinfo').exists()
          and 'avx512_bf16' in Path('/proc/cpuinfo').read_text().lower()):
        AMP_DTYPE = torch.bfloat16
    loaders = {'dino': make_encoder, 'b0': make_b0}
    encoders = {kind: loaders[kind](get_weights(kind)) for kind in record['branches']}
    df = predict_photo(args.photo, record, encoders, top_k=args.top)
    print(df.to_string(index=False, formatters={'probability': '{:.2%}'.format}))
