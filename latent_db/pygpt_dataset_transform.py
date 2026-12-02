import argparse
import os
import sys
import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader
try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    tqdm = None
from collections import OrderedDict

HERE = os.path.abspath(os.path.dirname(__file__))
ROOT_DIR = os.path.abspath(os.path.join(HERE, '..'))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from pygpt_network import PFFT_VAE


def vae_cfg(vae_name):
    if vae_name == 'Small':
        return 64, 1
    if vae_name == 'Base':
        return 128, 2
    if vae_name == 'Large':
        return 192, 3
    if vae_name == 'XL':
        return 256, 4
    raise ValueError(f'Unknown vae_name: {vae_name}')


def _apply_scale(x, scale=1.0, bias=0.0):
    if scale != 1.0:
        x = x * scale
    if bias != 0.0:
        x = x + bias
    return x


def build_input(group, subcat, input_keys, transforms):
    data_list = []
    for key in input_keys:
        arr = torch.from_numpy(group[f'{subcat}/{key}'][...]).to(torch.float16)
        if arr.dim() == 5 and arr.shape[-1] in (2, 3) and arr.shape[2] not in (1, 2, 3):
            # channel-last to channel-first
            arr = arr.permute(0, 1, 4, 2, 3)
        if arr.dim() == 4:
            arr = arr.unsqueeze(2)
        scale, bias = transforms.get(key, (1.0, 0.0))
        arr = _apply_scale(arr, scale=scale, bias=bias)
        data_list.append(arr)
    data = torch.cat(data_list, dim=2)
    if data.shape[2] < 3:
        pad = torch.zeros(
            data.shape[0],
            data.shape[1],
            3 - data.shape[2],
            data.shape[3],
            data.shape[4],
            dtype=data.dtype,
        )
        data = torch.cat([data, pad], dim=2)
    elif data.shape[2] > 3:
        data = data[:, :, :3, ...]
    return data


def _progress(iterable, **kwargs):
    if tqdm is None:
        return iterable
    return tqdm(iterable, **kwargs)

def encode_storage(storage, vae, batch_size=64, device='cuda', desc=None):
    if storage.dim() == 5:
        n, t, c, h, w = storage.shape
        flat = storage.reshape(-1, c, h, w)
    else:
        n, c, h, w = storage.shape
        t = None
        flat = storage

    loader = DataLoader(flat, batch_size=batch_size, shuffle=False)
    latents = []
    vae.eval()
    with torch.no_grad():
        for batch in _progress(loader, desc=desc, total=len(loader), leave=False):
            batch = batch.to(device)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                mu, _ = vae.encode(batch)
            latents.append(mu.cpu())
    latents = torch.cat(latents, dim=0)
    if t is not None:
        latents = latents.reshape(n, t, latents.shape[1], latents.shape[2], latents.shape[3])
    return latents


def write_latent_file(out_path, subcat, latent, labels):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with h5py.File(out_path, 'w') as out:
        grp = out.create_group(subcat)
        grp.create_dataset('latent', data=latent.numpy().astype(np.float16))
        for key, value in labels.items():
            grp.create_dataset(key, data=value)
    print('Saved', out_path, latent.shape)


def process_dataset(cfg, vae, device, batch_size, subcat, data_path):
    input_dir = os.path.join(data_path, cfg['input_dir'])
    output_dir = os.path.join(data_path, cfg['output_dir'])
    file_keys = [
        entry.name
        for entry in os.scandir(input_dir)
        if entry.is_file() and entry.name.startswith(cfg['prefix'].format(subcat=subcat))
    ]
    file_iter = _progress(file_keys, desc=f"{cfg['name']} files", total=len(file_keys))
    for file_key in file_iter:
        src_path = os.path.join(input_dir, file_key)
        out_path = os.path.join(output_dir, file_key)
        with h5py.File(src_path, 'r') as h5_file:
            data = build_input(h5_file, subcat, cfg['input_keys'], cfg.get('input_transforms', {}))
            latent = encode_storage(
                data,
                vae,
                batch_size=batch_size,
                device=device,
                desc=f"{cfg['name']} {file_key}",
            )
            labels = {}
            for key in cfg.get('label_keys', []):
                path = f'{subcat}/{key}'
                if path in h5_file:
                    labels[key] = h5_file[path][...]
        write_latent_file(out_path, subcat, latent, labels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, default='<DATA_ROOT>/')
    parser.add_argument('--vae_name', type=str, default='Large')
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--subcat', type=str, default='train')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--d_latent', type=int, default=16, help='Latent channel dim (8, 16, 32)')
    parser.add_argument('--only', type=str, default=None, help='Process only one dataset name (e.g., well_activematter)')
    parser.add_argument('--start_from', type=str, default=None, help='Start from this dataset name (inclusive) and continue')
    args = parser.parse_args()

    base_ch, num_res = vae_cfg(args.vae_name)
    d_latent = args.d_latent
    num_heads = int(base_ch // 64)
    vae = PFFT_VAE(base_ch=base_ch, num_heads=num_heads, num_res=num_res, d_latent=d_latent)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    vae = vae.to(device)

    ckpt = args.checkpoint
    if ckpt is None:
        ckpt = os.path.join(ROOT_DIR, 'vae_models', f'sdvae{d_latent}_{args.vae_name}_checkpoint_20.pth')
        ckpt = os.path.abspath(ckpt)
    checkpoint = torch.load(ckpt, map_location=device, weights_only=False)
    new_state_dict = OrderedDict()
    state_dict = checkpoint['model_state_dict']
    for k, v in state_dict.items():
        # name = k[7:] if k.startswith("module.") else k  # Remove `module.`
        if k.startswith("module._orig_mod."):
            name = k[len("module._orig_mod."):]
        elif k.startswith("module."):
            name = k[len("module."):]
        else:
            name = k
        new_state_dict[name] = v
    vae.load_state_dict(new_state_dict, strict=False)
    # vae.load_state_dict(state['model_state_dict'], strict=False)
    print('Loaded VAE checkpoint:', ckpt)

    datasets = [
        {
            'name': 'fnov_v3',
            'input_dir': 'fnov/v3',
            'output_dir': 'latent_fnov/v3',
            'prefix': '{subcat}_',
            'input_keys': ['u'],
            'label_keys': ['v'],
            'input_transforms': {'u': (0.5, 0.0)},
        },
        {
            'name': 'fnov_v4',
            'input_dir': 'fnov/v4',
            'output_dir': 'latent_fnov/v4',
            'prefix': '{subcat}_',
            'input_keys': ['u'],
            'label_keys': ['v'],
            'input_transforms': {'u': (0.5, 0.0)},
        },
        {
            'name': 'fnov_v5',
            'input_dir': 'fnov/v5',
            'output_dir': 'latent_fnov/v5',
            'prefix': '{subcat}_',
            'input_keys': ['u'],
            'label_keys': ['v'],
            'input_transforms': {'u': (0.5, 0.0)},
        },
        {
            'name': 'pdearena_smoke_cond',
            'input_dir': 'pdearena/NS-Cond-half',
            'output_dir': 'latent_pdearena/NS-Cond-half',
            'prefix': 'NavierStokes2D_{subcat}_',
            'input_keys': ['u', 'vx', 'vy'],
            'label_keys': ['buo_y'],
        },
        {
            'name': 'pdearena_smoke_uncond',
            'input_dir': 'pdearena/NS-Uncond-half',
            'output_dir': 'latent_pdearena/NS-Uncond-half',
            'prefix': 'NavierStokes2D_{subcat}_',
            'input_keys': ['u', 'vx', 'vy'],
            'label_keys': ['buo_y'],
        },
        {
            'name': 'pdearena_swe',
            'input_dir': 'pdearena/SWE-half',
            'output_dir': 'latent_pdearena/SWE-half',
            'prefix': '{subcat}_',
            'input_keys': ['puv'],
            'label_keys': [],
        },
        {
            'name': 'pdebench_cns',
            'input_dir': 'pdebench/CNS',
            'output_dir': 'latent_pdebench/CNS',
            'prefix': '{subcat}_',
            'input_keys': ['density', 'Vx', 'Vy'],
            'label_keys': ['M', 'Eta'],
            'input_transforms': {
                'density': (0.5, 0.0),
                'Vx': (0.5, 0.0),
                'Vy': (0.5, 0.0),
            },
        },
        {
            'name': 'pdebench_swe',
            'input_dir': 'pdebench/SWE',
            'output_dir': 'latent_pdebench/SWE',
            'prefix': '{subcat}_',
            'input_keys': ['height'],
            'label_keys': [],
            'input_transforms': {'height': (1.0, -1.0)},
        },
        {
            'name': 'pdebench_dr',
            'input_dir': 'pdebench/DR',
            'output_dir': 'latent_pdebench/DR',
            'prefix': '{subcat}_',
            'input_keys': ['height'],
            'label_keys': [],
            'input_transforms': {'height': (10.0, 0.0)},
        },
        {
            'name': 'well_grayscott',
            'input_dir': 'well/gray_scott',
            'output_dir': 'latent_well/gray_scott',
            'prefix': '{subcat}_',
            'input_keys': ['A', 'B'],
            'label_keys': ['F', 'k'],
        },
        {
            'name': 'well_activematter',
            'input_dir': 'well/active_matter',
            'output_dir': 'latent_well/active_matter',
            'prefix': '{subcat}_',
            'input_keys': ['concentration', 'velocity'],
            'label_keys': ['L', 'alpha', 'zeta'],
        },
        {
            'name': 'well_planetswe',
            'input_dir': 'well/planetswe',
            'output_dir': 'latent_well/planetswe',
            'prefix': '{subcat}_',
            'input_keys': ['height', 'velocity'],
            'label_keys': [],
            'input_transforms': {
                'height': (1.0 / 500.0, 0.0),
                'velocity': (1.0 / 50.0, 0.0),
            },
        },
        {
            'name': 'well_rayleighbenard',
            'input_dir': 'well/rayleigh_benard',
            'output_dir': 'latent_well/rayleigh_benard',
            'prefix': '{subcat}_',
            'input_keys': ['buoyancy', 'velocity'],
            'label_keys': ['Prandtl', 'Rayleigh'],
        },
        {
            'name': 'well_shearflow',
            'input_dir': 'well/shear_flow',
            'output_dir': 'latent_well/shear_flow',
            'prefix': '{subcat}_',
            'input_keys': ['tracer', 'velocity'],
            'label_keys': ['Reynolds', 'Schmidt'],
        },
        {
            'name': 'well_turrad',
            'input_dir': 'well/tur_rad_2D',
            'output_dir': 'latent_well/tur_rad_2D',
            'prefix': '{subcat}_',
            'input_keys': ['density', 'velocity'],
            'label_keys': ['tcool'],
            'input_transforms': {'density': (1.0 / 100.0, -1.0)},
        },
        {
            'name': 'well_viscoelastic',
            'input_dir': 'well/viscoelastic',
            'output_dir': 'latent_well/viscoelastic',
            'prefix': '{subcat}_',
            'input_keys': ['c_zz', 'velocity'],
            'label_keys': ['time'],
        },
    ]

    if d_latent != 16:
        for cfg in datasets:
            parts = cfg['output_dir'].split('/', 1)
            cfg['output_dir'] = f'{parts[0]}_c{d_latent}/{parts[1]}' if len(parts) > 1 else f'{parts[0]}_c{d_latent}'

    started = args.start_from is None
    for cfg in datasets:
        if args.start_from and not started:
            if cfg['name'] == args.start_from:
                started = True
            else:
                continue
        if args.only and cfg['name'] != args.only:
            continue
        process_dataset(cfg, vae, device, args.batch_size, args.subcat, args.data_path)


if __name__ == '__main__':
    main()
