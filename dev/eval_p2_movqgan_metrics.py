#!/usr/bin/env python3
"""Evaluate MoVQGAN 16,384 discrete codebook reconstruction PSNR, SSIM, and Codebook Coverage."""
import os, sys, glob, json, math, torch, numpy as np
from PIL import Image
import torchvision.transforms as T
from skimage.metrics import peak_signal_noise_ratio as psnr_func
from skimage.metrics import structural_similarity as ssim_func

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'MoVQGAN'))
from movqgan import get_movqgan_model

def prep(img):
    tr = T.Compose([T.Resize((128, 192), interpolation=T.InterpolationMode.BICUBIC)])
    a = np.array(tr(img).convert('RGB')).astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(np.transpose(a, [2, 0, 1]))

def tensor_to_img(batch):
    scaled = ((batch + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8).cpu()
    reshaped = scaled.permute(2, 0, 3, 1).reshape([batch.shape[2], -1, 3])
    return Image.fromarray(reshaped.numpy())

def main():
    img_dir = "data/nuscenes_samples/CAM_FRONT"
    out_dir = "results/movqgan_eval"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(f"{out_dir}/gallery", exist_ok=True)

    img_paths = sorted(glob.glob(f"{img_dir}/*.jpg"))[:50]
    if not img_paths:
        print(f"No images found in {img_dir}")
        return

    print(f"Loading MoVQGAN-270M model...")
    model = get_movqgan_model('270M', pretrained=True, device='cuda')
    model.eval()

    psnrs, ssims = [], []
    used_codes = set()
    total_tokens_count = 0
    comparisons = []

    print(f"Evaluating {len(img_paths)} front camera images...")
    for idx, p in enumerate(img_paths):
        orig_pil = Image.open(p).convert('RGB')
        # Resize ground truth to target resolution 128x192 for strict pixel comparison
        target_pil = T.Resize((128, 192), interpolation=T.InterpolationMode.BICUBIC)(orig_pil)
        target_np = np.array(target_pil)

        inp_tensor = prep(orig_pil).unsqueeze(0).cuda()
        with torch.no_grad():
            quant, diff, info = model.encode(inp_tensor)
            # info[2] contains the discrete codebook indices
            codes = info[2].view(-1).cpu().numpy().tolist()
            used_codes.update(codes)
            total_tokens_count += len(codes)

            # Decode back from discrete codes
            code_t = torch.tensor(codes, dtype=torch.long, device='cuda').unsqueeze(0)
            recon_tensor = model.decode_code(code_t)
            recon_pil = tensor_to_img(recon_tensor)
            recon_np = np.array(recon_pil)

        # Compute PSNR & SSIM
        p_val = psnr_func(target_np, recon_np, data_range=255)
        s_val = ssim_func(target_np, recon_np, data_range=255, channel_axis=2)
        psnrs.append(p_val)
        ssims.append(s_val)

        # Save first 5 comparison pairs side by side
        if idx < 5:
            pair = Image.new('RGB', (192 * 2 + 10, 128), (255, 255, 255))
            pair.paste(target_pil, (0, 0))
            pair.paste(recon_pil, (192 + 10, 0))
            pair_path = f"{out_dir}/gallery/compare_{idx:02d}_psnr_{p_val:.1f}dB.png"
            pair.save(pair_path)
            comparisons.append(pair_path)

        if (idx + 1) % 10 == 0:
            print(f"  Processed {idx + 1}/{len(img_paths)}: Avg PSNR={np.mean(psnrs):.2f} dB, Avg SSIM={np.mean(ssims):.4f}")

    metrics = {
        "n_samples": len(img_paths),
        "mean_psnr_db": float(np.mean(psnrs)),
        "mean_ssim": float(np.mean(ssims)),
        "min_psnr_db": float(np.min(psnrs)),
        "max_psnr_db": float(np.max(psnrs)),
        "codebook_total_entries": 16384,
        "unique_codes_active": len(used_codes),
        "codebook_utilization_pct": float(len(used_codes) / 16384.0 * 100.0),
        "tokens_per_frame": total_tokens_count // len(img_paths),
        "sample_comparisons": comparisons
    }

    with open(f"{out_dir}/movqgan_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n" + "="*50)
    print("MoVQGAN 16,384 Discrete Codebook Evaluation Report")
    print("="*50)
    print(f"Evaluated Samples : {metrics['n_samples']}")
    print(f"Tokens Per Frame  : {metrics['tokens_per_frame']} tokens (8x12 spatial grid)")
    print(f"Mean PSNR         : {metrics['mean_psnr_db']:.2f} dB")
    print(f"Mean SSIM         : {metrics['mean_ssim']:.4f}")
    print(f"Active Codebooks  : {metrics['unique_codes_active']} / 16,384 ({metrics['codebook_utilization_pct']:.1f}%)")
    print(f"Metrics saved to  : {out_dir}/movqgan_metrics.json")
    print(f"Comparison Images : {out_dir}/gallery/")
    print("="*50)

if __name__ == '__main__':
    main()
