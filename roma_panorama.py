#python roma_panorama.py carmel --dataset-dir dataset --no-gpu

import argparse
import glob
import os
import sys
import warnings
from pathlib import Path

import cv2 as cv
import numpy as np

try:
    import torch
except ImportError:
    torch = None

try:
    from PIL import Image
except ImportError:
    Image = None

# Allow importing `romatch` directly from local RoMa checkout.
SCRIPT_DIR = Path(__file__).resolve().parent
ROMA_REPO_DIR = SCRIPT_DIR / "RoMa"
RUNTIME_CACHE_DIR = SCRIPT_DIR / ".runtime_cache"
if ROMA_REPO_DIR.exists() and str(ROMA_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(ROMA_REPO_DIR))

try:
    from romatch import roma_outdoor
except Exception:
    roma_outdoor = None

warnings.filterwarnings("ignore")

DEFAULT_DATASET_DIR = "dataset"
SUBFOLDER_FOV_MAP = {
    "carmel": 35,
    "fishbowl": 35,
    "goldengate": 20,
    "hotel": 35,
    "yard": 65,
}


def configure_runtime_cache():
    RUNTIME_CACHE_DIR.mkdir(exist_ok=True)

    mpl_dir = RUNTIME_CACHE_DIR / "matplotlib"
    torch_dir = RUNTIME_CACHE_DIR / "torch"
    hf_dir = RUNTIME_CACHE_DIR / "huggingface"

    mpl_dir.mkdir(exist_ok=True)
    torch_dir.mkdir(exist_ok=True)
    hf_dir.mkdir(exist_ok=True)

    os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))
    os.environ.setdefault("TORCH_HOME", str(torch_dir))
    os.environ.setdefault("HF_HOME", str(hf_dir))
    os.environ.setdefault("XDG_CACHE_HOME", str(RUNTIME_CACHE_DIR))

    if torch is not None:
        torch.hub.set_dir(str(torch_dir))


def resolve_dataset_dir(dataset_dir):
    candidates = [
        dataset_dir,
        os.path.join(dataset_dir, "dataset"),
    ]
    for candidate in candidates:
        if not os.path.isdir(candidate):
            continue
        subdirs = {f.name for f in os.scandir(candidate) if f.is_dir()}
        if any(name in subdirs for name in SUBFOLDER_FOV_MAP):
            return candidate
    return dataset_dir


def resolve_compute_device(use_gpu=True):
    if torch is None:
        raise RuntimeError("PyTorch bulunamadi. `torch` kurulu olmadan RoMa calismaz.")

    if use_gpu and torch.cuda.is_available():
        return True, torch.device("cuda")
    if use_gpu:
        print("CUDA bulunamadi; CPU ile devam ediliyor.")
    return False, torch.device("cpu")


def build_roma_matcher(
    device,
    coarse_res=560,
    upsample_res=864,
    sample_thresh=0.05,
    sample_mode="threshold",
    upsample_preds=False,
):
    if roma_outdoor is None:
        raise RuntimeError(
            "romatch import edilemedi. `conda run -n roma pip install -e ./RoMa` ile kurulum yapin."
        )
    if Image is None:
        raise RuntimeError("Pillow bulunamadi. `pip install pillow` ile kurulum yapin.")

    torch.set_float32_matmul_precision("highest")

    model = roma_outdoor(
        device=device,
        coarse_res=coarse_res,
        upsample_res=upsample_res,
        symmetric=False,
        upsample_preds=upsample_preds,
    )
    model.sample_thresh = sample_thresh
    model.sample_mode = sample_mode
    model.eval()
    return model


def read_images(subfolder, dataset_dir=DEFAULT_DATASET_DIR):
    path = os.path.join(dataset_dir, subfolder, "*")
    image_paths = sorted(glob.glob(path))
    valid_ext = (".png", ".jpg", ".jpeg")
    images = []

    for img_path in image_paths:
        filename = os.path.basename(img_path).lower()
        if filename == "result.png" or filename.endswith("_result.png"):
            continue
        if not filename.endswith(valid_ext):
            continue
        img = cv.imread(img_path)
        if img is not None:
            images.append(img)

    return images


def spherical_warp(img, fov_degrees, use_gpu=False, device=None):
    h, w = img.shape[:2]
    fov = np.deg2rad(fov_degrees)
    focal_length = w / (2 * np.tan(fov / 2))

    if use_gpu and torch is not None and device is not None:
        img_t = torch.from_numpy(img).to(device=device, dtype=torch.float32)
        yy, xx = torch.meshgrid(
            torch.arange(h, device=device, dtype=torch.float32),
            torch.arange(w, device=device, dtype=torch.float32),
            indexing="ij",
        )

        theta = (xx - w / 2) / focal_length
        phi = (yy - h / 2) / focal_length
        x_cart = torch.sin(theta) * torch.cos(phi)
        y_cart = torch.sin(phi)
        z_cart = torch.cos(theta) * torch.cos(phi)

        x_new = focal_length * x_cart / z_cart + w / 2
        y_new = focal_length * y_cart / z_cart + h / 2

        valid = (x_new >= 0) & (x_new < w) & (y_new >= 0) & (y_new < h)
        x_idx = x_new.to(torch.int64).clamp(0, w - 1)
        y_idx = y_new.to(torch.int64).clamp(0, h - 1)

        warped_t = torch.zeros_like(img_t)
        warped_t[valid] = img_t[y_idx[valid], x_idx[valid]]
        return warped_t.to(torch.uint8).cpu().numpy()

    yy, xx = np.indices((h, w), dtype=np.float32)
    theta = (xx - w / 2) / focal_length
    phi = (yy - h / 2) / focal_length
    x_cart = np.sin(theta) * np.cos(phi)
    y_cart = np.sin(phi)
    z_cart = np.cos(theta) * np.cos(phi)

    x_new = focal_length * x_cart / z_cart + w / 2
    y_new = focal_length * y_cart / z_cart + h / 2

    valid = (x_new >= 0) & (x_new < w) & (y_new >= 0) & (y_new < h)
    x_idx = np.clip(x_new.astype(np.int32), 0, w - 1)
    y_idx = np.clip(y_new.astype(np.int32), 0, h - 1)

    warped = np.zeros_like(img)
    warped[valid] = img[y_idx[valid], x_idx[valid]]
    return warped


def _resize_for_matching(img, match_scale):
    if match_scale >= 0.999:
        return img, 1.0, 1.0

    h, w = img.shape[:2]
    new_w = max(64, int(round(w * match_scale)))
    new_h = max(64, int(round(h * match_scale)))
    resized = cv.resize(img, (new_w, new_h), interpolation=cv.INTER_AREA)
    return resized, new_w / float(w), new_h / float(h)


def extract_and_match_features_roma(
    left_img,
    right_img,
    roma_model,
    device,
    num_samples=1200,
    match_scale=0.75,
):
    left_match, sx_a, sy_a = _resize_for_matching(left_img, match_scale)
    right_match, sx_b, sy_b = _resize_for_matching(right_img, match_scale)

    left_rgb = cv.cvtColor(left_match, cv.COLOR_BGR2RGB)
    right_rgb = cv.cvtColor(right_match, cv.COLOR_BGR2RGB)

    left_pil = Image.fromarray(left_rgb)
    right_pil = Image.fromarray(right_rgb)

    warp, certainty = roma_model.match(left_pil, right_pil, device=device)

    # Deterministic top-k sampling by certainty (faster and stabler than random sampling).
    matches_flat = warp.reshape(-1, 4)
    certainty_flat = certainty.reshape(-1)

    thresh = float(getattr(roma_model, "sample_thresh", 0.0))
    valid = certainty_flat >= thresh
    if torch.any(valid):
        matches_flat = matches_flat[valid]
        certainty_flat = certainty_flat[valid]

    if certainty_flat.numel() < 4:
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)

    k = min(int(num_samples), int(certainty_flat.numel()))
    top_idx = torch.topk(certainty_flat, k=k, largest=True).indices
    matches = matches_flat[top_idx]
    certainty = certainty_flat[top_idx]

    if matches is None or len(matches) < 4:
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)

    h_a, w_a = left_match.shape[:2]
    h_b, w_b = right_match.shape[:2]
    kpts_a, kpts_b = roma_model.to_pixel_coordinates(matches, h_a, w_a, h_b, w_b)

    kpts_a = kpts_a.cpu().numpy().astype(np.float32)
    kpts_b = kpts_b.cpu().numpy().astype(np.float32)

    kpts_a[:, 0] /= sx_a
    kpts_a[:, 1] /= sy_a
    kpts_b[:, 0] /= sx_b
    kpts_b[:, 1] /= sy_b

    matches_np = np.hstack((kpts_a, kpts_b)).astype(np.float32)
    certainty_np = certainty.cpu().numpy().astype(np.float32)
    return matches_np, certainty_np


def estimate_homography(src_pts, dst_pts, reproj_threshold=3.0):
    if len(src_pts) < 4 or len(dst_pts) < 4:
        return None, None

    method = cv.USAC_MAGSAC if hasattr(cv, "USAC_MAGSAC") else cv.RANSAC
    h, mask = cv.findHomography(
        src_pts,
        dst_pts,
        method=method,
        ransacReprojThreshold=reproj_threshold,
        maxIters=10000,
        confidence=0.999,
    )
    return h, mask


def match_pair_homography_with_retries(
    prev_img,
    curr_img,
    roma_model,
    device,
    num_samples=1200,
    reproj_threshold=3.0,
    match_scale=0.75,
):
    # We estimate H_curr_to_prev directly to avoid inverse instability.
    base_thresh = float(getattr(roma_model, "sample_thresh", 0.05))
    base_mode = str(getattr(roma_model, "sample_mode", "threshold"))

    attempts = [
        (num_samples, base_thresh, reproj_threshold, match_scale),
        (int(num_samples * 1.3), max(base_thresh * 0.5, 0.01), reproj_threshold * 1.2, min(1.0, match_scale + 0.15)),
        (int(num_samples * 1.6), max(base_thresh * 0.25, 0.005), reproj_threshold * 1.5, 1.0),
    ]

    best = None
    try:
        for samples_i, thresh_i, reproj_i, scale_i in attempts:
            roma_model.sample_thresh = float(thresh_i)
            roma_model.sample_mode = "threshold"
            try:
                matches, certainty = extract_and_match_features_roma(
                    prev_img,
                    curr_img,
                    roma_model=roma_model,
                    device=device,
                    num_samples=samples_i,
                    match_scale=scale_i,
                )
            except torch.OutOfMemoryError:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue

            if len(matches) < 4:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue

            # src=curr, dst=prev
            h_curr_to_prev, mask = estimate_homography(
                matches[:, 2:4],
                matches[:, :2],
                reproj_threshold=reproj_i,
            )
            if h_curr_to_prev is None or mask is None:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue

            inlier_mask = mask.ravel().astype(bool)
            inlier_count = int(inlier_mask.sum())
            if inlier_count < 4:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            inlier_ratio = inlier_count / max(len(matches), 1)

            candidate = {
                "h_curr_to_prev": h_curr_to_prev,
                "matches": matches,
                "certainty": certainty,
                "inlier_mask": inlier_mask,
                "inlier_count": inlier_count,
                "inlier_ratio": float(inlier_ratio),
                "num_samples": int(samples_i),
                "sample_thresh": float(thresh_i),
                "reproj_threshold": float(reproj_i),
                "match_scale": float(scale_i),
            }

            # Fast-path: if already very reliable, stop trying heavier settings.
            if inlier_ratio >= 0.90 and inlier_count >= max(250, int(samples_i * 0.20)):
                best = candidate
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                break

            if best is None:
                best = candidate
            else:
                if (candidate["inlier_ratio"], candidate["inlier_count"]) > (
                    best["inlier_ratio"],
                    best["inlier_count"],
                ):
                    best = candidate

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        roma_model.sample_thresh = base_thresh
        roma_model.sample_mode = base_mode

    return best


def homography_quality_gate(
    h_curr_to_prev,
    curr_shape,
    inlier_ratio,
    tx_ref=None,
    ty_ref=None,
    min_inlier_ratio=0.35,
):
    if h_curr_to_prev is None:
        return False, "homography_none"
    if not np.isfinite(h_curr_to_prev).all():
        return False, "homography_non_finite"
    if abs(h_curr_to_prev[2, 2]) < 1e-8:
        return False, "homography_singular"
    if inlier_ratio < min_inlier_ratio:
        return False, f"low_inlier_ratio:{inlier_ratio:.3f}"

    h = h_curr_to_prev / h_curr_to_prev[2, 2]
    a = h[:2, :2]
    c0 = a[:, 0]
    c1 = a[:, 1]
    s0 = float(np.linalg.norm(c0))
    s1 = float(np.linalg.norm(c1))
    if s0 < 0.35 or s0 > 3.0 or s1 < 0.35 or s1 > 3.0:
        return False, f"scale_out_of_range:{s0:.2f},{s1:.2f}"

    # Column orthogonality proxy for shear / extreme affine distortion.
    shear = float(abs(np.dot(c0, c1) / max(s0 * s1, 1e-8)))
    if shear > 0.55:
        return False, f"high_shear:{shear:.2f}"

    h_curr, w_curr = curr_shape[:2]
    tx = float(h[0, 2])
    ty = float(h[1, 2])
    if abs(tx) > 2.5 * w_curr:
        return False, f"tx_out_of_range:{tx:.1f}"
    if abs(ty) > 0.90 * h_curr:
        return False, f"ty_out_of_range:{ty:.1f}"

    persp = float(max(abs(h[2, 0]), abs(h[2, 1])))
    if persp > 5e-3:
        return False, f"high_perspective:{persp:.5f}"

    if tx_ref is not None and abs(tx - tx_ref) > max(abs(tx_ref) * 1.6, 120.0):
        return False, f"tx_deviation:{tx:.1f}_ref:{tx_ref:.1f}"
    if ty_ref is not None and abs(ty - ty_ref) > max(abs(ty_ref) * 4.0, 80.0):
        return False, f"ty_deviation:{ty:.1f}_ref:{ty_ref:.1f}"

    return True, "ok"


def _translation_homography(tx, ty):
    return np.array(
        [[1.0, 0.0, float(tx)], [0.0, 1.0, float(ty)], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def compute_pairwise_chain(
    images,
    roma_model,
    device,
    num_samples=1200,
    reproj_threshold=3.0,
    match_scale=0.75,
    enable_homography_gate=True,
    min_inlier_ratio=0.35,
    enable_fallback_translation=True,
):
    n = len(images)
    transforms_to_ref = [np.eye(3, dtype=np.float64)]
    pair_logs = []

    tx_history = []
    ty_history = []

    for i in range(n - 1):
        prev_img = images[i]
        curr_img = images[i + 1]

        best = match_pair_homography_with_retries(
            prev_img,
            curr_img,
            roma_model=roma_model,
            device=device,
            num_samples=num_samples,
            reproj_threshold=reproj_threshold,
            match_scale=match_scale,
        )

        use_fallback = False
        gate_reason = ""
        if best is None:
            use_fallback = True
            gate_reason = "roma_failed"
        else:
            tx_ref = float(np.median(tx_history)) if tx_history else None
            ty_ref = float(np.median(ty_history)) if ty_history else None
            if enable_homography_gate:
                ok, gate_reason = homography_quality_gate(
                    best["h_curr_to_prev"],
                    curr_shape=curr_img.shape,
                    inlier_ratio=float(best["inlier_ratio"]),
                    tx_ref=tx_ref,
                    ty_ref=ty_ref,
                    min_inlier_ratio=min_inlier_ratio,
                )
                if not ok:
                    use_fallback = True

        if use_fallback:
            if enable_fallback_translation:
                # Keep panorama growing to the right with robust median motion.
                fallback_tx = float(np.median(tx_history)) if tx_history else float(prev_img.shape[1] * 0.60)
                fallback_ty = float(np.median(ty_history)) if ty_history else 0.0
                h_curr_to_prev = _translation_homography(fallback_tx, fallback_ty)
                msg = (
                    f"pair {i}->{i+1}: fallback translation "
                    f"tx={fallback_tx:.1f}, ty={fallback_ty:.1f}, reason={gate_reason}"
                )
            else:
                # If fallback disabled, freeze current transform (skip this frame's motion update).
                h_curr_to_prev = np.eye(3, dtype=np.float64)
                msg = f"pair {i}->{i+1}: skipped update, reason={gate_reason}"
            pair_logs.append(msg)
            print(msg)
        else:
            h_curr_to_prev = best["h_curr_to_prev"]
            tx = float(h_curr_to_prev[0, 2])
            ty = float(h_curr_to_prev[1, 2])
            if np.isfinite(tx) and np.isfinite(ty):
                tx_history.append(tx)
                ty_history.append(ty)

            inliers = int(best["inlier_count"])
            total = int(len(best["matches"]))
            ratio = float(best["inlier_ratio"])
            msg = (
                f"pair {i}->{i+1}: matches={total}, inliers={inliers}, "
                f"ratio={ratio:.3f}, sample_thresh={best['sample_thresh']:.4f}, "
                f"samples={best['num_samples']}, scale={best['match_scale']:.2f}"
            )
            pair_logs.append(msg)
            print(msg)

        t_curr = transforms_to_ref[-1] @ h_curr_to_prev
        if abs(t_curr[2, 2]) > 1e-8:
            t_curr = t_curr / t_curr[2, 2]
        transforms_to_ref.append(t_curr)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return transforms_to_ref, pair_logs


def _compute_canvas(images, transforms):
    all_points = []

    for img, t in zip(images, transforms):
        h, w = img.shape[:2]
        corners = np.array(
            [[0, 0], [w, 0], [w, h], [0, h]],
            dtype=np.float32,
        ).reshape(-1, 1, 2)
        warped = cv.perspectiveTransform(corners, t.astype(np.float64)).reshape(-1, 2)
        all_points.append(warped)

    points = np.vstack(all_points)
    min_x = float(np.floor(points[:, 0].min()))
    min_y = float(np.floor(points[:, 1].min()))
    max_x = float(np.ceil(points[:, 0].max()))
    max_y = float(np.ceil(points[:, 1].max()))

    canvas_w = int(max_x - min_x + 2)
    canvas_h = int(max_y - min_y + 2)

    translate = _translation_homography(-min_x, -min_y)
    return translate, canvas_w, canvas_h


def blend_images_with_transforms(images, transforms, empty_threshold=2, mask_erode_px=1):
    translate, canvas_w, canvas_h = _compute_canvas(images, transforms)

    panorama = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
    erode_kernel = None
    if mask_erode_px > 0:
        k = 2 * mask_erode_px + 1
        erode_kernel = np.ones((k, k), dtype=np.uint8)

    for idx, (img, t) in enumerate(zip(images, transforms)):
        m = translate @ t
        warped = cv.warpPerspective(img, m, (canvas_w, canvas_h), flags=cv.INTER_LINEAR)

        mask_src = np.ones(img.shape[:2], dtype=np.uint8)
        geom_mask = cv.warpPerspective(mask_src, m, (canvas_w, canvas_h), flags=cv.INTER_NEAREST)
        if erode_kernel is not None:
            geom_mask = cv.erode(geom_mask, erode_kernel, iterations=1)
        geom_mask = geom_mask > 0

        # Drop near-black border pixels caused by interpolation at warp boundaries.
        intensity_mask = np.sum(warped, axis=2) > empty_threshold
        new_mask = geom_mask & intensity_mask
        if not np.any(new_mask):
            continue

        warped_f = warped.astype(np.float32)
        if idx == 0:
            panorama[new_mask] = warped_f[new_mask]
            continue

        existing_mask = np.any(panorama > empty_threshold, axis=2)
        both_mask = existing_mask & new_mask
        only_new_mask = (~existing_mask) & new_mask

        panorama[only_new_mask] = warped_f[only_new_mask]
        panorama[both_mask] = (panorama[both_mask] + warped_f[both_mask]) / 2.0

    return np.clip(panorama, 0, 255).astype(np.uint8)


def process_subfolder(
    subfolder,
    roma_model,
    device,
    fov_degrees=20,
    dataset_dir=DEFAULT_DATASET_DIR,
    use_gpu=False,
    num_samples=1200,
    match_scale=0.75,
    reproj_threshold=3.0,
    results_dir_name="results_roma",
    enable_spherical_warp=True,
    max_pairs=None,
    enable_homography_gate=True,
    min_inlier_ratio=0.35,
    enable_fallback_translation=True,
):
    images = read_images(subfolder, dataset_dir=dataset_dir)
    if len(images) < 2:
        print(f"Not enough images in {subfolder} for panorama.")
        return None

    if max_pairs is not None:
        images = images[: max_pairs + 1]

    if enable_spherical_warp:
        images = [spherical_warp(img, fov_degrees, use_gpu=use_gpu, device=device) for img in images]

    transforms, _ = compute_pairwise_chain(
        images,
        roma_model=roma_model,
        device=device,
        num_samples=num_samples,
        reproj_threshold=reproj_threshold,
        match_scale=match_scale,
        enable_homography_gate=enable_homography_gate,
        min_inlier_ratio=min_inlier_ratio,
        enable_fallback_translation=enable_fallback_translation,
    )

    panorama = blend_images_with_transforms(images, transforms)

    results_dir = os.path.join(dataset_dir, results_dir_name)
    os.makedirs(results_dir, exist_ok=True)
    final_save_path = os.path.join(results_dir, f"{subfolder}_result.png")
    cv.imwrite(final_save_path, panorama)
    print(f"Final panorama saved in {final_save_path}")
    return final_save_path


def list_available_subfolders(dataset_dir=DEFAULT_DATASET_DIR):
    return {f.name for f in os.scandir(dataset_dir) if f.is_dir()}


def run_selected_subfolders(
    subfolder_fov_map=None,
    dataset_dir=DEFAULT_DATASET_DIR,
    use_gpu=True,
    num_samples=1200,
    match_scale=0.75,
    reproj_threshold=3.0,
    sample_thresh=0.05,
    sample_mode="threshold",
    coarse_res=560,
    upsample_res=864,
    upsample_preds=False,
    results_dir_name="results_roma",
    enable_spherical_warp=True,
    max_pairs=None,
    enable_homography_gate=True,
    min_inlier_ratio=0.35,
    enable_fallback_translation=True,
):
    selected = subfolder_fov_map or SUBFOLDER_FOV_MAP
    dataset_dir = resolve_dataset_dir(dataset_dir)
    available_subfolders = list_available_subfolders(dataset_dir)
    configure_runtime_cache()

    gpu_enabled, device = resolve_compute_device(use_gpu=use_gpu)
    print(f"Compute device: {'cuda' if gpu_enabled else 'cpu'}")
    print(f"Dataset directory: {dataset_dir}")

    roma_model = build_roma_matcher(
        device=device,
        coarse_res=coarse_res,
        upsample_res=upsample_res,
        sample_thresh=sample_thresh,
        sample_mode=sample_mode,
        upsample_preds=upsample_preds,
    )

    for subfolder, fov_degrees in selected.items():
        if subfolder not in available_subfolders:
            print(f"Skipping {subfolder}: not found in {dataset_dir}")
            continue

        print(f"\nProcessing {subfolder} ...")
        process_subfolder(
            subfolder=subfolder,
            roma_model=roma_model,
            device=device,
            fov_degrees=fov_degrees,
            dataset_dir=dataset_dir,
            use_gpu=gpu_enabled,
            num_samples=num_samples,
            match_scale=match_scale,
            reproj_threshold=reproj_threshold,
            results_dir_name=results_dir_name,
            enable_spherical_warp=enable_spherical_warp,
            max_pairs=max_pairs,
            enable_homography_gate=enable_homography_gate,
            min_inlier_ratio=min_inlier_ratio,
            enable_fallback_translation=enable_fallback_translation,
        )


def parse_args():
    parser = argparse.ArgumentParser(description="RoMa-based panorama stitching (fast chain mode)")
    parser.add_argument(
        "subfolder",
        nargs="?",
        default=None,
        help="Process only this subfolder (e.g. carmel). If omitted, default set is processed.",
    )
    parser.add_argument(
        "--dataset-dir",
        default=DEFAULT_DATASET_DIR,
        help="Dataset root directory that contains subfolders.",
    )
    parser.add_argument(
        "--fov",
        type=float,
        default=None,
        help="Override FOV for selected subfolder.",
    )
    parser.add_argument(
        "--no-gpu",
        action="store_true",
        help="Force CPU mode.",
    )
    parser.add_argument(
        "--disable-spherical",
        action="store_true",
        help="Disable spherical warping.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=1200,
        help="RoMa sampled matches per pair.",
    )
    parser.add_argument(
        "--match-scale",
        type=float,
        default=0.75,
        help="Downscale factor for RoMa matching (0<scale<=1).",
    )
    parser.add_argument(
        "--reproj-thresh",
        type=float,
        default=3.0,
        help="RANSAC reprojection threshold.",
    )
    parser.add_argument(
        "--sample-thresh",
        type=float,
        default=0.05,
        help="RoMa sample threshold.",
    )
    parser.add_argument(
        "--sample-mode",
        type=str,
        default="threshold",
        choices=["threshold", "threshold_balanced"],
        help="RoMa sampling mode.",
    )
    parser.add_argument(
        "--coarse-res",
        type=int,
        default=560,
        help="RoMa coarse resolution (multiple of 14).",
    )
    parser.add_argument(
        "--upsample-res",
        type=int,
        default=864,
        help="RoMa upsample resolution.",
    )
    parser.add_argument(
        "--enable-upsample-preds",
        action="store_true",
        help="Enable RoMa upsample prediction (slower, potentially more accurate).",
    )
    parser.add_argument(
        "--results-dir-name",
        type=str,
        default="results_roma",
        help="Output directory name under dataset root.",
    )
    parser.add_argument(
        "--max-pairs",
        type=int,
        default=None,
        help="Debug: process first N pairs only.",
    )
    parser.add_argument(
        "--disable-homography-gate",
        action="store_true",
        help="Disable homography sanity gate.",
    )
    parser.add_argument(
        "--min-inlier-ratio",
        type=float,
        default=0.35,
        help="Minimum inlier ratio required by homography gate.",
    )
    parser.add_argument(
        "--disable-fallback-translation",
        action="store_true",
        help="Disable fallback translation when matching/gate fails.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    use_gpu = not args.no_gpu
    enable_spherical_warp = not args.disable_spherical
    enable_homography_gate = not args.disable_homography_gate
    enable_fallback_translation = not args.disable_fallback_translation

    if args.subfolder:
        fov_value = args.fov if args.fov is not None else SUBFOLDER_FOV_MAP.get(args.subfolder, 20)
        run_selected_subfolders(
            subfolder_fov_map={args.subfolder: fov_value},
            dataset_dir=args.dataset_dir,
            use_gpu=use_gpu,
            num_samples=args.num_samples,
            match_scale=args.match_scale,
            reproj_threshold=args.reproj_thresh,
            sample_thresh=args.sample_thresh,
            sample_mode=args.sample_mode,
            coarse_res=args.coarse_res,
            upsample_res=args.upsample_res,
            upsample_preds=args.enable_upsample_preds,
            results_dir_name=args.results_dir_name,
            enable_spherical_warp=enable_spherical_warp,
            max_pairs=args.max_pairs,
            enable_homography_gate=enable_homography_gate,
            min_inlier_ratio=args.min_inlier_ratio,
            enable_fallback_translation=enable_fallback_translation,
        )
    else:
        run_selected_subfolders(
            dataset_dir=args.dataset_dir,
            use_gpu=use_gpu,
            num_samples=args.num_samples,
            match_scale=args.match_scale,
            reproj_threshold=args.reproj_thresh,
            sample_thresh=args.sample_thresh,
            sample_mode=args.sample_mode,
            coarse_res=args.coarse_res,
            upsample_res=args.upsample_res,
            upsample_preds=args.enable_upsample_preds,
            results_dir_name=args.results_dir_name,
            enable_spherical_warp=enable_spherical_warp,
            max_pairs=args.max_pairs,
            enable_homography_gate=enable_homography_gate,
            min_inlier_ratio=args.min_inlier_ratio,
            enable_fallback_translation=enable_fallback_translation,
        )
