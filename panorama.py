#python panorama.py carmel --dataset-dir dataset
import glob
import os
import argparse
import numpy as np
import cv2 as cv
import warnings
try:
    import torch
except ImportError:
    torch = None

warnings.filterwarnings("ignore")

DEFAULT_DATASET_DIR = "dataset"
SUBFOLDER_FOV_MAP = {
    "carmel": 35,
    "fishbowl": 35,
    "goldengate": 20,
    "hotel": 35,
    "yard": 65,
}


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
    if use_gpu and torch is not None and torch.cuda.is_available():
        return True, torch.device("cuda")
    if use_gpu:
        print("CUDA bulunamadi; CPU ile devam ediliyor.")
    return False, None


def read_images(subfolder, dataset_dir=DEFAULT_DATASET_DIR):
    path = os.path.join(dataset_dir, subfolder, "*")
    images_path = sorted(glob.glob(path))
    valid_ext = (".png", ".jpg", ".jpeg")
    images_array = []
    for img_path in images_path:
        filename = os.path.basename(img_path).lower()
        if filename == "result.png":
            continue
        if not filename.endswith(valid_ext):
            continue
        img = cv.imread(img_path)
        if img is not None:
            images_array.append(img)
    return images_array


# Function to extract and match features between two images using FLANN-based matcher
def extract_and_match_features(left_img, right_img):
    # Initialize SIFT detector
    sift = cv.SIFT_create()
    # Detect and compute keypoints and descriptors
    left_kps, left_des = sift.detectAndCompute(left_img, None)
    right_kps, right_des = sift.detectAndCompute(right_img, None)
    if left_des is None or right_des is None:
        return np.empty((0, 4), dtype=np.float32)
    # FLANN parameters and initialization
    index_params = dict(algorithm=1, trees=5)
    search_params = dict(checks=50)
    flann = cv.FlannBasedMatcher(index_params, search_params)
    # Match descriptors
    matches = flann.knnMatch(left_des, right_des, k=2)
    # Apply Lowe's ratio test
    good_matches = [m for pair in matches if len(pair) == 2 for m, n in [pair] if m.distance < 0.7 * n.distance]
    if len(good_matches) < 4:
        return np.empty((0, 4), dtype=np.float32)
    # Extract coordinates
    pts_left = np.float32([left_kps[m.queryIdx].pt for m in good_matches])
    pts_right = np.float32([right_kps[m.trainIdx].pt for m in good_matches])
    return np.hstack((pts_left, pts_right))




# Function to calculate homography matrix
def homography(matches):
    matrix = []
    for match in matches:
        x1, y1, x2, y2 = match
        matrix.append([x1, y1, 1, 0, 0, 0, -x1 * x2, -x2 * y1, -x2])
        matrix.append([0, 0, 0, x1, y1, 1, -y2 * x1, -y2 * y1, -y2])
    matrix = np.reshape(matrix, (-1, 9))
    U, S, Vt = np.linalg.svd(matrix)
    h = Vt[-1].reshape(3, 3)
    return h / h[2, 2]

# Function to perform RANSAC algorithm
def ransac(matches, threshold, max_iter):
    if len(matches) < 4:
        return np.empty((0, 4), dtype=np.float32), None
    best_inliers = []
    best_homography = None
    for i in range(max_iter):
        # Randomly select 4 matches
        selected_matches = matches[np.random.choice(len(matches), 4, replace=False)]
        h = homography(selected_matches)

        # Calculate inliers
        inliers = []
        for match in matches:
            p1 = np.append(match[:2], 1)
            p2 = match[2:4]
            p2_projected = np.dot(h, p1)
            p2_projected /= p2_projected[2]
            error = np.linalg.norm(p2 - p2_projected[:2])
            if error < threshold:
                inliers.append(match)

        # Update best homography if current one has more inliers
        if len(inliers) > len(best_inliers):
            best_inliers = inliers
            best_homography = h

    if len(best_inliers) < 4 or best_homography is None:
        return np.empty((0, 4), dtype=np.float32), None
    return np.array(best_inliers), best_homography

# %%
# Plot same key points between two images
def plot_inlines(left_img, right_img, matches):
    if matches is None or len(matches) == 0:
        return None
    left_kps = matches[:, :2]
    right_kps = matches[:, 2:4]
    matches = [cv.DMatch(_imgIdx=0, _queryIdx=i, _trainIdx=i, _distance=0) for i in range(len(matches))]
    kp_left = [cv.KeyPoint(x=point[0], y=point[1], size=1) for point in left_kps]
    kp_right = [cv.KeyPoint(x=point[0], y=point[1], size=1) for point in right_kps]
    return cv.drawMatches(left_img, kp_left, right_img, kp_right, matches, None)

# %%
def warp_to_l(image, homograph):
    x, y, z = image.shape
    vertices = [[0, 0], [y, 0], [y, x], [0, x]]
    vertices_new = []
    for vertice in vertices:
        vertice = np.append(np.array(vertice), 1)
        vertices_new.append(np.matmul(homograph, vertice))
    vertices_new = np.array(vertices_new).T
    min_x = min(vertices_new[0] / vertices_new[2])
    min_y = min(vertices_new[1] / vertices_new[2])
    translation_mat = np.array([[1, 0, -min_x], [0, 1, -min_y], [0, 0, 1]])
    homograph = np.dot(translation_mat, homograph)
    x_new = int(round(abs(min_y) + x))
    y_new = int(round(abs(min_x) + y))
    size = (y_new, x_new)
    warped_img = cv.warpPerspective(src=image, M=homograph, dsize=size)
    return warped_img, (min_x, min_y)

def move_to_r(image, move):
    p = move[0]
    q = move[1]
    new_move = np.array([[1, 0, -p], [0, 1, -q], [0, 0, 1]])
    x, y, z = image.shape
    x_new = int(round(abs(q) + x))
    y_new = int(round(abs(p) + y))
    s = (y_new, x_new)
    moved_img = cv.warpPerspective(src=image, M=new_move, dsize=s)
    return moved_img


def sew_image(left_image, right_image, homograph, use_gpu=False, device=None):
    # Warp the left and right images
    action_l, move = warp_to_l(left_image, homograph)
    action_r = move_to_r(right_image, move)

    h_r, w_r = action_r.shape[:2]
    action_l = action_l[:h_r, :w_r].astype(np.float32)
    action_r = action_r.astype(np.float32)

    if use_gpu and torch is not None and device is not None:
        left_t = torch.from_numpy(action_l).to(device)
        right_t = torch.from_numpy(action_r).to(device)

        left_mask = torch.any(left_t != 0, dim=2, keepdim=True)
        right_mask = torch.any(right_t != 0, dim=2, keepdim=True)

        out = torch.where(~left_mask & right_mask, right_t, left_t)
        both_mask = left_mask & right_mask
        out = torch.where(both_mask, (left_t + right_t) / 2.0, out)
        return out.clamp(0, 255).to(torch.uint8).cpu().numpy()

    left_mask = np.any(action_l != 0, axis=2, keepdims=True)
    right_mask = np.any(action_r != 0, axis=2, keepdims=True)
    out = np.where(~left_mask & right_mask, action_r, action_l)
    both_mask = left_mask & right_mask
    out = np.where(both_mask, (action_l + action_r) / 2.0, out)
    return np.clip(out, 0, 255).astype(np.uint8)

# %%
def spherical_warp(img, fov_degrees, use_gpu=False, device=None):
    h, w = img.shape[:2]
    # Calculate the focal length from the field of view
    fov = np.deg2rad(fov_degrees)
    focal_length = w / (2 * np.tan(fov / 2))

    if use_gpu and torch is not None and device is not None:
        img_t = torch.from_numpy(img).to(device=device, dtype=torch.float32)
        yy, xx = torch.meshgrid(
            torch.arange(h, device=device, dtype=torch.float32),
            torch.arange(w, device=device, dtype=torch.float32),
            indexing="ij"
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

def process_subfolder(
    subfolder,
    fov_degrees=20,
    dataset_dir=DEFAULT_DATASET_DIR,
    use_gpu=False,
    device=None,
    save_debug_matches=False,
):
    images = read_images(subfolder, dataset_dir=dataset_dir)
    if len(images) < 2:
        print(f"Not enough images in {subfolder} for panorama.")
        return

    # Apply spherical warping to each image
    images = [spherical_warp(img, fov_degrees, use_gpu=use_gpu, device=device) for img in images]

    left_image = images[0]
    stitched_any = False
    for i in range(1, len(images)):
        right_image = images[i]
        matches = extract_and_match_features(left_image, right_image)
        if len(matches) < 4:
            print(f"[{subfolder}] pair {i-1}->{i}: insufficient matches ({len(matches)}), skipped.")
            continue
        inliers, h = ransac(matches, 5, 1000)
        if h is None or len(inliers) < 4:
            print(f"[{subfolder}] pair {i-1}->{i}: RANSAC failed, skipped.")
            continue
        if save_debug_matches:
            debug_match_img = plot_inlines(left_image, right_image, inliers)
            if debug_match_img is not None:
                debug_dir = os.path.join(dataset_dir, "results", "debug_matches", subfolder)
                os.makedirs(debug_dir, exist_ok=True)
                debug_path = os.path.join(debug_dir, f"pair_{i-1:02d}_{i:02d}.png")
                cv.imwrite(debug_path, debug_match_img)
        stitched = sew_image(left_image, right_image, h, use_gpu=use_gpu, device=device)
        # Update left_image for the next iteration
        left_image = stitched
        stitched_any = True

    # Save final panoramic result under dataset_dir/results as <subfolder>_result.png
    results_dir = os.path.join(dataset_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    final_save_path = os.path.join(results_dir, f"{subfolder}_result.png")
    cv.imwrite(final_save_path, left_image)
    if not stitched_any:
        print(f"[{subfolder}] no successful stitch; saved base image as result.")
    print(f"Final panorama saved in {final_save_path}")


# %%
def list_available_subfolders(dataset_dir=DEFAULT_DATASET_DIR):
    return {f.name for f in os.scandir(dataset_dir) if f.is_dir()}


def run_selected_subfolders(
    subfolder_fov_map=None,
    dataset_dir=DEFAULT_DATASET_DIR,
    use_gpu=True,
    save_debug_matches=False,
):
    selected = subfolder_fov_map or SUBFOLDER_FOV_MAP
    dataset_dir = resolve_dataset_dir(dataset_dir)
    available_subfolders = list_available_subfolders(dataset_dir)
    gpu_enabled, device = resolve_compute_device(use_gpu=use_gpu)
    print(f"Compute device: {'cuda' if gpu_enabled else 'cpu'}")
    print(f"Dataset directory: {dataset_dir}")

    for subfolder, fov_degrees in selected.items():
        if subfolder not in available_subfolders:
            print(f"Skipping {subfolder}: not found in {dataset_dir}")
            continue
        process_subfolder(
            subfolder,
            fov_degrees=fov_degrees,
            dataset_dir=dataset_dir,
            use_gpu=gpu_enabled,
            device=device,
            save_debug_matches=save_debug_matches,
        )


def parse_args():
    parser = argparse.ArgumentParser(description="Panorama stitching runner")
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
        help="Override FOV for the selected subfolder.",
    )
    parser.add_argument(
        "--no-gpu",
        action="store_true",
        help="Force CPU mode.",
    )
    parser.add_argument(
        "--save-debug-matches",
        action="store_true",
        help="Save match-visualization images instead of opening GUI windows.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    use_gpu = not args.no_gpu
    dataset_dir = resolve_dataset_dir(args.dataset_dir)

    if args.subfolder:
        gpu_enabled, device = resolve_compute_device(use_gpu=use_gpu)
        print(f"Compute device: {'cuda' if gpu_enabled else 'cpu'}")
        print(f"Dataset directory: {dataset_dir}")
        fov_value = args.fov if args.fov is not None else SUBFOLDER_FOV_MAP.get(args.subfolder, 20)
        process_subfolder(
            args.subfolder,
            fov_degrees=fov_value,
            dataset_dir=dataset_dir,
            use_gpu=gpu_enabled,
            device=device,
            save_debug_matches=args.save_debug_matches,
        )
    else:
        run_selected_subfolders(
            dataset_dir=dataset_dir,
            use_gpu=use_gpu,
            save_debug_matches=args.save_debug_matches,
        )
