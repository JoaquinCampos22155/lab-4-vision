import cv2
import numpy as np
from pathlib import Path

# ============================================================
# Config
# ============================================================
IMG_FRONT = "fotofrontal.jpeg"
IMG_LEFT  = "fotoizquierda.jpeg"
IMG_UP    = "fotoarriba.jpeg"   # (ojo: en tu screenshot anterior era fotorarriba.jpeg)

USE_SIFT = True
RATIO_TEST = 0.75
SHOW_WINDOWS = False
OUTPUT_DIR = Path("outputs")

# RANSAC params
RANSAC_THRESHOLD = 3.0
RANSAC_PROB_SUCCESS = 0.99
N_CAP = 20000

# Stitching quality
FEATHER_RADIUS = 25     # más alto = transiciones más suaves
CROP_BLACK = True       # recorta bordes negros al final

# ============================================================
# Utils I/O
# ============================================================
def ensure_output_dir():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def safe_imshow(title, img):
    if not SHOW_WINDOWS:
        return
    try:
        cv2.imshow(title, img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except cv2.error:
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass

def save_image(name, img):
    ensure_output_dir()
    out_path = OUTPUT_DIR / name
    cv2.imwrite(str(out_path), img)
    print(f"✅ Guardado: {out_path}")

def save_matrix_txt(name, H):
    ensure_output_dir()
    out_path = OUTPUT_DIR / name
    with open(out_path, "w", encoding="utf-8") as f:
        for row in H:
            f.write(" ".join(f"{v:.10f}" for v in row) + "\n")
    print(f"✅ Guardado: {out_path}")

# ============================================================
# 1) Detección + Matcheo (SIFT/ORB) + visualización de ruido
# ============================================================
def create_detector():
    if USE_SIFT and hasattr(cv2, "SIFT_create"):
        det = cv2.SIFT_create(nfeatures=4000)
        norm = cv2.NORM_L2
        return det, norm, "SIFT"
    else:
        det = cv2.ORB_create(nfeatures=4000)
        norm = cv2.NORM_HAMMING
        return det, norm, "ORB"

def detect_and_compute(img, detector):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    kps, des = detector.detectAndCompute(gray, None)
    return kps, des

def match_descriptors(des1, des2, norm_type):
    matcher = cv2.BFMatcher(norm_type, crossCheck=False)
    return matcher.knnMatch(des1, des2, k=2)

def ratio_filter(knn_matches, ratio=0.75):
    good = []
    for pair in knn_matches:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < ratio * n.distance:
            good.append(m)
    return good

def draw_matches_image(img1, kps1, img2, kps2, matches, max_draw=250):
    if len(matches) == 0:
        return None

    if isinstance(matches[0], (list, tuple)):
        flat = [m[0] for m in matches if len(m) > 0]
    else:
        flat = matches

    flat = sorted(flat, key=lambda m: m.distance)[:max_draw]
    vis = cv2.drawMatches(
        img1, kps1, img2, kps2, flat, None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )
    return vis

# ============================================================
# 2) DLT (con normalización) - requerido exactamente 4 pares
# ============================================================
def normalize_points(pts):
    pts = np.asarray(pts, dtype=np.float64)
    mean = pts.mean(axis=0)
    std = pts.std(axis=0)
    std[std < 1e-9] = 1.0

    pts_norm = (pts - mean) / std

    T = np.array([
        [1.0/std[0], 0.0,       -mean[0]/std[0]],
        [0.0,       1.0/std[1], -mean[1]/std[1]],
        [0.0,       0.0,         1.0]
    ], dtype=np.float64)
    return pts_norm, T

def build_A_matrix(src_pts, dst_pts):
    A = []
    for (x, y), (u, v) in zip(src_pts, dst_pts):
        A.append([-x, -y, -1,  0,  0,  0,  u*x, u*y, u])
        A.append([ 0,  0,  0, -x, -y, -1,  v*x, v*y, v])
    return np.array(A, dtype=np.float64)

def dlt_homography(src_pts, dst_pts):
    src_pts = np.asarray(src_pts, dtype=np.float64)
    dst_pts = np.asarray(dst_pts, dtype=np.float64)

    src_n, T_src = normalize_points(src_pts)
    dst_n, T_dst = normalize_points(dst_pts)

    A = build_A_matrix(src_n, dst_n)
    _, _, Vt = np.linalg.svd(A)
    h = Vt[-1, :]
    Hn = h.reshape(3, 3)

    H = np.linalg.inv(T_dst) @ Hn @ T_src
    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    return H

def calcular_homografia_dlt(puntos_src, puntos_dst):
    puntos_src = np.asarray(puntos_src, dtype=np.float64)
    puntos_dst = np.asarray(puntos_dst, dtype=np.float64)
    if puntos_src.shape[0] != 4 or puntos_dst.shape[0] != 4:
        raise ValueError("calcular_homografia_dlt debe recibir EXACTAMENTE 4 pares de puntos.")
    # con N=4, A es 8x9 (cumple requisito)
    return dlt_homography(puntos_src, puntos_dst)

# ============================================================
# 3) RANSAC manual
# ============================================================
def project_points(H, pts):
    pts = np.asarray(pts, dtype=np.float64)
    ones = np.ones((pts.shape[0], 1), dtype=np.float64)
    ph = np.hstack([pts, ones])
    qh = (H @ ph.T).T
    q = qh[:, :2] / qh[:, 2:3]
    return q

def reprojection_errors(H, src_pts, dst_pts):
    proj = project_points(H, src_pts)
    return np.linalg.norm(proj - dst_pts, axis=1)

def ransac_homografia(src_pts, dst_pts, umbral=3.0, prob_exito=0.99):
    src_pts = np.asarray(src_pts, dtype=np.float64)
    dst_pts = np.asarray(dst_pts, dtype=np.float64)

    n = src_pts.shape[0]
    if n < 4:
        raise ValueError("Se necesitan al menos 4 matches para RANSAC.")

    s = 4
    best_inliers = np.zeros(n, dtype=bool)
    best_H = None

    w = 0.2

    def compute_N(w_):
        w_ = np.clip(w_, 1e-6, 0.999999)
        denom = np.log(1 - (w_ ** s))
        if abs(denom) < 1e-12:
            return 1
        return int(np.ceil(np.log(1 - prob_exito) / denom))

    N = min(compute_N(w), N_CAP)

    i = 0
    while i < N:
        idx = np.random.choice(n, 4, replace=False)
        H_test = calcular_homografia_dlt(src_pts[idx], dst_pts[idx])

        errs = reprojection_errors(H_test, src_pts, dst_pts)
        inliers = errs < umbral
        num_inliers = int(inliers.sum())

        if num_inliers > int(best_inliers.sum()):
            best_inliers = inliers
            best_H = H_test

            w = num_inliers / n
            N = min(max(compute_N(w), i + 1), N_CAP)

        i += 1

    if best_H is None or best_inliers.sum() < 4:
        raise RuntimeError("RANSAC falló: no se encontró una homografía confiable.")

    # Refinamiento: recalcular H con TODOS los inliers (SVD con N>=4)
    H_final = dlt_homography(src_pts[best_inliers], dst_pts[best_inliers])
    return H_final, best_inliers

# ============================================================
# Stitching MEJORADO: feather blending + crop
# ============================================================
def make_soft_mask(img, feather_radius=25):
    """Máscara suave (0..1) para blending."""
    mask = (img.sum(axis=2) > 0).astype(np.uint8) * 255
    if feather_radius <= 0:
        return (mask.astype(np.float32) / 255.0)

    k = feather_radius * 2 + 1
    blurred = cv2.GaussianBlur(mask, (k, k), 0)
    return (blurred.astype(np.float32) / 255.0)

def blend_images(base, overlay):
    """
    base y overlay: uint8 (H,W,3)
    retorna blend suave en zonas de traslape.
    """
    base_f = base.astype(np.float32)
    over_f = overlay.astype(np.float32)

    m_over = make_soft_mask(overlay, FEATHER_RADIUS)   # 0..1
    m_base = make_soft_mask(base, FEATHER_RADIUS)

    # si ambos tienen contenido, mezcla por pesos
    w_over = m_over
    w_base = m_base * (1.0 - m_over)  # preferir overlay donde overlay existe, pero sin tapar duro
    denom = (w_over + w_base)
    denom[denom < 1e-6] = 1.0

    out = (over_f * w_over[..., None] + base_f * w_base[..., None]) / denom[..., None]
    out = np.clip(out, 0, 255).astype(np.uint8)
    return out

def crop_black(img):
    """Recorta bordes negros con bounding box de pixeles no negros."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = gray > 0
    if not np.any(mask):
        return img
    ys, xs = np.where(mask)
    y0, y1 = ys.min(), ys.max()
    x0, x1 = xs.min(), xs.max()
    return img[y0:y1+1, x0:x1+1]

def warp_three_to_front_improved(front, left, up, H_left_to_front, H_up_to_front):
    hF, wF = front.shape[:2]
    corners_front = np.array([[0,0],[wF,0],[wF,hF],[0,hF]], dtype=np.float64)

    def warped_corners(img, H):
        h, w = img.shape[:2]
        c = np.array([[0,0],[w,0],[w,h],[0,h]], dtype=np.float64)
        return project_points(H, c)

    corners_left_w = warped_corners(left, H_left_to_front)
    corners_up_w   = warped_corners(up,   H_up_to_front)

    all_pts = np.vstack([corners_front, corners_left_w, corners_up_w])
    min_xy = np.floor(all_pts.min(axis=0)).astype(int)
    max_xy = np.ceil(all_pts.max(axis=0)).astype(int)

    tx = -min_xy[0] if min_xy[0] < 0 else 0
    ty = -min_xy[1] if min_xy[1] < 0 else 0

    W = max_xy[0] + tx
    Hh = max_xy[1] + ty

    T = np.array([[1,0,tx],
                  [0,1,ty],
                  [0,0, 1]], dtype=np.float64)

    # Canvas con front
    canvas = np.zeros((Hh, W, 3), dtype=np.uint8)
    canvas[ty:ty+hF, tx:tx+wF] = front

    # Warp left y blend
    left_w = cv2.warpPerspective(left, T @ H_left_to_front, (W, Hh))
    canvas = blend_images(canvas, left_w)

    # Warp up y blend
    up_w = cv2.warpPerspective(up, T @ H_up_to_front, (W, Hh))
    canvas = blend_images(canvas, up_w)

    if CROP_BLACK:
        canvas = crop_black(canvas)

    return canvas

# ============================================================
# Pipeline para un par de imágenes
# ============================================================
def extract_matched_points(kps1, kps2, matches):
    pts1 = np.array([kps1[m.queryIdx].pt for m in matches], dtype=np.float64)
    pts2 = np.array([kps2[m.trainIdx].pt for m in matches], dtype=np.float64)
    return pts1, pts2

def compute_H_from_images(img_src, img_dst, pair_name, umbral=3.0, prob=0.99):
    detector, norm, det_name = create_detector()
    print(f"Detector: {det_name}")

    kps1, des1 = detect_and_compute(img_src, detector)
    kps2, des2 = detect_and_compute(img_dst, detector)

    if des1 is None or des2 is None or len(kps1) < 10 or len(kps2) < 10:
        raise RuntimeError(f"[{pair_name}] No hay suficientes keypoints/descriptores.")

    knn = match_descriptors(des1, des2, norm)

    # 1c) RAW matches (con ruido)
    raw_vis = draw_matches_image(img_src, kps1, img_dst, kps2, knn, max_draw=250)
    if raw_vis is not None:
        save_image(f"raw_matches_{pair_name}.jpg", raw_vis)
        safe_imshow(f"RAW {pair_name}", raw_vis)

    # Ratio test
    good = ratio_filter(knn, ratio=RATIO_TEST)
    print(f"[{pair_name}] Matches buenos (ratio={RATIO_TEST}): {len(good)}")
    if len(good) < 10:
        raise RuntimeError(f"[{pair_name}] Muy pocos matches buenos. Prueba USE_SIFT=False o ajusta RATIO_TEST.")

    src_pts, dst_pts = extract_matched_points(kps1, kps2, good)

    # RANSAC manual
    H, inliers = ransac_homografia(src_pts, dst_pts, umbral=umbral, prob_exito=prob)
    inl = int(inliers.sum())
    tot = len(good)
    print(f"[{pair_name}] Inliers: {inl}/{tot}")

    # Inliers visualization
    inlier_matches = [m for m, ok in zip(good, inliers) if ok]
    inl_vis = draw_matches_image(img_src, kps1, img_dst, kps2, inlier_matches, max_draw=250)
    if inl_vis is not None:
        save_image(f"inliers_{pair_name}.jpg", inl_vis)
        safe_imshow(f"INLIERS {pair_name}", inl_vis)

    return H, inl, tot

# ============================================================
# Main
# ============================================================
def main():
    ensure_output_dir()

    for f in [IMG_FRONT, IMG_LEFT, IMG_UP]:
        if not Path(f).exists():
            raise FileNotFoundError(f"No se encontró {f} en la carpeta actual.")

    front = cv2.imread(IMG_FRONT)
    left  = cv2.imread(IMG_LEFT)
    up    = cv2.imread(IMG_UP)

    if front is None or left is None or up is None:
        raise RuntimeError("Alguna imagen no se pudo leer. Verifica nombres/extensiones.")

    H_left_to_front, inl1, tot1 = compute_H_from_images(
        left, front, "left_to_front",
        umbral=RANSAC_THRESHOLD, prob=RANSAC_PROB_SUCCESS
    )
    save_matrix_txt("H_left_to_front.txt", H_left_to_front)

    H_up_to_front, inl2, tot2 = compute_H_from_images(
        up, front, "up_to_front",
        umbral=RANSAC_THRESHOLD, prob=RANSAC_PROB_SUCCESS
    )
    save_matrix_txt("H_up_to_front.txt", H_up_to_front)

    # Panorama final mejorado (blending + crop)
    pano = warp_three_to_front_improved(front, left, up, H_left_to_front, H_up_to_front)
    save_image("panorama_final.jpg", pano)
    safe_imshow("Panorama FINAL", pano)

    with open(OUTPUT_DIR / "inliers_counts.txt", "w", encoding="utf-8") as f:
        f.write(f"left_to_front: inliers {inl1}/{tot1}\n")
        f.write(f"up_to_front:   inliers {inl2}/{tot2}\n")
        f.write(f"feather_radius: {FEATHER_RADIUS}\n")
        f.write(f"crop_black: {CROP_BLACK}\n")
    print(f"✅ Guardado: {OUTPUT_DIR / 'inliers_counts.txt'}")

    print("\nListo. Revisa la carpeta outputs/ para ver TODO lo exportado.")

if __name__ == "__main__":
    main()
