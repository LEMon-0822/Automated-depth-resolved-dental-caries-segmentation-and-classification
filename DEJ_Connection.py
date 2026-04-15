import os
import argparse
from typing import Optional, List, Tuple
import matplotlib.pyplot as plt
import numpy as np
import cv2
from skimage.morphology import skeletonize


def binarize_otsu(gray: np.ndarray) -> np.ndarray:
    """gray(uint8) -> binary01(0/1), foreground=1"""
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # foreground(획)이 흰색(255)이 되도록 뒤집기
    if np.sum(th == 255) > np.sum(th == 0):
        th = 255 - th

    return (th == 255).astype(np.uint8)


def skeletonize_u8(binary01: np.ndarray) -> np.ndarray:
    return skeletonize(binary01.astype(bool)).astype(np.uint8)


def get_endpoints(comp01: np.ndarray) -> np.ndarray:
    """
    endpoint: 8-neighborhood 이웃 수가 1인 스켈 픽셀
    return (N,2) [y,x]
    """
    neigh = cv2.filter2D(comp01, -1, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT)
    deg = neigh - comp01
    ends = (comp01 == 1) & (deg == 1)
    ys, xs = np.nonzero(ends)
    if len(ys) == 0:
        return np.zeros((0, 2), dtype=np.int32)
    return np.stack([ys, xs], axis=1).astype(np.int32)


def trace_direction(component01: np.ndarray, start_yx: np.ndarray, steps: int = 20) -> Optional[np.ndarray]:
    """
    start_yx(대개 endpoint)에서 안쪽으로 따라가며 방향(unit, (x,y)) 추정.
    return: endpoint->inside 방향
    """
    y0, x0 = map(int, start_yx)
    prev = None
    cur = (y0, x0)

    for _ in range(steps):
        y, x = cur
        nbrs = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                y2, x2 = y + dy, x + dx
                if 0 <= y2 < component01.shape[0] and 0 <= x2 < component01.shape[1]:
                    if component01[y2, x2] == 1:
                        if prev is None or (y2, x2) != prev:
                            nbrs.append((y2, x2))

        if not nbrs:
            break

        # 분기점이면 이전 진행방향과 가장 일직선인 후보 선택
        if prev is not None and len(nbrs) > 1:
            v_prev = np.array([cur[1] - prev[1], cur[0] - prev[0]], dtype=float)  # (x,y)
            v_prev /= (np.linalg.norm(v_prev) + 1e-9)

            best_dot = -1e9
            best_n = nbrs[0]
            for n in nbrs:
                v = np.array([n[1] - cur[1], n[0] - cur[0]], dtype=float)
                v /= (np.linalg.norm(v) + 1e-9)
                dot = float(v_prev.dot(v))
                if dot > best_dot:
                    best_dot = dot
                    best_n = n
            nxt = best_n
        else:
            nxt = nbrs[0]

        prev = cur
        cur = nxt

    v = np.array([cur[1] - x0, cur[0] - y0], dtype=float)  # (x,y)
    n = np.linalg.norm(v)
    if n < 1e-6:
        return None
    return v / n


def bezier_curve(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, n: int) -> np.ndarray:
    """cubic bezier samples -> (n,2) [x,y]"""
    t = np.linspace(0.0, 1.0, max(2, n))
    curve = (
        ((1 - t) ** 3)[:, None] * p0
        + (3 * (1 - t) ** 2 * t)[:, None] * p1
        + (3 * (1 - t) * t ** 2)[:, None] * p2
        + (t ** 3)[:, None] * p3
    )
    return curve


def local_max(dt: np.ndarray, y: int, x: int, r: int = 7) -> float:
    y0, y1 = max(0, y - r), min(dt.shape[0], y + r + 1)
    x0, x1 = max(0, x - r), min(dt.shape[1], x + r + 1)
    return float(dt[y0:y1, x0:x1].max())


def connect_pair_on_skeleton(
    skel01: np.ndarray,
    compA01: np.ndarray,
    compB01: np.ndarray,
    p_yx: np.ndarray,
    q_yx: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    p(A) -> q(B) 를 베지어로 연결해 스켈레톤을 갱신
    return: (updated_skeleton01, polyline(N,1,2) [x,y])
    """
    y0, x0 = map(int, p_yx)
    y3, x3 = map(int, q_yx)

    p0 = np.array([x0, y0], dtype=float)
    p3 = np.array([x3, y3], dtype=float)

    # endpoint -> inside 방향
    d0_in = trace_direction(compA01, p_yx, steps=20)
    d1_in = trace_direction(compB01, q_yx, steps=20)

    gap = p3 - p0
    gap_unit = gap / (np.linalg.norm(gap) + 1e-9)

    # endpoint에서 gap 쪽(바깥)으로 나가는 방향
    d0_out = gap_unit if d0_in is None else (-d0_in)
    d1_out = (-gap_unit) if d1_in is None else (-d1_in)

    dist = float(np.linalg.norm(p3 - p0))
    alpha = min(80.0, max(10.0, 0.35 * dist))

    # 시작점: 곡선이 gap 방향으로 나가게
    p1 = p0 + alpha * d0_out
    # 끝점: 곡선이 endpoint에서 compB의 inside 방향(d1_in)으로 들어오게
    p2 = p3 + alpha * d1_out

    curve = bezier_curve(p0, p1, p2, p3, n=int(dist * 2))
    pts = np.round(curve).astype(np.int32)

    h, w = skel01.shape
    pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)  # x
    pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)  # y
    poly = pts.reshape(-1, 1, 2)

    sk_new = skel01.copy()
    cv2.polylines(sk_new, [poly], False, 1, thickness=1, lineType=cv2.LINE_8)
    sk_new = skeletonize(sk_new.astype(bool)).astype(np.uint8)

    return sk_new, poly


def connect_left_to_right(gray: np.ndarray, min_size: int = 10):
    """
    컴포넌트를 x 좌표 기준으로 좌→우 정렬 후,
    (1-2), (2-3), ... 순서대로 체인처럼 연결
    """
    binary01 = binarize_otsu(gray)

    skel01 = skeletonize_u8(binary01)

    # 작은 잡음 컴포넌트 제거
    num, labels = cv2.connectedComponents(skel01, connectivity=8)
    counts = np.bincount(labels.reshape(-1))
    keep_ids = [cid for cid in range(1, num) if counts[cid] >= min_size]

    if len(keep_ids) <= 1:
        # 연결할 게 없음
        overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        return binary01, skel01, (binary01 * 255).astype(np.uint8), overlay, []

    skel01 = (skel01 & np.isin(labels, keep_ids).astype(np.uint8)).astype(np.uint8)

    # 다시 라벨링
    num, labels = cv2.connectedComponents(skel01, connectivity=8)
    # cv2.imwrite(os.path.join('Figure_out', 'figure_1.png'), labels)
    # plt.imsave(os.path.join('Figure_out', 'figure_1.png'), labels, cmap='gray')
    # 각 컴포넌트 x 정보로 정렬 (xmin -> xmean)
    comps = []
    for cid in range(1, num):
        ys, xs = np.where(labels == cid)
        if len(xs) == 0:
            continue
        comps.append((cid, int(xs.min()), float(xs.mean())))
    comps_sorted = sorted(comps, key=lambda t: (t[1], t[2]))
    order = [cid for cid, _, _ in comps_sorted]

    dt = cv2.distanceTransform((binary01 * 255).astype(np.uint8), cv2.DIST_L2, 5)
    plt.imsave(os.path.join('Figure_out', 'figure_2.png'), dt, cmap='gray')
    # plt.imshow(dt, cmap='gray')
    # plt.show()
    polys: List[np.ndarray] = []
    sk_work = skel01.copy()

    # ⚠️ 방향/endpoint는 "원래 조각(compA/compB)" 기준으로 잡는 게 안정적이라 labels를 그대로 씀
    for i in range(len(order) - 1):
        idA, idB = order[i], order[i + 1]
        compA = (labels == idA).astype(np.uint8)
        compB = (labels == idB).astype(np.uint8)

        eA = get_endpoints(compA)
        eB = get_endpoints(compB)

        if len(eA) == 0 or len(eB) == 0:
            # endpoint가 없으면 가장 가까운 스켈 픽셀끼리
            yA, xA = np.where(compA == 1)
            yB, xB = np.where(compB == 1)
            A = np.stack([yA, xA], axis=1)
            B = np.stack([yB, xB], axis=1)
            dists = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=2))
            idx = np.unravel_index(np.argmin(dists), dists.shape)
            p, q = A[idx[0]], B[idx[1]]
        else:
            # 기본: A의 가장 오른쪽 endpoint, B의 가장 왼쪽 endpoint
            p = eA[np.argmax(eA[:, 1])]
            q = eB[np.argmin(eB[:, 1])]

            # 만약 p.x > q.x (순서가 뒤틀리는 상황)면,
            # x(p) <= x(q) 조건을 만족하는 endpoint pair 중 가장 가까운 것 선택
            if p[1] > q[1]:
                dists = np.sqrt(((eA[:, None, :] - eB[None, :, :]) ** 2).sum(axis=2))
                mask_lr = eA[:, None, 1] <= eB[None, :, 1]
                if mask_lr.any():
                    d2 = np.where(mask_lr, dists, np.inf)
                    idx = np.unravel_index(np.argmin(d2), d2.shape)
                else:
                    idx = np.unravel_index(np.argmin(dists), dists.shape)
                p, q = eA[idx[0]], eB[idx[1]]

        sk_work, poly = connect_pair_on_skeleton(sk_work, compA, compB, p, q)

        polys.append(poly)

    # 두께 유지 연결 + 오버레이
    connected_bin = (binary01 * 255).astype(np.uint8)

    overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    for poly in polys:
        x0, y0 = poly[0, 0]
        x1, y1 = poly[-1, 0]
        r0 = local_max(dt, int(y0), int(x0), r=7)
        r1 = local_max(dt, int(y1), int(x1), r=7)
        thickness = int(max(1, round(2.0 * max(r0, r1))))
        thickness = min(thickness, 64)

        cv2.polylines(connected_bin, [poly], False, 255, thickness=thickness, lineType=cv2.LINE_AA)
        cv2.polylines(overlay, [poly], False, (0, 0, 255), thickness=thickness, lineType=cv2.LINE_AA)

    connected_bin = ((connected_bin > 127).astype(np.uint8) * 255)

    return binary01, sk_work, connected_bin, overlay, polys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--outdir", default="./out")
    ap.add_argument("--min_size", type=int, default=10)
    args = ap.parse_args()

    img_lst = os.listdir(args.input)
    for _name in img_lst:
        if _name.endswith('JPEG') or _name.endswith('bmp'):
            gray = cv2.imread(os.path.join(args.input, _name), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise FileNotFoundError(f"Cannot read image: {_name}")

            binary01, skel_connected01, connected_bin, overlay, polys = connect_left_to_right(gray, min_size=args.min_size)

            os.makedirs(args.outdir, exist_ok=True)
            base = os.path.splitext(os.path.basename(_name))[0]

            # cv2.imwrite(os.path.join(args.outdir, f"{base}_binary.png"), (binary01 * 255).astype(np.uint8))
            # cv2.imwrite(os.path.join(args.outdir, f"{base}_skeleton_connected_lr.png"), (skel_connected01 * 255).astype(np.uint8))
            cv2.imwrite(os.path.join(args.outdir, f"{base}.png"), connected_bin)
            # cv2.imwrite(os.path.join(args.outdir, f"{base}_overlay_lr.png"), overlay)

            print("[DONE]")
            print("  components connected (LR chain):", max(0, len(polys)))
            print("  outdir:", args.outdir)


if __name__ == "__main__":
    main()