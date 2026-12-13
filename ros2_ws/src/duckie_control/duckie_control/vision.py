"""라인·정지선 검출 (R2). 입력은 카메라 영상(RGB)뿐이다.

1. RGB → HSV (OpenCV 범위: H 0~179, S·V 0~255)
2. 검은 라인: V ≤ black_v_max 그리고 S ≤ black_s_max  (측정: 라인 V≈90, 바닥 V≈239)
   화면 아래쪽 ROI(roi_top_frac·H ~ H)에서 검은 픽셀의 무게중심 x → 오차 e = cx − W/2 [px]
3. 빨간 정지선: Hue가 0 부근(0~red_h_low)과 179 부근(red_h_high~179) 두 범위를 합친 마스크 (S·V 하한 포함)
   행마다 빨간 픽셀 수를 세어, 화면 폭의 red_min_width_frac 이상인 행들을 정지선으로 본다
   (멀리 있는 빨간 큐브처럼 작은 빨간 물체는 이 폭 조건에서 걸러진다). 그 행들의 평균이 stop_row.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class VisionParams:
    roi_top_frac: float = 0.5
    black_v_max: int = 130
    black_s_max: int = 80
    min_line_pixels: int = 150
    red_h_low: int = 10
    red_h_high: int = 170
    red_s_min: int = 90
    red_v_min: int = 70
    red_min_width_frac: float = 0.25
    red_min_rows: int = 3


@dataclass
class VisionResult:
    line_found: bool
    cx: float
    error_px: float
    n_black: int
    stop_found: bool
    stop_row: float
    black_mask: np.ndarray
    red_mask: np.ndarray


def detect(rgb: np.ndarray, p: VisionParams) -> VisionResult:
    h, w = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    black = (vv <= p.black_v_max) & (ss <= p.black_s_max)
    red = (((hh <= p.red_h_low) | (hh >= p.red_h_high)) & (ss >= p.red_s_min) & (vv >= p.red_v_min))

    top = int(p.roi_top_frac * h)
    roi = black[top:, :]
    n_black = int(roi.sum())
    if n_black >= p.min_line_pixels:
        cols = np.nonzero(roi)[1]
        cx = float(cols.mean())
        line_found = True
    else:
        cx, line_found = w / 2.0, False

    row_counts = red.sum(axis=1)
    rows = np.nonzero(row_counts >= p.red_min_width_frac * w)[0]
    stop_found = len(rows) >= p.red_min_rows
    stop_row = float(rows.mean()) if stop_found else -1.0
    return VisionResult(line_found, cx, cx - w / 2.0, n_black, stop_found, stop_row,
                        black.astype(np.uint8), red.astype(np.uint8))


def draw_debug(rgb: np.ndarray, res: VisionResult, p: VisionParams, state: str, stop_row_target: float) -> np.ndarray:
    """시연·보고서용 디버그 영상: ROI, 라인 중심, 정지선 행, 상태."""
    out = rgb.copy()
    h, w = out.shape[:2]
    top = int(p.roi_top_frac * h)
    out[res.black_mask.astype(bool)] = (0.5 * out[res.black_mask.astype(bool)] + [0, 90, 0]).astype(np.uint8)
    cv2.rectangle(out, (0, top), (w - 1, h - 1), (255, 255, 0), 1)
    cv2.line(out, (w // 2, top), (w // 2, h - 1), (0, 0, 255), 1)
    if res.line_found:
        cv2.circle(out, (int(res.cx), (top + h) // 2), 5, (0, 255, 0), -1)
    cv2.line(out, (0, int(stop_row_target)), (w - 1, int(stop_row_target)), (255, 0, 255), 1)
    if res.stop_found:
        cv2.line(out, (0, int(res.stop_row)), (w - 1, int(res.stop_row)), (255, 128, 0), 2)
    cv2.putText(out, f'{state} e={res.error_px:+.0f}px', (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    return out
