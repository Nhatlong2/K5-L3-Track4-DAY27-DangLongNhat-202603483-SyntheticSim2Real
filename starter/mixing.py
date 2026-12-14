"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np

from lib.model import train_detector_head
from . import audit, curation, label_trust, sim_adapt


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    Lưu ý: phải nhân trọng số `n_b / N` cho từng khoảng, KHÔNG lấy trung bình cộng đều qua các khoảng!
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    error = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        count = int(np.count_nonzero(mask))
        if count:
            error += count / n * abs(float(y[mask].mean() - p[mask].mean()))
    return error


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """
    if not 0.0 <= alpha <= 0.95:
        raise ValueError("alpha phải nằm trong [0.0, 0.95]")
    n_real = len(real_y)
    n_synth = len(synth_y)
    if alpha == 0.0 or n_synth == 0:
        return real_X.copy(), real_y.copy(), np.ones(n_real, dtype=float)

    weights = np.concatenate([
        np.full(n_real, 1.0 - alpha),
        np.full(n_synth, alpha * n_real / n_synth),
    ])
    return np.concatenate([real_X, synth_X]), np.concatenate([real_y, synth_y]), weights


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày.

    Mỗi phần tử trong `sweep_rows` là một dict có:
        `{"alpha": float, "day_clear_f1": float, "day_clear_recall": float, "night_rain_recall": float}`.
    (Nếu bản ghi không có `day_clear_f1`, dùng `day_clear_recall` làm chỉ số bảo vệ thay thế.)

    Quy tắc:
        1. Dòng gốc (baseline) là dòng có `alpha` nhỏ nhất (thường là `0.0`).
        2. Ngưỡng bảo vệ ban ngày: chỉ số bảo vệ `guard = day_clear_f1` không được tụt quá `max_day_drop`
           so với dòng gốc (`guard + 1e-12 >= base_guard - max_day_drop`), VÀ `day_clear_recall` cũng không tụt quá `max_day_drop`.
        3. Trong các dòng hợp lệ (`eligible`), chọn dòng có `night_rain_recall` lớn nhất; nếu hoà (chênh <= 1e-9),
           ưu tiên `alpha` nhỏ hơn.

    Trả về dict gồm:
        `selected_alpha`, `baseline_day_clear_f1`, `min_allowed_day_clear_f1`,
        `selected_night_rain_recall`, `selected_day_clear_f1`, `selected_day_clear_recall`,
        `eligible_alphas`, `rejected_alphas`.
    """
    def day_f1(row):
        return row.get("day_clear_f1", row["day_clear_recall"])

    baseline = min(sweep_rows, key=lambda row: row["alpha"])
    baseline_f1 = day_f1(baseline)
    min_day_f1 = baseline_f1 - max_day_drop
    min_day_recall = baseline["day_clear_recall"] - max_day_drop
    eligible = []
    rejected = []
    for row in sweep_rows:
        if day_f1(row) + 1e-12 >= min_day_f1 and row["day_clear_recall"] + 1e-12 >= min_day_recall:
            eligible.append(row)
        else:
            rejected.append(row["alpha"])

    best_recall = max(row["night_rain_recall"] for row in eligible)
    best = min(
        (row for row in eligible if best_recall - row["night_rain_recall"] <= 1e-9),
        key=lambda row: row["alpha"],
    )
    return {
        "selected_alpha": best["alpha"],
        "baseline_day_clear_f1": baseline_f1,
        "min_allowed_day_clear_f1": min_day_f1,
        "selected_night_rain_recall": best["night_rain_recall"],
        "selected_day_clear_f1": day_f1(best),
        "selected_day_clear_recall": best["day_clear_recall"],
        "eligible_alphas": [row["alpha"] for row in eligible],
        "rejected_alphas": rejected,
    }


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật.

    Mục tiêu: tối đa hoá F1 trên lát cắt `night_rain` (mã 3) với ràng buộc tỷ lệ báo động giả ban ngày
    (`FPR = FP / (FP + TN)` trên `day_clear`, mã 0) phải `<= max_day_fpr`.
    Nếu không ngưỡng nào thoả `max_day_fpr`, chọn ngưỡng có `day_clear_fpr` nhỏ nhất.
    Khi hoà F1 đêm mưa (chênh <= 1e-9), ưu tiên ngưỡng gần `0.50` hơn.

    Trả về dict: `{"threshold": float, "night_rain_f1": float, "night_rain_recall": float, "day_clear_fpr": float}`.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    slice_ids = np.asarray(slice_ids)
    day_neg_probs = y_prob[(slice_ids == 0) & (y_true == 0)]
    night_rain = slice_ids == 3
    night_labels = y_true[night_rain]
    night_probs = y_prob[night_rain]
    rows = []
    for percent in range(15, 86, 5):
        threshold = percent / 100.0
        night = audit._binary_prf(night_labels, night_probs >= threshold)
        rows.append({
            "threshold": threshold,
            "night_rain_f1": night["f1"],
            "night_rain_recall": night["recall"],
            "day_clear_fpr": float(np.mean(day_neg_probs >= threshold)) if len(day_neg_probs) else 0.0,
        })

    eligible = [row for row in rows if row["day_clear_fpr"] <= max_day_fpr]
    if not eligible:
        min_fpr = min(row["day_clear_fpr"] for row in rows)
        eligible = [row for row in rows if row["day_clear_fpr"] == min_fpr]
    best_f1 = max(row["night_rain_f1"] for row in eligible)
    return min(
        (row for row in eligible if best_f1 - row["night_rain_f1"] <= 1e-9),
        key=lambda row: abs(round(100 * row["threshold"]) - 50),
    )


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói dữ liệu ẩn (`t4d27-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống vận hành khắc nghiệt hơn nhiều so với dữ liệu mẫu (có thể gặp tỷ lệ nhiễu nhãn
        ảo giác cao hơn, dữ liệu sim hỏng nặng hơn, lệch lớp cực đoan, độ rớt cảm biến cao hoặc nhóm ban ngày
        rất nhạy với báo động giả).

    Nhiệm vụ:
        Từ dữ liệu đầu vào (được phép dùng mọi hàm đã viết ở `starter/` và `lib.model.train_detector_head`),
        hãy tự thiết kế chiến lược làm sạch, cân bằng, thích nghi miền, trộn dữ liệu và hiệu chuẩn ngưỡng
        để trả về một bộ tham số mô hình tổng quát tốt trên tập kiểm tra ẩn chưa biết trước:
            `{"w": np.ndarray (D,), "b": float, "threshold": float}`

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        - Tối đa hoá `night_rain` F1 trên tập kiểm tra ẩn,
        - Bảo vệ `day_clear` F1 không tụt quá ngưỡng,
        - Giữ sai số hiệu chuẩn `ECE` thấp (không đoán quá tự tin sai lệch).
    """
    baseline = train_detector_head(real_train_X, real_train_y)
    day = real_val_slices == 0
    night = real_val_slices == 3
    if not night.any():
        return {"w": baseline.w, "b": baseline.b, "threshold": 0.50}

    gen_X = gen_pack["emb"]
    trusted, _ = label_trust.filter_label_trust(gen_pack)
    trusted &= np.isfinite(gen_X).all(axis=1)
    curated, _ = curation.dedup_and_decontaminate(gen_X, trusted, real_val_X)
    clean_sim_X, clean_sim_y, _ = sim_adapt.sanitize_sim_pool(sim_embs, sim_labels)
    rain_log = real_unlabeled_nr[np.isfinite(real_unlabeled_nr).all(axis=1)]
    if len(clean_sim_X) and len(rain_log):
        gap = sim_adapt.estimate_real_gap(clean_sim_X, rain_log)
        clean_sim_X = sim_adapt.apply_targeted_dr(clean_sim_X, gap, seed=12)

    sources = [
        (X, y)
        for X, y in ((gen_X[curated], gen_pack["label"][curated]), (clean_sim_X, clean_sim_y))
        if len(y)
    ]
    if len(sources) == 2:
        combined_X = np.concatenate([X for X, _ in sources])
        combined_y = np.concatenate([y for _, y in sources])
        sources.append((combined_X, combined_y))

    # Làm trơn tỷ lệ lớp vì tập huấn luyện có rất ít khung đêm mưa thật.
    real_rain_y = real_train_y[real_train_slices == 3]
    positive_rate = (np.count_nonzero(real_rain_y) + 10) / (len(real_rain_y) + 20)
    target_share = np.array([1.0 - positive_rate, positive_rate])

    models = [(baseline, 0.0)]
    n_real = len(real_train_y)
    for synth_X, synth_y in sources:
        labels = synth_y.astype(int)
        frequencies = np.bincount(labels, minlength=2)[labels] / len(labels)
        class_weights = np.minimum(target_share[labels] / frequencies, 3.0)
        class_weights /= class_weights.mean()
        for alpha in (0.05, 0.10, 0.20, 0.35, 0.50):
            X, y, weights = make_same_budget_mix(real_train_X, real_train_y, synth_X, synth_y, alpha)
            weights[n_real:] *= class_weights
            models.append((train_detector_head(X, y, weights), alpha))

    day_y = real_val_y[day]
    night_y = real_val_y[night]
    baseline_day_f1 = audit._binary_prf(day_y, baseline.predict(real_val_X[day]))["f1"]
    min_day_f1 = baseline_day_f1 - 0.025
    best_model = baseline
    best_threshold = 0.50
    best_rank = (-np.inf,)
    for model, alpha in models:
        probabilities = model.predict_proba(real_val_X)
        ece = expected_calibration_error(real_val_y, probabilities)
        day_prob = probabilities[day]
        night_prob = probabilities[night]
        for percent in range(15, 86, 5):
            threshold = percent / 100.0
            day_f1 = audit._binary_prf(day_y, day_prob >= threshold)["f1"]
            if day_f1 + 1e-12 < min_day_f1:
                continue
            night_f1 = audit._binary_prf(night_y, night_prob >= threshold)["f1"]
            rank = (night_f1 - 2.0 * max(0.0, ece - 0.06), day_f1, -ece, -alpha, -abs(percent - 50))
            if rank > best_rank:
                best_rank = rank
                best_model = model
                best_threshold = threshold

    return {"w": best_model.w, "b": best_model.b, "threshold": best_threshold}
