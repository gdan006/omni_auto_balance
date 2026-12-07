# Bản riêng: Omni + đế chân cách đất tối đa 1 mm

Code: `src/balance_omni_height_1mm.py`.
Runner: `examples/robot_retarget_omni_height_1mm.py`.
Các bản 5 mm và 20 mm giữ nguyên.

Chỉ đổi ngưỡng chọn chân tạo convex hull thành 0.001 m. Giữ flow planner,
SOCP, quỹ đạo bậc 5 và IK của bản trước. Điều kiện:

$$
C^{hull}_{t,s}=C^O_{t,s}\land\left[
\min_{i\in\mathcal F_s}(p_{i,z}(q_t)-r_i-z_g)\leq0.001\;\mathrm m
\right].
$$

Đo từ mặt dưới đế chân, không đo từ mắt cá. Một điểm thấp nhất đủ điều kiện
thì toàn bộ footprint của chân được đưa vào hull; các chân không đủ điều
kiện bị loại. Không có chân đủ điều kiện thì không tạo hull.

Ngưỡng 1 mm áp dụng cho lọc lịch planning, kiểm tra hull và hull sau IK.
Viser đọc ngưỡng lưu trong output và kiểm tra lại khi nội suy.
Các điều kiện neo IK, chống xuyên đất và chính sách kiểm tra FK không đổi;
đây không phải thay ngưỡng witness neo IK 3 mm thành 1 mm.

## Chạy với checkpoint Omni có sẵn

```bash
conda activate hsretargeting
cd /home/dangdz/holosoma/src/holosoma_retargeting/holosoma_retargeting
bash scripts/test_lafan_omni_height_1mm.sh dance2_subject1 2000 \
  --resume-retargeted demo_results/g1/lafan_omni_height/dance2_subject1_omni_height_f0_n2000/omni_original/dance2_subject1_omni_height_f0_n2000.npz
bash scripts/play_lafan_omni_height_1mm.sh dance2_subject1 2000
```

Bỏ tùy chọn resume nếu muốn chạy cả lượt Omni sơ bộ. Output riêng trong
`demo_results/g1/lafan_omni_height_1mm/`, không ghi đè bản cũ.
