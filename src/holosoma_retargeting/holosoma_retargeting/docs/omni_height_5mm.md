# Bản riêng: Omni + độ cao đế chân tối đa 5 mm

Bản 20 mm (`balance_omni_height.py`, các script `*_omni_height.sh`) giữ nguyên.
Bản mới dùng `src/balance_omni_height_5mm.py` và runner
`examples/robot_retarget_omni_height_5mm.py`.

Giữ flow, SOCP, tạo quỹ đạo, IK, neo chân và xử lý lỗi của bản hiện tại.
Chỉ đổi ngưỡng chọn chân tạo hull từ 20 mm xuống 5 mm:

$$
h_s(q)=\min_{i\in\mathcal F_s}\bigl(p_{i,z}(q)-r_i-z_g\bigr),
\qquad C^{hull}_{t,s}=C^O_{t,s}\land[h_s(q_t)\leq0.005\;\mathrm m].
$$

Độ cao đo từ mặt dưới marker đế chân; chỉ cần điểm thấp nhất đủ thấp,
không yêu cầu toàn bộ bàn chân nằm ở độ cao 5 mm. Lịch $C^O$ vẫn lấy từ
Omni gốc. Điều kiện 5 mm áp dụng khi lọc lịch planning, kiểm tra hull của
ứng viên và tính hull kết quả sau IK. Viser đọc ngưỡng được lưu trong
metadata và kiểm tra lại khi nội suy.

Neo IK vẫn dùng witness đất 3 mm và giữ tâm XY với dung sai 1 mm.
Ràng buộc chống xuyên 1 mm trong SOCP giữ nguyên; bước loại nghiệm bằng
residual chống xuyên bổ sung sau FK vẫn đã được bỏ như bản 20 mm hiện tại.
Ngưỡng hull 5 mm không thay đổi các điều kiện này.

## Chạy lại 2.000 frame, tận dụng Omni sơ bộ đã có

```bash
conda activate hsretargeting
cd /home/dangdz/holosoma/src/holosoma_retargeting/holosoma_retargeting
bash scripts/test_lafan_omni_height_5mm.sh dance2_subject1 2000 \
  --resume-retargeted demo_results/g1/lafan_omni_height/dance2_subject1_omni_height_f0_n2000/omni_original/dance2_subject1_omni_height_f0_n2000.npz
bash scripts/play_lafan_omni_height_5mm.sh dance2_subject1 2000
```

Nếu chưa có motion Omni sơ bộ tương ứng, bỏ `--resume-retargeted` và đường
dẫn đi kèm để chạy cả pipeline. Khi đổi clip hoặc số frame, cần checkpoint
khớp clip và số frame; không dùng lại checkpoint dance cho motion khác.

Output riêng ở `demo_results/g1/lafan_omni_height_5mm/`, không ghi đè bản 20 mm.
Đổi tên motion và số frame ở cả hai script để thử motion khác.
