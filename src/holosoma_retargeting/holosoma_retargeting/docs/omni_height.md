# Omni + độ cao đế chân 20 mm — bản riêng

Code: `src/balance_omni_height.py`; runner: `examples/robot_retarget_omni_height.py`.
Bản `adaptive_contact` trước đó giữ nguyên.

## Điều kiện tạo hull

Dùng lịch Omni gốc (độ dịch ngang mũi chân không quá 1 cm/frame), bổ sung:

$$h_s(q)=\min_{i\in\mathrm{foot}_s}\left(z_i(q)-r_i-z_{ground}\right).$$

$$C^{hull}_{t,s}=C^{Omni}_{t,s}\land[h_s(q_t)\leq0.020\;\mathrm{m}].$$

$z_i$ là tâm marker đế chân, $r_i$ là bán kính cầu marker. Như vậy đo từ
**mặt dưới đế chân** đến đất, không đo từ mắt cá hoặc gốc body. Chỉ cần điểm
thấp nhất của chân không cao hơn 20 mm; không yêu cầu mọi điểm đều thấp.
Điều kiện này chỉ nhận diện tiếp xúc gần đúng; không chứng minh chịu tải.
Các ràng buộc chống xuyên đất của IK vẫn giữ nguyên.

## Flow

1. Omni sơ bộ độc lập như bản trước.
2. Lọc lịch Omni bằng độ cao đế chân robot sơ bộ <= 20 mm.
3. Planner/SOCP giữ nguyên cách tìm chân; các kiểm tra hull hiện tại dùng
   cùng điều kiện 20 mm trên FK hiện tại.
4. Giữ quỹ đạo bậc 5, IK thích nghi và phạt mềm phần bù.
5. Neo IK vẫn cần tiếp xúc thực theo dung sai 3 mm như trước. Ngưỡng 20 mm
   không ép chân đang cách đất 20 mm thành chân đã neo.
6. Sau IK, tính lại hull từ FK kết quả và lịch Omni + 20 mm. Viser đọc đúng
   lịch hull này, kiểm tra lại độ cao khi nội suy; không lọc hull bằng 3 mm.

## Chạy 2.000 frame

```bash
conda activate hsretargeting
cd /home/dangdz/holosoma/src/holosoma_retargeting/holosoma_retargeting
bash scripts/test_lafan_omni_height.sh dance2_subject1 2000
bash scripts/play_lafan_omni_height.sh dance2_subject1 2000
```

Output riêng: `demo_results/g1/lafan_omni_height/`.
Có thể đổi ngưỡng bằng `--omni-height.maximum-clearance 0.025` ở cuối lệnh
retarget; viewer đọc ngưỡng được lưu, không cần sửa tham số replay.
Không tự tăng ngưỡng trong quá trình giải.

## Kiểm tra nhanh pose đã bị loại

Đã bỏ bước loại nghiệm FK bổ sung theo residual chống xuyên đất trong bản
`omni_height`. Bất đẳng thức chống xuyên đất 1 mm trong SOCP vẫn giữ nguyên;
kiểm tra góc khớp, tự va chạm, neo và tốc độ vẫn áp dụng.

```bash
python examples/check_saved_transition_fk.py \
  demo_results/g1/lafan_omni_height/dance2_subject1_omni_height_f0_n2000/dance2_subject1_omni_height_f0_n2000_balance_failed.npz
```

Lệnh chỉ đọc và kiểm tra pose `failed_ik_pose` đã lưu, không giải IK, không
chạy planner và không ghi lại motion. Mặc định cấu hình G1/LAFAN của script
đi kèm. `saved_pose_accepted_after_change` là kết luận cho pose này, không
phải kết luận toàn bộ phần motion phía sau đã chạy thành công.
