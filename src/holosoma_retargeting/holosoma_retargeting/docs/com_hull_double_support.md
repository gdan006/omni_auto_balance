# Bổ sung sửa CoM trong pha hai chân chạm đất

## Flow

1. Chạy bản CoM-hull trước đó: Omni sơ bộ → quét touchdown → sửa vị trí chân tương lai.
2. Quét thêm các frame có **cả hai chân tiếp xúc**. Với chân FK thực tế, tạo hull lồi nhỏ nhất từ các marker đế chân chiếu XY, không cộng buffer:

$$
P_t=\operatorname{ConvHull}(F_L(q_t)\cup F_R(q_t)),\qquad
d_t=\operatorname{dist}(c_{xy}(q_t),P_t).
$$

Chỉ sửa khi $d_t>1$ mm. Đây là tiêu chí hình học CoM, chưa phải chứng nhận cân bằng động.

3. Ưu tiên chân **sẽ nhấc lên sớm hơn** theo lịch tiếp xúc. Nếu frame sau chỉ còn một chân trụ, sửa chân kia trước. Nếu hai chân còn tiếp xúc, nhìn tới lần liftoff gần nhất; hòa thì chọn trái. Không đổi lịch tiếp xúc.
4. Tìm độ dịch XY của chân được chọn bằng SOCP của bản CoM-hull. Chân còn lại là footprint cố định. Mỗi lượt làm một cập nhật SOCP; toàn frame tối đa 10 lượt, luân phiên trái/phải theo thứ tự ưu tiên.
5. Cộng độ dịch vào source trước Omni IK. Các điểm chân được chọn có trọng số: bàn chân/toe **1,0** → ankle **0,8** → knee **0,35** → hip/thigh/up-leg **0,10**; các điểm thân trên không được cộng offset.

$$
x_i'=x_i+\beta_i[\Delta x,\Delta y,0]^\top.
$$

Chân được chọn được phép dịch XY trong frame hai chân trụ, nhưng giữ độ cao đế chân; chân kia giữ neo tâm và độ cao. Đây là ngoại lệ có chủ đích đối với khóa chân trụ của bản cũ: không thể vừa cho chân được chọn dịch vừa khóa cứng XY chân đó.
6. Giải Omni IK **frame hiện tại**, dùng cơ chế best-feasible hiện có. Tính lại CoM và hull từ FK thật. Chỉ nhận nếu khoảng cách giảm, finite và đạt kiểm tra neo/độ cao.
7. Nếu CoM vẫn ngoài hull thì chuyển chân còn lại và lặp. Lượt sau giữ neo chân vừa chỉnh tại vị trí đã đạt, không kéo về vị trí cũ. Độ dịch cộng dồn của mỗi chân trong stage hai chân được giới hạn tối đa **30 cm so với tâm chân ở đầu pha tiếp xúc của motion đầu vào stage này**, tức sau pass touchdown; không cộng 30 cm mỗi lượt. Đây không phải một giới hạn chung cộng gộp độ dịch của cả hai stage so với Omni gốc.
8. Sau vòng chỉnh frame hiện tại, giữ nghiệm cải thiện tốt nhất. Propagate tâm chân đã đạt đến hết pha tiếp xúc của từng chân, cho phép yaw theo cửa sổ marker; sau liftoff giảm offset về motion hiện có trước touchdown kế tiếp. Propagation chỉ chạy một lần cho nghiệm cuối, không chạy lại toàn bộ tương lai trong mỗi lượt tìm chân.
9. Propagation lưu kết quả **theo từng frame**, không rollback cả đoạn. Frame nào IK đạt thì giữ. Frame nào lỗi thì dùng pose Omni sơ bộ của **chính frame đó**, không chép pose frame trước; vẫn tiếp tục thử IK các frame phía sau. Nếu frame lỗi đã có nghiệm được nhận ở một lượt sửa trước thì giữ nghiệm đó, không xóa nó bằng Omni.

Ví dụ: 799–805 sửa được, 806 lỗi, 807 sửa được → giữ 799–805 và 807; riêng 806 dùng Omni gốc. Do trở về Omni ở một frame có thể lệch với neo đã chỉnh, đoạn chuyển đó chưa được bảo đảm liên tục hoặc không trượt chân. Đây là fallback được yêu cầu để kiểm thử, không phải chứng nhận động lực học.

## Các điều kiện được giữ

- Giới hạn khớp, hình học và increment IK vẫn do Omni xử lý; không thêm bộ giới hạn góc khớp.
- Nới hull 10/30 cm không được dùng. 30 cm chỉ là giới hạn dịch chân.
- Chỉ luân phiên sửa chân trong pha hai chân chạm đất. Pha một chân và pha bay giữ flow của bản CoM-hull trước đó; offset đã nhận vẫn được giữ trong pha trụ tương ứng.
- Chưa vào hull sau 10 lượt nhưng đã cải thiện: giữ nghiệm tốt nhất và ghi `improved_not_contained`. Không báo hội tụ giả.
- Khi sửa XY của một chân đang được gắn cờ tiếp xúc mà không thêm liftoff, motion thể hiện tái định vị/trượt chân trong tiếp xúc. Chưa mô phỏng khả năng tạo lực, ma sát hoặc việc thực hiện bước đó trên robot thật.

## Code và chạy test

Bản riêng, không sửa runner CoM-hull cũ:

- `src/balance_com_hull_double_support.py`.
- `examples/robot_retarget_com_hull_double_support.py`.

```bash
conda activate hsretargeting
cd /home/dangdz/holosoma/src/holosoma_retargeting/holosoma_retargeting

# 1000 frame đầu dance2_subject1
bash scripts/test_lafan_com_hull_double_support.sh dance2_subject1 1000

# Replay; đỏ = CoM mới, tím = Omni gốc
bash scripts/play_lafan_com_hull_double_support.sh dance2_subject1 1000

# Chỉ chuẩn bị/kiểm tra lệnh, không retarget
bash scripts/test_lafan_com_hull_double_support.sh dance2_subject1 1000 --prepare-only
```

Đổi tên motion thành `sprint1_subject4` để thử sprint. Input NPY full motion cần có trong `demo_data/lafan/`.

Kết quả mới lưu riêng: `demo_results/g1/lafan_com_hull_double_support_per_frame/<motion>_f0_n1000/`. Kết quả cũ trong `lafan_com_hull_double_support` được giữ để đối chiếu.

## Dữ liệu chẩn đoán

- `balance_com_hull_ds_events`: chuỗi JSON theo frame, từng lượt chọn chân, stage, độ dịch, khoảng cách sau FK, CoM, tâm chân thực tế và lỗi IK/propagation.
- `balance_com_hull_ds_triggered_frames`: các frame hai chân tiếp xúc có CoM ngoài hull.
- `balance_com_hull_ds_changed_frames`: các đoạn đã nhận và propagate thành công.
- `balance_com_hull_ds_fallback_frames`: frame hiện đang dùng Omni do propagation lỗi, chưa được lượt sau sửa thành công.
- `balance_com_hull_ds_propagation_failures`: JSON từng lỗi, frame và loại fallback (`original_omni` hoặc `previously_accepted_pose`).
- Trong event: `propagation_successful_frames`, `propagation_failed_frames`, `partial_propagation` phân biệt frame thành công/thất bại trong một đoạn.
- `balance_com_hull_ds_distances`: khoảng cách CoM tới hull thực sau chỉnh, chỉ ở frame hai chân tiếp xúc.
- `balance_com_hull_touchdown_distances_after_ds`: kiểm tra lại hull hai chân tại các touchdown sau stage mới.
- `balance_com_hull_ds_converged`: toàn bộ frame hai chân tiếp xúc đã vào hull theo tolerance; không phải chứng nhận động lực học.
