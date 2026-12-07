# Tìm chân một chiều theo hướng CoM, không ép về tâm hull

**Cập nhật theo yêu cầu mới:** runner/script mặc định `center_weight=0`, không ép CoM gần tâm nữa. Chỉ sửa khi CoM ngoài hull; vẫn tìm chân trên tia tiến của CoM, giữ độ dịch nhỏ và fallback theo từng frame. Nội dung mục tiêu tâm dưới đây mô tả tùy chọn cũ, chỉ bật lại nếu truyền trọng số tâm dương.

Mục tiêu mặc định mới:

$$
\min_{a\ge0}\;10\,\operatorname{dist}(c_{xy},P(a))^2+0.001a^2,
\qquad p_{new}=p_{current}+a e_t.
$$

Kết quả mặc định mới lưu ở `demo_results/g1/lafan_com_hull_forward_containment/`; cả script retarget và player đã chuyển sang thư mục này. Tên script/runner được giữ để dùng lại lệnh cũ.

Đây là bản opt-in riêng của nhánh sửa hai chân chạm đất. Pass Omni sơ bộ và pass quét touchdown CoM-hull trước đó giữ nguyên; thay đổi dưới đây áp dụng cho stage **hai chân tiếp xúc**. Các runner cũ không đổi.

## Flow và công thức

1. Tạo hull thật của hai bàn chân FK chiếu XY. Tính **tâm diện tích** $C(P)$, không lấy trung bình các marker. Mặc định bỏ qua khi CoM đã ở trong hull trong tolerance 1 mm. Điều kiện gần tâm 2 cm chỉ áp dụng nếu bật lại `center_weight>0`.
2. Ưu tiên chân sẽ liftoff sớm hơn, để giữ chân tiếp tục trụ ở frame gần nhất. Nới giới hạn của pha chân ưu tiên từ 30 lên **60 cm**; chân kia vẫn 30 cm. Giới hạn được tính so với tâm đầu pha của motion vào stage này; pha đã được nới không bị thu hẹp khi thứ tự ưu tiên đổi.
3. Hướng tìm là hướng vận tốc CoM XY của motion Omni sơ bộ:

$$
e_t=\frac{v^{Omni}_{xy,t}}{\|v^{Omni}_{xy,t}\|}.
$$

Nếu tốc độ dưới 0,01 m/s, thử hướng displacement CoM trong 5 frame kế tiếp; nếu vẫn đứng yên thì dùng hướng từ tâm hull tới CoM. Lưu nguồn hướng trong metadata. Không tự chọn trục X của thế giới.
4. Chỉ tìm trên tia tiến, không tự mở theo hướng ngang hoặc ngược lại:

$$
p_{new}=p_{current}+a e_t,\qquad a\ge0.
$$

Với chân còn lại giữ nguyên, tối ưu:

$$
\min_a\;10\,\operatorname{dist}(c_{xy},P(a))^2
+w_c\|c_{xy}-C(P(a))\|^2+0.001a^2.
$$

Mặc định $w_c=0$, bỏ hẳn phạt gần tâm. Không tăng kích thước hull bằng buffer. Ràng buộc độ dịch tổng so với đầu pha:

$$
\|p_{current}+a e_t-p_{phase,0}\|\le L,\qquad
L=0.60\;\text{m cho pha ưu tiên, hoặc }0.30\;\text{m cho pha kia}.
$$

5. Khởi tạo bằng 9 điểm hình học trên đoạn tia hợp lệ, rồi làm một cập nhật SOCP scalar bằng tuyến tính hóa residual và Jacobian sai phân hữu hạn. Mỗi lượt chọn chân có một cập nhật SOCP; cả frame tối đa 10 lượt, vẫn luân phiên hai chân nếu chưa đạt mục tiêu.
6. Dịch source theo trọng số chân: foot/toe 1 → ankle 0,8 → knee 0,35 → thigh/hip 0,1. Giữ độ cao đế, neo chân kia; giải Omni IK như bản trước.
7. Dùng CoM và hull **sau FK thật** để chấp nhận. Tổng mục tiêu phải giảm; không nhận ứng viên đưa CoM ra ngoài quá tolerance nếu trước đó đã ở trong, hoặc làm sai lệch ngoài hull tăng. Đây là tối ưu cục bộ, không bảo đảm đạt tâm chính xác hay tối ưu toàn cục.
8. Nếu IK không đạt, lần tới chọn lại chân đó sẽ thu ngắn đoạn tìm để thử mục tiêu gần hơn. Hết 10 lượt giữ nghiệm đạt tốt nhất. Duy trì neo và giảm offset sau liftoff như bản trước.
9. Giữ fallback theo frame: lỗi ở 806 thì dùng Omni frame 806, không xóa các frame 799–805 đã sửa; 807 tiếp tục thử. Frame đã có nghiệm tốt không bị lỗi lượt sau ghi đè.

## Các điểm cần phân biệt

- 60 cm là **miền tìm kiếm**, không chứng minh robot với tới. Giới hạn khớp, collision và FK/neo vẫn do Omni kiểm tra.
- Đường tìm vị trí planned là 1D. IK bám XY mềm nên vị trí FK thực tế có thể lệch khỏi tia; chỉ nhận khi mục tiêu thực cải thiện và đạt các kiểm tra.
- Nếu tiến theo hướng CoM không thể đưa tâm hull gần CoM hơn thì giữ nghiệm hiện có; không tự đổi sang hướng lùi/ngang.
- Stage này dùng **CoM**, không phải XCoM/DCM. Mục tiêu hình học không bảo đảm ổn định động lực học.
- Chân đang tiếp xúc được chọn có thể dịch XY; chưa tối ưu lực ma sát hoặc thêm liftoff để thực hiện tái định vị đó trên robot thật.

## Chạy dance 1.000 frame

```bash
conda activate hsretargeting
cd /home/dangdz/holosoma/src/holosoma_retargeting/holosoma_retargeting
bash scripts/test_lafan_forward_center.sh dance2_subject1 1000
bash scripts/play_lafan_forward_center.sh dance2_subject1 1000
```

Kết quả riêng: `demo_results/g1/lafan_com_hull_forward_containment/dance2_subject1_f0_n1000/`.

Đổi phạm vi chân ưu tiên, ví dụ 45 cm:

```bash
bash scripts/test_lafan_forward_center.sh dance2_subject1 1000 \
  --forward-center.preferred-max-shift 0.45
```

Chỉ kiểm tra lệnh: thêm `--prepare-only` ngay sau hai đối số tên motion và số frame.

Code: `src/balance_com_hull_forward_center.py`; runner: `examples/robot_retarget_forward_center.py`.

## Dữ liệu chẩn đoán

Trong `balance_com_hull_ds_events`, mỗi event lưu hướng và nguồn hướng, khoảng cách ngoài hull, tâm diện tích, sai lệch CoM–tâm, merit trước/sau và độ tiến scalar từng lượt. `balance_com_hull_ds_center_errors` lưu sai lệch tới tâm sau toàn bộ stage. Các trường lỗi/fallback theo frame được giữ để phân biệt sửa thành công với frame về Omni.
