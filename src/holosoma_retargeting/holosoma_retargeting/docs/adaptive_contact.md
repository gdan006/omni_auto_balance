# Bản thử nghiệm: seed thích nghi và phần bù mềm

Code: `src/balance_adaptive_contact.py`. Entry point:
`examples/robot_retarget_adaptive_contact.py`.
Bản `contact_velocity`, `persistent_anchors` và các script cũ được giữ lại.
Các nhánh mới trong solver chung chỉ bật khi `stance_center_xy_only=True`;
mặc định của các bản cũ vẫn là `False`.

## Flow

1. **Omni sơ bộ độc lập:** chạy `OriginalOmniStage` trên motion người, lưu
   `omni_original/<task>.npz`. Không thêm ràng buộc balance vào lượt này.
   Chỉ bỏ qua lượt này khi người chạy truyền `--resume-retargeted`.

2. **Dùng lại lịch tiếp xúc Omni gốc** (mặc định `--adaptive-contact.contact-mode omni`):

   $$C_{t,s}=\left[\|p^{src,xy}_{t,s}-p^{src,xy}_{t-1,s}\|_2\leq 0.01\;\mathrm{m}\right].$$

   Đây là **độ dịch giữa hai frame**, không phải ngưỡng 0.01 m/s.
   Tại 30 FPS, nó tương đương 0.30 m/s. Frame 0 không có tiếp xúc theo detector.
   Dùng trực tiếp lịch do `extract_foot_sticking_sequence_velocity` truyền vào;
   không lọc thêm độ cao, tốc độ dọc, thời lượng tiếp xúc hoặc ngưỡng 3 mm
   để chọn chân tạo hull. Chọn chân bằng lịch này, lấy footprint FK hiện tại
   chiếu xuống XY rồi tạo convex hull. Không có cờ tiếp xúc thì không tạo hull.

   Lịch này là **ước lượng từ motion nguồn**, không chứng minh chân robot
   chạm đất; một chân đang treo nhưng ít dịch XY vẫn có thể được chọn, giống
   điều kiện Omni. Neo IK vẫn phải có tiếp xúc đất thực, không dùng lịch này
   để bỏ kiểm tra neo. `--adaptive-contact.contact-mode ground_confirmed`
   khôi phục bộ lọc chặt trước đây; ngưỡng `source-horizontal-speed` chỉ áp dụng
   trong chế độ đó.

3. **Tìm bước chân:** giữ nguyên planner CoM/hull và SOCP tìm độ dịch chân,
   bao gồm hướng tiến và thử góc lệch khi cần. Bản này không quay lại VHIP/DCM.
   Bỏ ràng buộc cứng chiều dài hull tối thiểu 10 cm; không tự nới hull hình học.
   Các kiểm tra và giới hạn khác của planner giữ nguyên.

4. **Tạo quỹ đạo chân:** giữ quỹ đạo phần bù bậc 5, dịch nhiều ở bàn chân,
   giảm dần lên chân. Khi kết thúc kế hoạch hoặc nhấc chân, phần bù đã đạt
   không bị đặt về 0 tức thời. Giới hạn tốc độ mục tiêu phần bù vẫn dùng
   `contact_velocity.foot_correction_speed`; đây là giới hạn của mục tiêu,
   khác giới hạn vận tốc thực sau IK ở bước 6.

5. **Chọn seed cho IK frame hiện tại:** với $q^O$ là Omni sơ bộ, trước hết tạo
   tham chiếu mang phần bù cũ sang frame mới:

   $$q_t^{ref}=q_{t-1}+(q_t^O-q_{t-1}^O).$$

   Sau đó thử:

   $$q_t^{seed}=q_{t-1}+\alpha(q_t^{ref}-q_{t-1}),\qquad
   \alpha\in\{1,0.5,0.25,0\}.$$

   Root quaternion được nội suy trên $SO(3)$ thay vì cộng quaternion trực tiếp.
   Bỏ seed vượt giới hạn góc hoặc vận tốc khớp; nếu IK thất bại thì thử seed
   tiếp theo với **ngân sách còn lại**. Tổng số lượt giải SOCP IK không vượt
   `retargeter.balance.ik-iterations` (mặc định 10), không nhân 10 cho từng seed.
   $\alpha=0$ chỉ là khởi tạo tại pose trước; vẫn giải IK cho frame mới.

6. **IK trên source đã cộng phần bù:** giữ loss Omni và loss mượt hiện có,
   bổ sung phạt mềm thay cho các hộp giới hạn phần bù khớp/root:

   $$E=E_{Omni}+E_{smooth}
   +w_j\left\|\frac{q_J-q^{ref}_J}{s_j\Delta t}\right\|_2^2
   +w_b\left\|\frac{x-x^{ref}}{s_b\Delta t}\right\|_2^2
   +w_r\left\|\frac{r-r^{ref}}{s_r\Delta t/2}\right\|_2^2.$$

   $r$ là quaternion cùng bán cầu với tham chiếu; hạng cuối là phạt chordal
   cục bộ, không phải khoảng cách góc chính xác. Mặc định
   $(w_j,w_b,w_r)=(0.5,1,0.5)$ và $(s_j,s_b,s_r)=(4,0.75,2)$.
   Các $s$ chỉ chuẩn hóa phạt mềm, không còn là ngưỡng loại nghiệm.

   Vẫn giữ cứng: góc khớp, vận tốc khớp theo URDF, collision/non-penetration,
   trust region, neo tâm XY chân trụ và một marker tiếp xúc đất.
   Không khóa tất cả marker XY hoặc tất cả marker Z của chân trụ; chân được xoay.
   Neo XY dùng dung sai hiện có 1 mm, kiểm tra FK theo hệ số hiện có 1.1.

   Với mỗi marker bàn chân $i$, thêm giới hạn chuyển động XYZ thực:

   $$\|p_i(q_t)-p_i(q_{t-1})\|_2
   \leq \|p_i(q_t^O)-p_i(q_{t-1}^O)\|_2+v_m\Delta t,$$

   trong đó $v_m=0.75$ m/s. Solver tuyến tính hóa $p_i$ bằng Jacobian và
   dùng 98% vế phải để dự phòng sai số; FK kiểm tra lại giới hạn đầy đủ.
   Đây là giới hạn bổ sung so với tốc độ Omni, không phải chặn toàn bộ motion
   ở 0.75 m/s. Không đảm bảo giới hạn gia tốc vật lý.

7. **Kiểm tra và commit:** chọn iterate khả thi tốt nhất theo loss, xác nhận
   FK cho góc, collision, neo và tốc độ thực. Chỉ chốt **neo IK** cho một
   chân khi lịch yêu cầu tiếp xúc **và** ít nhất một marker của chân đó có
   mặt cầu tiếp xúc mặt đất trong dung sai 3 mm, xuyên tối đa 1 mm.
   Hull dùng lịch Omni riêng (`balance_hull_contacts`); `balance_contacts`
   vẫn lưu tiếp xúc FK thực để kiểm tra neo.
   Nếu IK thất bại, fallback cùng frame phải qua các kiểm tra cứng; nếu không
   có fallback hợp lệ, giữ prefix đã chấp nhận và lưu `_balance_failed.npz`.
   Không chép pose frame trước thành output để giả lập thành công.

## Chạy

Trong environment `hsretargeting`, từ thư mục package:

```bash
bash scripts/test_lafan_adaptive_contact.sh dance2_subject1 2000
bash scripts/play_lafan_adaptive_contact.sh dance2_subject1 2000
```

Script đầu chạy cả hai stage, không tự lấy motion robot cũ. Script replay dùng
output và `_before_balance.npz` cùng lần chạy để so sánh CoM, chân và hull.
Script truyền `--support-contact-mode omni`, vì vậy có thể replay ngay file
đã retarget trước lần sửa này bằng lịch Omni có sẵn trong file; không sửa qpos.
Muốn đổi kết quả planner/IK thì phải retarget lại.
Đổi tên motion và số frame để chạy clip khác, ví dụ `sprint1_subject4 1000`.
Các tham số CLI bổ sung truyền sau hai đối số này.

Output nằm trong `demo_results/g1/lafan_adaptive_contact/<task>/`.
Metadata có seed đã thử, residual giới hạn cứng, lịch source/planning/FK,
vận tốc nguồn, phần bù thực và lỗi tracking. Các lỗi tracking mềm không
được gắn nhãn là nghiệm khả thi hoàn toàn khi còn lệch mục tiêu chân.

## Kiểm chứng và giới hạn

Đã kiểm tra riêng frame 970 với prefix của bản cũ: các seed $\alpha>0$ vượt
giới hạn khớp, seed $\alpha=0$ giải được trong 5 lượt; chọn iterate 3, qua
kiểm tra FK neo/tốc độ/góc/ground và các kiểm tra vật lý của solver.
Đây là chẩn đoán một frame từ prefix cũ, không thay thế chạy lại toàn clip
và không chứng minh cân bằng động. Không chạy retarget toàn bộ thay người dùng.
