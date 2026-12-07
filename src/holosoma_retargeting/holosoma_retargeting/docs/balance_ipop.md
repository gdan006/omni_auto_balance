# Bản riêng: IPOP-CMA-ES tìm vị trí chân tương lai

## Phạm vi

File chạy: `examples/robot_retarget_ipop.py`.
Bộ tìm kiếm và đánh giá ứng viên: `src/balance_ipop.py`.
Các bản constant-ZMP/lookahead/VHIP cũ vẫn dùng optimizer QP mặc định, không bị
chuyển sang CMA-ES. Bản mới ép source_mesh, VHIP và placement_optimizer=ipop.

## Thuật toán đã chốt

1. Retarget hoặc resume robot từ pipeline gốc, giữ motion người làm source.
2. Mỗi frame t, tính XCoM cục bộ của robot:
   xi = c_xy + v_xy/sqrt(g/h).
3. Đo d = ||xi - project(xi,S_current_safe)||. Chỉ mở tìm kiếm khi d vượt
   xcom_trigger_threshold. Không có balance_active, không sửa khi chỉ ZMP tương
   lai vi phạm. Frame sau kiểm tra độc lập lại từ đầu.
4. Chọn chỉ touchdown tiếp theo theo lịch tiếp xúc. Biến tìm kiếm là độ dịch
   tuyệt đối Delta_p=(Delta_x,Delta_y), p=p_0+Delta_p. p_0 lấy từ landmark người
   đã ánh xạ cộng offset landmark–đế chân robot. Không cộng dồn vào ứng viên cũ.
5. CMA-ES sinh một quần thể ứng viên. Với MỖI ứng viên:
   - Kiểm tra giới hạn dịch, reachability XY và khả năng vung tới kịp.
   - Tạo quỹ đạo chân vung bằng quintic blend; chân trụ hiện tại giữ nguyên.
   - Chỉnh XY điểm ankle/foot/toe trong bản source tạm, giữ source gốc bất biến.
   - Dựng lại mesh/Laplacian, IK với hàm mục tiêu Omni nguyên bản. Không giảm
     trọng số mesh, không giảm phạt thân/tay và không thêm swing-foot cost riêng.
   - Giới hạn khớp và collision do bộ giải Omni IK đảm nhiệm. Lớp CMA-ES
     không chạy lại bộ lọc khớp/collision phi tuyến riêng sau mỗi mẫu.
   - Kiểm tra neo chân, vận tốc vung và tầm với; ứng viên không đạt bị loại.
   - Tính lại CoM/vận tốc/gia tốc từ kết quả IK của chính ứng viên.
   - Dự đoán VHIP tới touchdown: lambda=(g+a_z)/h;
     omega_dot=omega²-lambda với omega_td=sqrt(lambda_td);
     eta=c_xy+v_xy/omega, eta_dot=(lambda/omega)(eta-u).
   - Tính khoảng cách D tới vùng an toàn của đế chân mới tại touchdown.
     Đây là miền bắt giữ bảo thủ của chân mới; không dùng hull hiện tại để
     giả vờ chân tương lai đã chống đỡ robot.
6. Hàm đánh giá ngoài IK:

       J = w_balance * D² + w_p(t) * ||Delta_p||²

   w_p(t)=alpha*w_p0 nếu frame t-1 vừa được chấp nhận một cập nhật vị trí chân;
   ngược lại w_p(t)=w_p0. Mặc định w_p0=0.1, alpha=0.2, w_balance=1.
   Chỉ phạt biến vị trí chân khác đi, KHÔNG nhân alpha vào toàn bộ Omni.
   alpha không nhân lũy tiến; nếu một frame không sửa chân, frame sau trở về
   trọng số gốc. Các frame lookahead được tái dựng bởi IK không tự động được
   tính là một sự kiện sửa vị trí chân ở frame đó.
7. Mỗi thế hệ dùng ask/evaluate/tell. Luôn giữ ứng viên khả thi có J tốt nhất
   từ trước tới nay, không lấy ứng viên cuối tùy ý. Vì có thành phần phạt dịch
   chân, tối thiểu J không đồng nghĩa tối thiểu D thuần túy.
8. Nếu đình trệ 3 thế hệ, restart quanh nghiệm tốt nhất, nhân đôi population.
   Đây là IPOP; tổng số thế hệ qua tất cả restart vẫn không vượt max_iterations
   (mặc định 10). Population đầu mặc định 6, sigma ban đầu 0.03 m, seed 42.
9. Đạt các kiểm tra cân bằng thì có thể kết thúc sớm. Hết 10 thế hệ chưa đạt:
   giữ ứng viên khả thi tốt nhất, chuyển frame tiếp theo. Không ném exception
   chỉ vì chưa hội tụ. Nếu không có ứng viên khả thi nào, giữ nguyên motion và
   kế hoạch chân trước khi tìm kiếm; ghi nhận thất bại và tiếp tục.
10. Sau touchdown, điểm neo được khóa suốt pha trụ. Cuối motion kiểm tra lại
    ZMP, sai lệch touchdown, neo chân, vận tốc và khớp/va chạm. Lưu kết quả ngay
    cả khi chưa cân bằng, với balance_converged=False. Không coi hết ngân sách
    là thành công. Các lỗi cấu hình/phụ thuộc phần mềm vẫn phải báo lỗi rõ.

Trong chế độ này, ứng viên "khả thi" nghĩa là đạt các giới hạn hình học/IK/tiếp
xúc được kiểm tra, không có nghĩa đã đạt toàn bộ cân bằng động lực học. ZMP
vẫn được kiểm tra để xác định hội tụ, nhưng không phải một ràng buộc bị giả
vờ thỏa mãn khi chỉ còn ứng viên chưa cân bằng.

## Flow

```text
Motion người + robot khởi tạo
  → frame t: XCoM vượt ngưỡng?
      không → frame t+1
      có → chọn touchdown → xác định w_p theo frame trước
        → CMA-ES sinh ứng viên XY
          → reach/swing → chỉnh source → IK → kiểm tra ràng buộc
          → tính lại trạng thái → VHIP → khoảng cách D → J
        → giữ incumbent khả thi tốt nhất → cập nhật CMA-ES
        → đình trệ: IPOP restart trong cùng ngân sách
        → đạt hoặc hết 10 thế hệ: giữ nghiệm tốt nhất và chuyển frame
  → kiểm tra cuối và lưu motion + trạng thái, kể cả khi chưa cân bằng
```

## Chạy thử

Cài phụ thuộc trong môi trường hsretargeting nếu chưa có:

```bash
python -m pip install 'cma>=4.0'
```

```bash
cd /home/dangdz/holosoma/src/holosoma_retargeting/holosoma_retargeting
python examples/robot_retarget_ipop.py \
  --task-type robot_only --robot g1 --data-format smplh \
  --data-path demo_data/OMOMO_new --task-name sub3_largebox_003 \
  --save-dir demo_results/g1/omomo_ipop \
  --resume-retargeted demo_results/g1/robot_only/omomo/sub3_largebox_003.npz \
  --retargeter.balance.xcom-trigger-threshold 0.01 \
  --retargeter.balance.max-iterations 10 \
  --retargeter.balance.ipop-population 6 \
  --retargeter.balance.foot-position-weight 0.1 \
  --retargeter.balance.foot-weight-after-edit 0.2
```

10 thế hệ KHÔNG phải 10 lần IK. Mỗi thế hệ có nhiều ứng viên, mỗi ứng viên chạy
IK trên đoạn tới touchdown. IPOP tăng population nên chi phí có thể lớn hơn
nhiều các bản trước. Log ghi population và số ứng viên khả thi mỗi thế hệ.

## Kết quả để đối chiếu

NPZ gồm qpos_before_balance, balance_converged, balance_phase_shifts,
balance_triggered_frames, balance_trigger_distances, balance_edited_frames,
balance_foot_weights, balance_frame_iterations, balance_feasible_frames,
balance_failed_frames và balance_ipop_history/balance_ipop_columns.

Cột history: frame, generation, population, restart, feasible, distance,
objective, foot_weight, evaluation_failures (lũy kế tới cuối lượt tìm kiếm đó).
Nếu quỹ đạo VHIP cuối không hợp lệ, XCoM/ZMP chẩn đoán được ghi NaN và kết quả
không được công nhận; không tự thay bằng kết quả LIPM.

Bản này chưa được xác nhận thành công trên toàn bộ clip OMOMO. Nó không tối ưu
lực tiếp xúc, ma sát hay mô-men động cơ, nên không phải chứng nhận robot thực
không ngã. Reachability có cả kiểm tra khoảng cách XY và khả năng giải IK;
nghiệm bị từ chối vẫn có thể là do tuyến tính hóa IK chứ chưa chứng minh không
có tư thế khả thi trong không gian phi tuyến.

Cơ sở IPOP-CMA-ES: Auger & Hansen (2005),
https://www.cmap.polytechnique.fr/~nikolaus.hansen/cec2005ipopcmaes.pdf.

Bản trước khi tích hợp IPOP được lưu tại
`.codex/backups/before-ipop-20261121-202605/` ở gốc project (ba file tích hợp).
Các file chạy cũ vẫn dùng optimizer QP; chọn lại file chạy cũ để so sánh.

## Chẩn đoán feasible=0

Log ghi rõ frame, touchdown và số ứng viên bị loại lũy kế theo từng lý do:
shift_limit, reach_before_ik, swing_before_ik, source_mesh_error, ik_error,
joint_limits, collision, self_collision, vhip_error, contact_after_ik,
swing_after_ik, reach_after_ik. Cuối lượt tìm kiếm log thêm ví dụ đầu tiên của
mỗi lý do, gồm frame IK và thông báo solver khi có. NPZ lưu lại các thông tin
này trong balance_ipop_rejection_details (ba cột: frame, counts, examples).
Các log này không thay đổi miền khả thi, trọng số hoặc ngân sách tìm kiếm.

## Thanh trạng thái theo frame

Retargeting (IPOP) có tổng số frame của clip. Khi chưa vượt ngưỡng XCoM, thanh
hiển thị TRACKING rồi tăng một frame. Khi cần chỉnh chân, thanh giữ nguyên số
frame đã hoàn tất và hiển thị PAUSED frame=t, touchdown, generation, candidate,
population, số feasible, best distance và frame IK đang giải. Đây là tạm dừng
việc chuyển frame, không phải dừng tối ưu. Hết ngân sách hoặc có nghiệm đạt,
chọn incumbent rồi tăng thanh. Không có nghiệm: KEEP, giữ kế hoạch cũ và đi tiếp.
Logging dùng logging_redirect_tqdm để không chèn lẫn các dòng thanh tiến độ.

Các bộ lọc collision và giới hạn khớp bổ sung ở lớp CMA-ES đã được bỏ theo yêu
cầu. Bộ giải OmniRetarget vẫn giữ nguyên các ràng buộc đó. Điều này cũng bỏ
bước kiểm tra collision phi tuyến độc lập sau IK: không nên diễn giải kết quả
balance_converged là chứng nhận va chạm phi tuyến hoặc an toàn vật lý đầy đủ.
NPZ ghi balance_constraint_owner=omni_ik. Reachability, vận tốc chân và sai số
neo vẫn được kiểm tra trong đánh giá ứng viên.

## Cập nhật: IK chỉ ở frame hiện tại

Mỗi ứng viên tại frame t chỉ gọi iterate(frame_idx=t), với tối đa ik_iterations
lần giải nội bộ và dừng sớm theo tiêu chí hội tụ có sẵn của Omni. Không gọi IK
ở frame trước hoặc các frame tương lai. Motion ứng viên chỉ được phép khác
motion đầu lượt đánh giá tại q[t]. Thanh trạng thái ghi IK frame=t (max N
iterations), không còn ký hiệu IK[k/ik_end].

Các frame tương lai vẫn được đọc để suy ra dữ liệu đầu vào cho dự đoán VHIP;
đây không phải giải IK tương lai. Vì tương lai chưa được IK, khoảng cách D phải
được đo với footprint KẾ HOẠCH của ứng viên tại touchdown, không dùng FK tương
lai chưa cập nhật. Chỉ kiểm tra neo/sai số thực thi IK tại frame hiện tại; đường
vung tương lai được kiểm tra trên kế hoạch. Kiểm tra cuối motion vẫn phân biệt
kế hoạch với motion thực tế và không tự công nhận cân bằng khi chưa đạt.
Ngân sách CMA-ES, trọng số, ràng buộc Omni và công thức VHIP không đổi.

## Vùng đệm XCoM/DCM (IPOP)

`xcom_support_padding` mặc định 0.02 m. Miền đánh giá XCoM/DCM là tổng
Minkowski của polygon an toàn hiện có với một đĩa bán kính 2 cm. Tính khoảng
cách chính xác bằng max(0, distance_to_polygon - padding), kể cả gần góc polygon.
Không dịch marker chân và không thay hull vật lý dùng kiểm tra ZMP.

Áp dụng cùng một buffer cho gate hiện tại, mục tiêu DCM tương lai và sai số
capture cuối. Khoảng cách trigger 0.01 m được tính từ MÉP VÙNG ĐÃ NỚI, nghĩa
là trigger sau khi cách polygon an toàn gốc hơn 0.02+0.01=0.03 m. Polygon gốc
vẫn chịu support_margin=0.005 m; không nên gọi vùng đệm này là bề mặt tiếp xúc
thực hoặc chứng nhận thăng bằng. Nó là mức dung sai cho chỉ số XCoM/DCM.

```bash
--retargeter.balance.xcom-support-padding 0.02
```

Đặt 0 để so sánh với vùng cũ. Các bản optimizer QP cũ không dùng buffer này.
NPZ ghi balance_xcom_support_padding, balance_support_margin và
balance_xcom_trigger_threshold. Reachability, max_step_adjustment và ZMP
không bị nới theo buffer. Dự đoán sai hàng chục mét không được giải quyết
bằng cách nới vùng vài centimet.
