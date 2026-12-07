# Flow hiện tại: cộng offset vào source trước, một lượt Omni IK mỗi frame

Áp dụng cho runner `examples/robot_retarget_socp_leg10.py` hiện tại.
Không còn gọi Omni để đạt mục tiêu chân cũ rồi gọi IK hai chân sửa lại.

```text
Source frame t / dựng mục tiêu Omni (chưa giải IK)
  → trạng thái robot đã chốt gần nhất + motion người nhìn trước
  → VHIP/SOCP chọn planned cho touchdown kế tiếp khi cần
  → cộng offset tăng dần vào các point chân của source gốc
  → dựng lại mesh/Laplacian và mục tiêu chân
  → một lượt Omni IK với mục tiêu đã dịch + neo chân trụ
  → chốt pose robot
```

Frame 0 dùng một lượt Omni khởi tạo, được giữ làm kết quả frame 0; không giải
thêm lượt IK correction. Từ frame tiếp theo, trạng thái đo cho gate và dự đoán
là frame robot gần nhất đã chốt (t−1); không giải một pose Omni tạm tại t chỉ để
lấy CoM. Công thức VHIP/SOCP giữ nguyên; chỉ đổi thời điểm lấy trạng thái vào
thuật toán. Không dùng hai bản sao cùng pose ở t−1/t để suy ra vận tốc giả.

Với touchdown T và độ dịch SOCP s = p_planned − p_original:

    beta_t = clip((t − (T−10) + 1)/10, 0, 1)
    displacement_t = beta_t * s
    source_point_i_target = source_point_i_original + weight_i * displacement_t

Trong 10 frame cuối, toe/foot dịch nhiều nhất, ankle giảm còn 0.8, knee 0.35,
hip 0. Các point của chân trụ chỉ nhận mục tiêu dịch nhỏ theo hệ số có sẵn;
tâm chân trụ được giữ tại vị trí tiếp đất thực, cho phép yaw tại chỗ.
Root/tay không nhận source
offset. Mục tiêu được dựng lại từ source gốc bất biến, không cộng vào source đã
sửa ở vòng trước.

Ví dụ T=66: beta tăng 0.1…1 từ frame 56 tới 65. Tại frame 65, target source đã
nhận toàn bộ s. Tại frame 66, mục tiêu landing vẫn chứa đầy đủ s trước khi giải
IK, không quay lại mục tiêu cũ. XY planned là mục tiêu mềm để lấy vị trí gần
nhất khả thi; Z touchdown và neo tâm/độ cao của chân trụ vẫn là ràng buộc. Sau khi landing
được nhận, dùng vị trí thực làm tham chiếu, không tiếp tục kéo chân đã đặt tới một
planned chưa đạt.

Một lượt `iterate` của Omni có thể có nhiều vòng tuyến tính hóa bên trong;
đó không phải một lượt nominal IK rồi một lượt correction IK tách biệt.
Các biến là các biến Omni gốc (toàn thân trong cấu hình hiện có), không có
solver chân thứ hai sau đó. Chi phí mesh Omni được giữ nguyên, dùng target mới.
`leg_stance_point_weight` thuộc solver hai chân cũ; không áp dụng cho mesh loss
của flow mới. `leg_stance_shift_ratio` vẫn điều khiển độ dịch source nhỏ ở chân trụ.

Vị trí actual chưa chắc trùng planned nếu không với tới; lưu sai lệch riêng và
không chứng nhận cân bằng khi các kiểm tra thực tế không đạt. Nếu cả lượt Omni
không tìm được pose thỏa neo, ghi lỗi và giữ pose trước; không thêm lượt IK chữa
chân sau khi đã đặt ở vị trí cũ.

Code chính:
- `src/balance_source_offsets.py`: phân bố offset lên source chân.
- `SourceBalanceContext.target_point_offsets`: copy source gốc rồi dựng lại mesh.
- `refine_ipop(..., source_frame=...)`: tìm plan trước, gọi solver một lần cuối frame.
- `source_frame` trong `interaction_mesh_retargeter.py`: giải Omni với target đã dịch.

## Giữ vị trí tiếp đất mới, cho phép quay tại chỗ

Hai sửa lỗi sau touchdown:

1. Source offset không được biến mất khi chân vung trở thành chân trụ. Mỗi
   frame trụ, tính lại translation XY từ source hiện tại tới tâm tiếp đất thực
   đã chốt; cộng vào các mục tiêu source trước khi dựng mesh và giải Omni.
   Ankle/toe nhận cùng translation, giữ nguyên hướng ankle→toe của source;
   knee nhận phần nhỏ, hip giữ mục tiêu gốc. Offset của chân vung còn lại vẫn
   được tăng dần như trước. Mục tiêu luôn dựng từ source gốc, không cộng dồn.
2. Giữ tâm các marker chân tại tâm tiếp đất đã chốt suốt pha trụ, không cập nhật
   tâm neo theo frame trước. Giữ Z từng marker trong dung sai contact để bảo
   toàn mặt tiếp xúc; không khóa XY từng marker theo vị trí lúc touchdown.
   Do đó cho phép yaw quanh tâm nhưng không cho phép trượt về vị trí Omni cũ.

Ràng buộc trong SOCP Omni, với a là tập marker thực tại touchdown đã được nhận:

    abs(mean_i(p_i(q_n) + J_i*dq) - mean_i(a_i)) <= contact_tolerance
    abs(p_i.z(q_n) + J_i.z*dq - a_i.z) <= contact_tolerance

Dung sai tâm/độ cao mặc định 1 mm tính so với neo cố định, không tích lũy qua
frame. Không thêm mục tiêu/hàm phạt yaw hoặc ngưỡng 2°/frame. Cửa sổ XY gốc
của Omni theo frame trước vẫn áp dụng khi bật foot sticking, dùng đúng
`foot_sticking_tolerance` đang cấu hình; phần này giới hạn chuyển động marker
mỗi frame, còn neo tâm bổ sung loại bỏ trượt tích lũy. Hướng quay tiếp tục do
mesh loss của source và giới hạn khớp gốc quyết định.

XY planned vẫn là mục tiêu mềm trước/tại touchdown. Nếu IK chỉ tới gần planned,
neo tâm tại vị trí thực đã đạt được; không báo đã đạt planned khi chưa đạt và
không để chân bị kéo ngược sau đó. Chỉ giải một lượt Omni với source đã cộng
sai lệch mỗi frame; không giải Omni tới chân cũ rồi giải correction IK lần hai.
Phần VHIP/SOCP tìm planned và lịch tiếp xúc không đổi.

`BalanceTarget.relative_stance=True, fixed_stance_center=True` cho flow
source trước IK của runner `robot_retarget_socp_leg10.py`. FK sau giải và
kiểm tra cuối clip đều kiểm tra tâm/Z so với cùng neo touchdown, không so với
marker XY ban đầu (sẽ vô tình khóa yaw). Metadata:
`balance_stance_mode=fixed_landing_center_free_yaw`.

Snapshot trước lần sửa:
`.codex/backups/before-fixed-landing-center-20261122-180755/`.

NPZ: `balance_frame_flow=source_plan_add_offsets_single_omni_commit`,
`balance_leg_ik_solver=single_omni_source_offsets`,
`balance_correction_dofs=omni_original_dofs`. `qpos_before_balance` trong flow
này là seed trước IK, không phải motion Omni đã giải riêng;
`qpos_before_balance_kind=pre_ik_seed`. Original footprint trong Viser là tham
chiếu source đã mapping, còn planned footprint vẫn là yêu cầu của SOCP.

Chạy lại:

```bash
cd /home/dangdz/holosoma/src/holosoma_retargeting/holosoma_retargeting
bash scripts/test_lafan_dance_human_preview.sh
```

Snapshot trước sửa flow:
`.codex/backups/before-source-before-ik-20261122-114433/`.

## Pha không có chân trụ: Omni gốc, sau đó tiếp tục balance

Lịch tiếp xúc vẫn giữ nguyên. Trong flow SOCP/IPOP theo frame, `BalanceSchedule`
cho phép frame có hai cờ contact đều false; không tự gán thêm chân trụ. Hull
ở frame đó rỗng và không được đưa vào hàm đánh giá cân bằng.

- Có tiếp xúc: giữ nguyên flow VHIP/SOCP → source + offset → một lượt Omni IK
  → cập nhật pose; tâm chân trụ vẫn neo tại vị trí thực đã tiếp đất và được yaw.
- Không có tiếp xúc: gọi đúng một lượt Omni gốc cho frame hiện tại, mục tiêu
  source không offset, không `BalanceTarget`, không tìm chân/SOCP hay kiểm tra
  hull/XCoM/ZMP; vẫn cập nhật pose và chuyển frame bình thường.
- Tiếp đất sau khoảng không tiếp xúc: giải pose tiếp đất bằng Omni, chốt neo mới
  từ FK thực. Không mang neo của pha trụ đã kết thúc qua pha bay. Từ trạng thái
  có tiếp xúc đã chốt đó, các frame tiếp theo quay lại gate và balance như cũ.
- Cửa sổ dự đoán đi xuyên qua pha bay không được dùng công thức VHIP vốn giả
  thiết có lực đỡ liên tục; giữ plan hiện có, không ép VHIP mô tả pha bay và
  không thay bằng một phương trình dự đoán khác.

Các công thức và ngưỡng tìm chân/IK khi có lực đỡ không thay đổi. Vận tốc/gia tốc
vẫn tính từ trajectory thật; chỉ các mẫu không có lực đỡ bị loại khỏi kiểm tra
VHIP/ZMP. Nếu VHIP không hợp lệ ở frame **có tiếp xúc**, vẫn ghi nhận không hợp
lệ, không clamp giá trị để ép đạt cân bằng.

NPZ thêm `balance_flight_frames`, `balance_resume_frames`,
`balance_diagnostic_valid_frames`, `balance_flight_policy=original_omni_no_balance`.
`balance_xcom`/`balance_zmp` tại frame bay là NaN (không áp dụng). Clip chỉ có
pha bay không được chứng nhận balance. Pha bay không phải lỗi/fallback IK;
`balance_motion_fallback=flight_omni` ghi lại nhánh thực thi.

Script dance mặc định vẫn chạy full motion. Khi yêu cầu `--frames`/`--start-frame`,
đoạn được cắt theo đúng chỉ số yêu cầu, không tìm đoạn khác để tránh pha bay.

Snapshot trước sửa:
`.codex/backups/before-flight-omni-20261122-220021/`.

## Loss tìm chân hiện tại

Khoản phạt hull hai chân bổ sung đã được gỡ theo yêu cầu. Loss trở lại:

    E(s) = balance_distance_weight * d_capture(s)^2 + w_step * ||s||^2

`d_capture` là khoảng cách dự đoán tới miền riêng chân mới (đã inset), sau khi
trừ buffer XCoM. Đã bỏ `xcom_hull_weight` và residual/metadata của khoản phạt
bổ sung. Các phần neo tâm chân, yaw, pha bay, source offset trước IK và player
CoM/hull giữ nguyên. Bản ghép IK và độ dịch chân trong cùng SOCP đã được triển khai riêng ở
`examples/robot_retarget_joint_socp.py`; runner cũ vẫn dùng flow trước đó.

## Bản mới riêng: joint IK + foot SOCP

Runner: `examples/robot_retarget_joint_socp.py`.
Code: `src/balance_coupled_socp.py`, lớp `CoupledInteractionMeshRetargeter`.
Runner mới thay factory trong đúng process của nó, khôi phục factory sau chạy;
runner `robot_retarget_socp_leg10.py` và bản Omni gốc không bật solver mới.

Ở frame t, chỉ pose q_t và offset s của touchdown kế tiếp là biến tối ưu.
Các pose quá khứ đã chốt bất biến; không giải IK tương lai. Trong mỗi vòng:

1. Dựng mục tiêu source+offset, neo tâm/Z chân đang trụ, chân vung nhận offset
   beta*s tăng từ 0.1 tới 1 trong 10 frame cuối trước touchdown.
2. Giữ adjacency interaction mesh cố định trong frame. Source Laplacian và
   mục tiêu marker chân được biểu diễn theo cùng biến delta_s như Omni IK.
3. Tính CoM và Jacobian CoM tại q_n. Vận tốc dùng sai phân lùi trên trajectory
   đã chốt cùng CoM ứng viên tại t: d(v_t)/d(c_t)=1/dt ở t=1, 3/(2dt) ở t>=2.
4. Preview lấy source người, khớp trạng thái c/v hiện tại rồi chạy VHIP tới T.
   Jacobian residual theo pose được tính từ perturbation đồng thời c/v và
   Jacobian CoM; không giữ dự đoán cố định trong khi thay đổi q.
5. Một bài SOCP chứa cả delta_q và delta_s, giải Clarabel. Các thành phần:

       10 || L_robot(q_n) + J_L delta_q
             - L_source(s_n) - J_source delta_s ||^2
     + 1000 sum_soft || p_i(q_n)+J_i delta_q-g_i(s_n)-B_i delta_s ||^2
     + balance_distance_weight || r_n+J_q delta_q+J_s delta_s ||^2
     + w_step ||s_n+delta_s||^2
     + Omni regularization, smoothness và nominal tracking nếu có.

   r là loss capture cũ: dự đoán VHIP tới miền chân sắp đặt đã inset, trừ
   buffer XCoM. Không thêm lại khoản phạt hull hai chân đã bị gỡ.
6. Ràng buộc khớp, non-penetration/self-collision, neo tâm và Z chân trụ,
   cửa sổ yaw gián tiếp theo foot sticking gốc, reach, max dịch chân, tốc độ
   template vung chân và trust region đều nằm trong bài toán. Chân vung XY
   là mục tiêu mềm như flow trước; không buộc phải tới một điểm ngoài tầm.
7. Chuẩn hóa quaternion, FK nghiệm thực, tính lại c/v, chạy lại VHIP, tính
   đầy đủ loss thật và vi phạm ràng buộc. Merit dùng để tiến qua các nghiệm
   trung gian chưa đủ chính xác; chỉ nghiệm đạt kiểm tra ràng buộc phi tuyến
   được lưu làm best để chốt frame. Khi bước xấu, giảm trust region của cả
   q và s. Tối đa 10 lần thử SOCP; có thể dừng sớm khi ổn định.
8. Chốt đúng một pose của frame hiện tại và s khả thi tốt nhất. Nếu không
   có nghiệm mới tốt hơn, nghiệm khả thi đang giữ vẫn được dùng. Nếu không
   có bất kỳ nghiệm khả thi nào, giữ pose trước và ghi rõ failed frame;
   không nới neo hoặc chứng nhận cân bằng giả.

Frame 0 giữ lượt Omni khởi tạo tối đa 50 SQP như runner cũ; không tìm s ở bước
khởi tạo. Các frame còn lại tối đa 10 lần giải. Pha bay chạy Omni gốc, không
source offset/BalanceTarget; tiếp đất chốt neo mới từ chân thực đã đạt. VHIP
không hợp lệ trong frame có tiếp xúc được ghi nhận, giữ plan và chạy phần
Omni của frame đó, không clamp để giả đạt mô hình hay thay bằng LIPM.

Final diagnostics được tính từ FK và CoM thực; `balance_converged` có thể vẫn
false nếu ZMP, XCoM, vận tốc vung hay VHIP không đạt. Giảm loss dự đoán ở một
frame không chứng minh toàn clip tốt hơn. Nên so sánh lại cả đồ thị, số frame
failed và độ bám source. Chưa chạy retarget full motion để đánh giá hiệu quả.

Metadata mới: `balance_frame_flow=joint_current_ik_foot_socp`,
`balance_joint_solver_costs`, `balance_joint_rejected_steps`,
`balance_joint_invalid_forecast`, `balance_joint_capture_distances`.
Các trường CoM/feet/contact/foot targets vẫn dùng được trong Viser Player.

Chạy full motion người, output riêng:

```bash
cd /home/dangdz/holosoma/src/holosoma_retargeting/holosoma_retargeting
bash scripts/test_lafan_joint_socp.sh dance2_subject1
# Hoặc: bash scripts/test_lafan_joint_socp.sh dance2_subject2
```

Kết quả: `demo_results/g1/lafan_joint_socp/<motion>/<motion>.npz`.
Không truyền resume-retargeted. Muốn đối chiếu bản cũ, chạy script cũ bình
thường; không cần sửa file hoặc rollback checkout. Snapshot trước khi thêm
hook vào solver nằm trong `.codex/backups/before-joint-ik-socp-*`.

### Gate tìm chân của bản joint IK-SOCP

Đã tách hẳn dispatcher: `search_phase=None` gọi `r.iterate` Omni với plan đang
có, không gọi `solve_frame`, không tạo delta_s và không chạy Jacobian VHIP.
Chỉ gọi joint `solve_frame` khi gate XCoM vượt ngưỡng, có touchdown kế tiếp
trong cửa sổ pre-touchdown, chân đó đang vung và khoảng dự đoán không có pha
bay. Solver joint từ chối lời gọi không có phase để tránh dùng nhầm ở frame
bình thường.

Log `OMNI | no foot search` là IK thường, có thể theo plan đã nhận trước đó;
log `BALANCE | foot search dq+ds` mới là tìm chân. Frame bay ghi `FLIGHT`.
`balance_frame_iterations` chỉ đếm vòng tìm chân, bằng 0 ở frame không search;
`balance_joint_search_frames`/`balance_ordinary_omni_frames` ghi rõ nhánh chạy.

### Nới miền XCoM của bản SOCP tách riêng trước IK

Áp dụng cho `examples/robot_retarget_socp_leg10.py`, không phải bản joint.
Runner này mặc định `xcom_support_padding=0.10` m, thay buffer cũ 0.02 m;
CLI vẫn cho phép ghi đè. Miền nới theo khoảng cách Euclid ra ngoài hull
10 cm trong XY, dùng cho gate và đánh giá capture của ứng viên trước IK.
Không đổi flow SOCP tìm chân rồi cộng offset source trước một lần Omni IK,
không đổi support_margin 5 mm, miền ZMP, reachability hay tối đa 10 vòng.
Gate giữ ngưỡng 1 cm ngoài miền đã nới. Nới miền không bảo đảm IK khả thi.
Chạy `bash scripts/test_lafan_socp_padding10cm.sh dance2_subject1` để lưu riêng
vào `demo_results/g1/lafan_socp_padding10cm/dance2_subject1/`.
Thay đổi nhầm ở runner/script joint đã được khôi phục về trước khi nới miền.
