# Bản riêng: SOCP + IK cả chuỗi chân từ touchdown − 5

File chạy: `examples/robot_retarget_socp_leg5.py`.
Code riêng: `src/balance_leg_chain.py`.
Bản cũ `examples/robot_retarget_socp.py` vẫn mặc định `pre_touchdown` (IK tại T−1).
Runner mới chọn `touchdown_ik_timing=leg_chain_5`; các hook trong engine dùng chung
chỉ được bật ở mode này. Snapshot trước tích hợp:
`.codex/backups/before-leg-chain5-20261122-074708/` ở gốc repository.

## Flow

1. Mỗi frame, chạy Omni như bình thường từ source người để có pose thử q_trial.
   Chưa chốt pose này vào robot output.
2. Trong 10 frame cuối của swing trước touchdown T, kiểm tra XCoM. Nếu vượt
   ngưỡng, dùng VHIP, loss đặt chân, Taylor/SOCP và ngân sách 10 vòng như bản cũ.
   Đây vẫn là tìm vị trí touchdown kế tiếp; chân đang trụ không nhận biến dịch.
   Điểm thử SOCP không chạy IK. Giữ vị trí planned tốt nhất đã tìm được.
3. Tới T−5, nếu đã có kế hoạch, bắt đầu IK bổ sung của chuỗi chân sắp đặt.
   Mỗi frame trong T−5, T−4, T−3, T−2, T−1 cập nhật mục tiêu theo khoảng cách
   còn lại, rồi chỉ giải các khớp của chân đó. Khi gate đóng vẫn thực hiện
   kế hoạch đã có. Nếu kế hoạch chỉ được tìm muộn hơn, bắt đầu từ frame đó.
4. Tại T, dùng mục tiêu touchdown làm neo XYZ, tiếp tục giữ trong pha trụ.
   Nếu cần chỉnh lại một chân đang trụ theo neo đã nhận, mỗi lượt vẫn chỉ giải
   khớp của chính chân đó; các biến còn lại được giữ nguyên trong lượt đó.
5. Chốt pose cuối frame sau IK, rồi mới sang frame tiếp. Không giải IK quá khứ
   hoặc tương lai. Không có motion nào bị chạy tự động chỉ bằng việc chọn runner.

Ví dụ T=66: frame 56–60 tìm kế hoạch nhưng chưa sửa chân; frame 61–65 bắt đầu
IK chuỗi chân; frame 66 trở đi giữ neo touchdown. Nếu XCoM không kích hoạt hoặc
chưa nhận kế hoạch chỉnh thì không bật IK bổ sung này.

## Dịch mục tiêu các point của chân

Ở frame t < T, lấy tâm các marker bàn chân thực tại pose Omni tạm:

    p_F,t = mean(foot_markers(q_trial))
    d_t = (p_planned.xy − p_F,t.xy) / (T − t)

Tại T−5, sửa 1/5 khoảng cách hiện tại; T−4 sửa 1/4 khoảng cách còn lại; …;
T−1 sửa toàn bộ phần còn lại. Vị trí planned có thể tiếp tục được cập nhật bởi
SOCP ở mỗi frame. Không cộng lại một offset cố định vào frame đã sửa trước đó.

Mỗi body/marker i trên chuỗi chân có một hệ số a_i:

    a_i = clip(length(hip → i) / mean(length(hip → foot_markers)), 0, 1)^2
    a_hip = 0
    a_foot_marker = 1
    x_i_des.xy = x_i(q_trial).xy + a_i * d_t
    x_i_des.z  = x_i(q_trial).z

Chiều dài là tổng khoảng cách giữa các body cha/con trên chuỗi MuJoCo tại pose
thử. Vì vậy mục tiêu hông giữ nguyên; các điểm đùi/cẳng chân dịch ít hơn các
điểm gần cổ chân; bàn chân nhận toàn bộ d_t. Đây là **hệ số dịch mục tiêu**, không
phải tăng/giảm trọng số loss của Omni.

Các point là body origin và marker trên chuỗi robot sau lượt Omni từ source
người. Chúng không bị ghi đè trực tiếp vào hình học robot. Mục tiêu Cartesian
được dùng cho IK; do tính cứng của các đoạn xương, không đảm bảo mọi point thực
tế cùng đạt chính xác độ dịch mục tiêu. Bàn chân có ràng buộc bám riêng.

Trong swing, chỉ bám XY của bàn chân và giữ Z làm mục tiêu mềm. Khi touchdown,
bàn chân bám footprint XYZ của kế hoạch. Template hình học dùng cho SOCP cũng
phân bố correction trên 5 frame này; không tiếp tục giả định chỉ sửa tại T−1.
Giới hạn vận tốc được kiểm tra trên template và bước chuyển thực tế sau IK.

## IK chỉ chân

Chuỗi hip → foot được nhận dạng từ cây body/joint MuJoCo của các marker chân,
không hardcode tên hay vị trí cột khớp. Với G1, kiểm tra cấu trúc cho thấy:

- Chân trái: qpos indices 7–12.
- Chân phải: qpos indices 13–18.

Trong một lượt giải, biến chỉ là dq_leg của các hinge/slide joint trên chuỗi
chân được chọn. Không đưa base pose, waist, tay hoặc chân bên kia vào biến.

    min_dq_leg Σ_i ||x_i(q_n) + J_i,leg dq_leg − x_i_des||²
               + 0.001 ||dq_leg||²

Kèm:

- ||dq_leg|| <= step_size (trust region của Omni).
- Giới hạn khớp khi được bật và các ràng buộc collision hiện có của Omni.
- Trong swing: sai số XY các marker bàn chân <= contact_tolerance.
- Trong stance: sai số XYZ các marker bàn chân <= contact_tolerance.

Cập nhật chỉ q_leg; mọi giá trị q khác giữ chính xác bằng pose trước lượt IK
chân đó. Không chuẩn hóa lại quaternion base hoặc gọi solver toàn thân làm
fallback. Mục tiêu point cố định trong một frame; mỗi vòng chỉ tuyến tính hóa
lại FK/Jacobian. Dừng theo ik_iterations hoặc norm(dq_leg) < 1e−6.

"Khóa thân/tay/base" áp dụng cho **IK bổ sung so với q_trial cùng frame**. Lượt
Omni thông thường trước đó vẫn retarget toàn thân từ source theo flow hiện có;
không đóng băng thân robot xuyên suốt clip.

Nếu chân không với được vị trí mới khi base/hip cố định, IK có thể không khả
thi. Giữ pose trước correction, ghi balance_plan_execution_failed và tiếp tục;
không tự nới giới hạn hay chuyển sang IK toàn thân. Đây là bản thử nghiệm,
chưa có chứng nhận cân bằng hay thực thi trên toàn OMOMO/robot thật.

## Chạy thử

```bash
cd /home/dangdz/holosoma/src/holosoma_retargeting/holosoma_retargeting

python examples/robot_retarget_socp_leg5.py \
  --task-type robot_only \
  --robot g1 \
  --data-format smplh \
  --data-path demo_data/OMOMO_new \
  --task-name sub3_largebox_003 \
  --save-dir demo_results/g1/omomo_socp_leg5 \
  --resume-retargeted demo_results/g1/robot_only/omomo/sub3_largebox_003.npz \
  --retargeter.balance.max-iterations 10
```

Replay vẫn chỉ hai màu original/planned:

```bash
python viser_player.py \
  --qpos-npz demo_results/g1/omomo_socp_leg5/sub3_largebox_003.npz \
  --robot-urdf models/g1/g1_29dof.urdf \
  --no-assume-object-in-qpos --show-foot-placements --loop
```

NPZ ghi `balance_correction_dofs=leg_chain_only`, `balance_ik_lead_frames=5`,
`balance_touchdown_ik_timing=leg_chain_5` và các cờ/sai số thực hiện kế hoạch như
bản cũ. Kết quả được lưu vào thư mục riêng để đối chiếu.
