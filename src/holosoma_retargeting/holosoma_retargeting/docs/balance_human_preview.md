> Flow đã được thay bằng **cộng offset vào source trước một lượt Omni IK**.
> Xem [balance_source_before_ik.md](balance_source_before_ik.md) cho code hiện tại.
> Các mô tả "Omni pose tạm rồi IK chân" bên dưới là lịch sử bản trước.

# Retarget dance LAFAN chỉ từ motion người, không cần resume

Code mới: `src/balance_human_preview.py`.
Script chạy: `scripts/test_lafan_dance_human_preview.sh`.
Snapshot trước thay đổi: `.codex/backups/before-human-preview-20261122-101841/`.

## Flow giữ nguyên

```text
Source người frame t → Omni bình thường → q_trial, chưa chốt
  ↓
CoM/vận tốc robot hiện tại + biến thiên motion người tương lai
  ↓
VHIP dự đoán tới touchdown → SOCP tìm vị trí chân khi gate mở
  ↓
Từ T−10: IK đồng thời hai chân, bàn chân trụ giữ neo XYZ
  ↓
Chốt q_final_t vào robot → frame tiếp theo
```

Chỉ thay nguồn dữ liệu nhìn trước. Công thức VHIP, loss SOCP, trust region,
ngân sách 10 vòng, gate XCoM, lịch tiếp xúc và bộ giải IK hai chân giữ nguyên.
Không chạy một lượt nominal IK toàn clip trước balance, không giải IK tương lai.
Các mục tiêu chân trụ vẫn là hard anchor theo contact_tolerance; chỉ điểm giữa
chân trụ có chi phí mềm như bản hai chân hiện tại.

## Quỹ đạo proxy từ motion người

Source đã qua preprocessing hiện có: đơn vị mét, Z-up, scale/mapping về robot.
Phân bổ khối lượng body của robot cho landmark người được map gần nhất theo
ancestor trong cây robot; phần gốc chưa có landmark dùng landmark torso/root.
Không lấy khối lượng môi trường hoặc object ngoài subtree robot.

    w_j = sum(robot body mass attached to landmark j) / total robot mass
    c_Hproxy(k) = sum_j w_j * human_point_j(k)

Đây là quỹ đạo **proxy dùng khối lượng robot**, không phải CoM người chính xác,
cũng không phải FK/CoM robot tương lai đã được giải IK. Các chuyển động tương
đối của chi trên, chi dưới và torso có thể ảnh hưởng XYZ của proxy, kể cả khi
root người đứng yên. Khác fallback cũ chỉ dịch XY của pose seed.

## Căn chỉnh theo trạng thái robot hiện tại

c_R,t là CoM từ FK pose Omni tạm. Vận tốc v_R,t được ước lượng chỉ từ robot
hiện tại và các frame trước đã chốt:

    t=0: v_R=0
    t=1: v_R=(c_t−c_(t−1))/dt
    t>=2: v_R=(3*c_t−4*c_(t−1)+c_(t−2))/(2*dt)

Gate vẫn dùng XCoM robot:

    xi_t = c_R,t.xy + v_R,t.xy / sqrt(g / h_R,t)

Không dùng XCoM người hoặc FK của một pose robot tương lai chưa xử lý để kích
hoạt correction. Đạo hàm hồi cứu cuối clip vẫn dùng trạng thái robot thực đã
retarget theo code cũ; nó có thể khác ước lượng vận tốc nhân quả khi chạy từng
frame.

Với tau >= 0, quỹ đạo nhìn trước:

    c_hat(t+tau) = c_R,t + c_Hproxy(t+tau) − c_Hproxy(t)
                   + tau*exp(−tau/tau_b)*(v_R,t − dot(c_Hproxy)_t)

Mặc định tau_b=0.2 giây, cấu hình `human_preview_velocity_time`. Dùng nội suy
Cubic Hermite với đạo hàm source Savitzky–Golay 5 mẫu/bậc 3, nên tại tau=0:

    c_hat(t) = c_R,t
    dot(c_hat)(t) = v_R,t

Giữ lịch sử CoM robot thật ở phía trước và chỉ tạo dự đoán cho phần tương lai
cần tới touchdown, thêm tối đa hai mẫu cho đạo hàm. VHIP nhận vận tốc đầu từ
robot thật; không nạp toàn clip seed vào VHIP để suy ra gia tốc/ZMP. Các kiểm
tra ZMP trong ứng viên dùng cùng đoạn dự đoán cục bộ. Không clamp chiều cao hay
g+ddot(c_z); quỹ đạo không hợp lệ bị báo và loại, không được đánh dấu cân bằng.

Các pose seed vẫn là dữ liệu hình học khởi tạo cho footprint. Sau frame đầu,
hình học seed dựa trên pose Omni đầu đã giải; XY chân nhìn trước theo nguồn
người. Chúng không phải pose tương lai đã thực thi. Mỗi frame nguồn người vẫn
được giải lại qua Omni trước khi balance và chốt robot.

## Chọn nguồn nhìn trước

- `--retargeter.balance.preview-source human`: chỉ dùng motion người để nhìn
  trước; không được kèm `--resume-retargeted`.
- `auto` (mặc định): dùng human preview khi không có motion robot đầu vào;
  giữ đường dùng saved motion nếu người dùng cung cấp resume/q_nominal.
- `saved`: yêu cầu có resume hoặc q_nominal.

Việc chuẩn bị source mesh trước vòng frame vẫn tồn tại vì thuật toán cần
motion/lịch đặt chân phía trước, nhưng không giải IK trong bước chuẩn bị.

## Chạy test dance có sẵn trong workspace

Kích hoạt môi trường hsretargeting trước. Script lấy 300 frame đầu của
`demo_data/lafan/dance2_subject1.npy`, kiểm tra các frame mất tiếp xúc nội bộ
bằng detector hiện có (không sửa lịch tiếp xúc), lưu clip nguồn riêng và chạy
retarget với human preview. Script không tạo hoặc đọc robot NPZ tham chiếu.

```bash
cd /home/dangdz/holosoma/src/holosoma_retargeting/holosoma_retargeting
bash scripts/test_lafan_dance_human_preview.sh
```

Nếu đã có đoạn `.npy` muốn test, chạy trực tiếp:

```bash
python examples/robot_retarget_socp_leg10.py \
  --task-type robot_only \
  --robot g1 \
  --data-format lafan \
  --data-path demo_data/lafan \
  --task-name dance2_subject1_human300 \
  --save-dir demo_results/g1/lafan_leg10_human \
  --task-config.ground-range -10 10 \
  --retargeter.foot-sticking-tolerance 0.02 \
  --retargeter.balance.preview-source human \
  --retargeter.balance.max-iterations 10 \
  --retargeter.balance.leg-stance-shift-ratio 0.15 \
  --retargeter.balance.leg-stance-point-weight 0.1
```

Replay hai màu original/planned:

```bash
python viser_player.py \
  --qpos-npz demo_results/g1/lafan_leg10_human/dance2_subject1_human300.npz \
  --robot-urdf models/g1/g1_29dof.urdf \
  --no-assume-object-in-qpos --show-foot-placements --loop
```

NPZ ghi `balance_preview_source=human_motion_robot_mass_proxy`,
`balance_velocity_source=causal_robot_history`, `balance_human_preview_proxy`,
`balance_human_preview_weights` cùng các trạng thái robot thực/IK failure có sẵn.

Đây vẫn là dự đoán xấp xỉ: proxy chưa mô hình hóa đầy đủ COM offset/rotation của
các đoạn cơ thể robot và không chứng nhận robot sẽ thực hiện được kế hoạch.
Không hỗ trợ flight phase trong bản balance hiện tại; không tự gán chân đang
bay thành chân trụ. Kết quả chưa được xác nhận thành công trên toàn dance.
