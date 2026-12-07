# Tìm độ dịch chân bằng Sequential SOCP, không dùng CMA-ES

## Phạm vi và liên hệ với paper

File chạy mới: `examples/robot_retarget_socp.py`.
Thuật toán tìm gia số chân: `src/balance_socp.py::search_socp`.
Dùng bộ đánh giá VHIP và vùng đặt chân trong chế độ mặc định; chế độ continuous
cũ dùng source → IK frame hiện tại → VHIP trong
`src/balance_ipop.py`; tên file là tên lịch sử, nhánh SOCP không gọi search_ipop,
không import cma và không sinh quần thể ngẫu nhiên.

Trong paper OmniRetarget, mục Sequential SOCP Details, Eq. (15), robot cập nhật:

    q_(n+1) = q_n + dq_n
    L(q_n+dq) ≈ L(q_n) + J_L(q_n) dq
    ||dq||_2 <= epsilon_q

Bản mở rộng làm tương tự đối với độ dịch chân, ngoài bài toán Omni IK có sẵn:

    s_n = p_n - p_0                 (hai biến XY)
    s_(n+1) = s_n + ds_n
    r(s_n+ds) ≈ r(s_n) + J_r(s_n) ds

Đây là Taylor bậc một quanh nghiệm hiện tại s_n. Xem như Maclaurin theo gia số
mới ds tại ds=0, không phải khai triển quanh tọa độ chân tuyệt đối bằng 0.
Không thay đổi các phương trình của paper và không gọi bản mở rộng là nguyên
bản Eq. (15). Paper tối ưu dq, bản này bổ sung SOCP theo ds ở tầng tìm chân.

## Chế độ mặc định: tìm chân trong 10 frame cuối, IK tại touchdown−1

`touchdown_ik_timing=pre_touchdown`, `touchdown_search_window_frames=10`.
Chọn touchdown tương lai gần nhất có thời điểm T. Chỉ xét mất cân bằng và tìm
chân khi chân đó đang vung và `T-10 <= t <= T-1`. Nếu swing ngắn hơn 10 frame,
cửa sổ bắt đầu từ liftoff. Không bỏ qua touchdown gần nhất để chọn bước xa hơn.
Ngoài cửa sổ, giữ Omni bình thường; không bật SOCP chỉ vì XCoM đang lệch.

Với mỗi ứng viên s trong cửa sổ:

1. Kiểm tra giới hạn độ dịch, reachability và vận tốc kế hoạch.
2. Giữ đường vung Omni tới T-2. Tại T-1, mục tiêu XY là vị trí touchdown được
   chọn, Z để Omni quyết định. Từ T tới hết pha trụ, giữ footprint XYZ đã chọn.
   Chân đang trụ không nhận gia số s, các marker vẫn là dữ liệu cố định.
3. Dùng pose Omni tạm hiện tại, lịch sử đã chốt và dữ liệu nhìn trước để dự đoán
   VHIP tới T. **Không chỉnh source chân, không chạy IK chỉnh chân cho từng
   ứng viên hoặc điểm sai phân trong chế độ này**, kể cả khi t=T-1.
4. Đánh giá điểm dự đoán so với footprint kế hoạch có buffer:

    r(s) = eta_hat_T - project(eta_hat_T, B_T(s))
    D(s) = ||r(s)||
    J_true(s) = w_bal ||r(s)||² + w_p,t ||s||²

Trong một lần tìm ở frame t, eta_hat_T dựa trên pose Omni hiện có, không thay
đổi theo s thông qua IK. Jacobian sai phân hữu hạn vì vậy đánh giá ảnh hưởng
của vị trí footprint lên residual, không chứa đạo hàm nghiệm IK. Công thức
VHIP, SOCP/Taylor, loss và giới hạn 10 vòng giữ nguyên. Khi sang frame mới,
dự đoán được cập nhật từ pose Omni mới.

Điểm ứng viên khả thi ở đây nghĩa là khả thi theo hình học/vận tốc kế hoạch,
chưa được IK chứng nhận. `balance_candidate_validation=geometry_and_vhip_no_ik`.
Tại T-1, sau tìm kiếm, mới dịch source chân và giải IK frame hiện tại bám XY;
đây là lần thực hiện correction trước touchdown. Từ T trở đi, IK giữ neo XYZ
của kế hoạch đã nhận trong pha trụ. Nếu gate đóng tại T-1 nhưng đã có kế hoạch
từ frame trước, vẫn thực hiện kế hoạch đó. Nếu chưa có kế hoạch chỉnh, không
bật thêm IK chỉnh chân.

Kiểm tra vận tốc phải bao gồm bước từ T-2 tới T-1 và từ T-1 tới T. Không giả
vờ rằng độ dịch đã được nội suy vào 10 frame trước, vì các frame đó chưa sửa
chân. Khi đến T-1, dùng vị trí thực tế frame trước để kiểm tra lại. Giới hạn
vận tốc không được nới tự động. Nếu IK hoặc vận tốc thực không đạt, giữ pose
trước lần IK correction, ghi lỗi thực hiện và tiếp tục, không báo đã khớp plan.

Buffer XCoM giữ nguyên: residual được tính với hull rồi trừ bán kính buffer
theo hướng chiếu gần nhất. Hull vật lý dùng kiểm tra ZMP không được mở rộng.

w_p,t = alpha*w_p0 khi frame trước vừa nhận cập nhật vị trí chân, ngược lại là
w_p0. Mặc định w_p0=0.1, alpha=0.2. Không giảm toàn bộ chi phí Omni.

## Jacobian của hàm đánh giá vị trí chân

    J_r[:,i] ≈ (r(s+h e_i) - r(s-h e_i))/(2h)

h mặc định 0.001 m. Nếu chỉ một phía khả thi, dùng sai phân một phía; nếu cả
hai phía không đánh giá được, thu trust region trong ngân sách. Cache chỉ ứng
viên giống hệt. Các điểm sai phân cũng được đưa vào incumbent nếu tốt hơn.

Bản trước vẫn có thể đối chiếu qua `touchdown_ik_timing=continuous`: tìm ở mọi
frame khi gate XCoM mở, đánh giá ứng viên qua source + IK hiện tại + VHIP và
thực hiện kế hoạch suốt đường vung. Đây không phải flow mặc định mới.

## SOCP ở vòng n

Biến: ds thuộc R². Giải:

    min_ds w_bal ||r_n + J_r,n ds||² + w_p,t ||s_n+ds||²

với:

    ||ds|| <= epsilon_s
    ||s_n+ds|| <= max_step_adjustment
    ||p_0+s_n+ds - c_xy,td_reference|| <= max_leg_reach_xy
    ||f_target,k(s_n+ds)-f_target,k-1(s_n+ds)|| <= max_swing_speed*dt

Quỹ đạo mục tiêu chân phụ thuộc affine vào s khi giữ hệ số quintic blend, nên
các điều kiện vận tốc trên là ràng buộc nón bậc hai. Đây là ràng buộc trên kế
hoạch tương lai; khả năng thực thi IK tương lai chưa được chứng nhận.

Code dùng biến epigraph tau và ràng buộc SOC:

    z = [sqrt(w_bal)*(r_n+J_r,n ds); sqrt(w_p,t)*(s_n+ds)]
    ||[2z; tau-1]|| <= tau+1
    min tau

Ràng buộc này tương đương tau >= ||z||², nên bài toán có hàm mục tiêu tuyến
tính và các ràng buộc SOC. Giải bằng CVXPY/CLARABEL như trong project.

## Cập nhật và kiểm chứng phi tuyến

- Lấy ứng viên s_trial=s_n+ds* từ SOCP.
- Gọi lại bộ đánh giá thật, không dùng riêng giá trị tuyến tính hóa để chấp nhận.
- Giữ ứng viên khả thi có J_true nhỏ nhất đã thực sự đánh giá.
- Nếu không cải thiện, thu epsilon_s còn một nửa, không nới reachability,
  vận tốc, collision hay ngưỡng chấp nhận.
- epsilon_s ban đầu 0.02 m, sàn 0.00001 m.
- Nếu khởi tạo cũ không khả thi, thử phép chiếu SOCP vào miền hình học hợp lệ
  rồi kiểm tra lại IK/VHIP. Nếu vẫn không đánh giá được, giữ kế hoạch cũ;
  không dùng tìm kiếm ngẫu nhiên hoặc tự đổi mô hình để tạo nghiệm giả.

## Flow đầy đủ

```text
Chuẩn bị source mesh và tham chiếu nhìn trước (không giải IK tương lai)
Mỗi frame t:
  source → Omni bình thường → pose tạm
  chọn touchdown kế tiếp T
  nếu chân đang vung và T-10 <= t <= T-1:
    kiểm tra XCoM
    nếu vượt ngưỡng: SOCP tìm chân, tối đa 10 vòng, chưa sửa pose
    lưu vị trí kế hoạch tốt nhất
  nếu t == T-1 và đã có kế hoạch:
    dịch source chân, IK frame t bám XY kế hoạch, giữ chân trụ
  nếu chân đang trụ thuộc kế hoạch đã nhận:
    IK frame t giữ neo XYZ của kế hoạch
  chốt pose cuối cùng vào motion robot rồi mới sang frame tiếp
Cuối clip: kiểm tra thực tế và lưu kết quả
```

Ví dụ T=66: frame 56–65 kiểm tra và tìm chân khi cần; frame 56–64 không IK
chỉnh chân sắp đặt, frame 65 mới thực hiện correction; frame 66 trở đi giữ neo
chân vừa đặt. Lịch tiếp xúc không bị đổi, không giải qpos quá khứ hoặc tương lai.

MuJoCo data nội bộ là vùng làm việc của FK/IK, không phải motion robot đã chốt.
Hết 10 vòng vẫn giữ incumbent khả thi hoặc kế hoạch cũ và đi tiếp. Không chứng
nhận cân bằng chỉ từ khoảng cách dự đoán bằng không.

NPZ lưu `balance_search_window_frames` (mask), `balance_search_window_size`,
`balance_touchdown_ik_timing`, `balance_candidate_validation`, và các trường
thực hiện kế hoạch `balance_plan_execution_*`. Frame ngoài cửa sổ có
`balance_trigger_distances=NaN`: gate không được đánh giá ở frame đó.

Snapshot trước đổi timing:
`.codex/backups/before-late-touchdown-20261122-073122/`.

### Nguồn dữ liệu nhìn trước

VHIP vẫn dùng công thức, đạo hàm và bộ tích phân cũ để dự đoán tới touchdown.
Các frame tương lai là tham chiếu **chưa thực thi**:

- Có `--resume-retargeted`: dùng motion lưu làm nhìn trước/khởi tạo. Không bỏ
  qua Omni tại mỗi frame như flow cũ; file đó không phải đầu ra đã chốt.
- Có `q_nominal_list`: dùng nó làm tham chiếu nhìn trước.
- Không có hai nguồn trên: khởi tạo nhìn trước bằng pose seed, dịch XY theo
  quỹ đạo gốc người; giữ chiều cao/orientation/joints seed. Đây là ước lượng
  thô, chưa phải motion robot đã giải IK và không bảo đảm dự đoán chính xác.
  Không dịch Z của seed theo hông người vì sẽ kéo cả bàn chân khỏi mặt đất.

Việc chuẩn bị source mesh trước vòng frame chỉ để đọc motion đã biết và phục vụ
nhìn trước, không chạy một lượt nominal IK toàn clip. Nguồn chân tham chiếu vẫn
là người sau mapping/scale. Dữ liệu dự đoán tương lai không được coi là trạng
thái thực của robot.

`qpos_before_balance` và `_before_balance.npz` lưu pose Omni tạm ở từng frame,
sau khi frame trước đã chốt; không phải một lượt Omni độc lập toàn clip.
NPZ có `balance_frame_flow=source_omni_trial_gate_socp_foot_ik_commit`,
`balance_preview_source` và `balance_nominal_costs`.
Snapshot trước đổi flow:
`.codex/backups/before-interleaved-flow-20261122-002051/`.

## Chạy thử

Không cần cma cho nhánh này; CVXPY, CLARABEL, NumPy và SciPy đã thuộc pipeline.

```bash
cd /home/dangdz/holosoma/src/holosoma_retargeting/holosoma_retargeting
python examples/robot_retarget_socp.py \
  --task-type robot_only \
  --robot g1 \
  --data-format smplh \
  --data-path demo_data/OMOMO_new \
  --task-name sub3_largebox_003 \
  --save-dir demo_results/g1/omomo_socp \
  --resume-retargeted demo_results/g1/robot_only/omomo/sub3_largebox_003.npz \
  --retargeter.balance.xcom-trigger-threshold 0.01 \
  --retargeter.balance.xcom-support-padding 0.02 \
  --retargeter.balance.max-iterations 10 \
  --retargeter.balance.touchdown-ik-timing pre_touchdown \
  --retargeter.balance.touchdown-search-window-frames 10 \
  --retargeter.balance.socp-step-size 0.02 \
  --retargeter.balance.socp-fd-step 0.001 \
  --retargeter.balance.foot-position-weight 0.1 \
  --retargeter.balance.foot-weight-after-edit 0.2
```

File chạy tự chọn placement_optimizer=socp, source_mesh và VHIP. Không dùng
robot_retarget_ipop.py để chạy bản mới vì file cũ vẫn chọn CMA-ES để đối chiếu.

## Log và giới hạn

Log ghi SOCP, frame đang dừng, iteration, trust radius, accepted, distance và
objective thật. NPZ ghi balance_optimizer=socp, balance_planning_mode=socp_future_foot,
balance_ik_scope=current_frame_only và balance_search_history. Trường lịch sử
balance_ipop_history cũ được giữ như alias để tương thích, không có nghĩa nhánh
này chạy CMA-ES. Trong SOCP, cột population=1 và restart=0.

Đây là tối ưu lồi cục bộ của một hàm phi tuyến qua IK/VHIP, không có bảo đảm
hội tụ toàn cục hoặc thành công sau 10 vòng. Phép chiếu lên polygon có thể không
trơn tại cạnh/góc. Sai số mô hình VHIP lớn hoặc IK không khả thi vẫn có thể làm
thuật toán không cải thiện. Đổi optimizer không tự sửa chất lượng dự đoán.
Bản mới chưa được xác nhận thành công trên toàn clip OMOMO hoặc robot thật.

Snapshot ba file tích hợp trước thay đổi:
`.codex/backups/before-foot-socp-20261121-213458/` ở gốc repository.

## Chân trụ và thực hiện kế hoạch

Chỉ touchdown kế tiếp nhận gia số đặt chân. Chân đang trụ không được chọn làm
biến tối ưu. Trong mode mặc định, giữ Omni cho chân vung tới T-2; chỉ tại T-1
mới sửa XY chân sắp đặt, rồi giữ neo XYZ khi chân chạm đất. Thực hiện IK chỉ ở
frame đang xử lý, không giải một cửa sổ quá khứ/tương lai.

`balance_foot_policy=search_last_swing_frames_ik_at_touchdown_minus_one`.
Không có thêm cơ chế chống rung toàn clip. Nếu IK thực hiện thất bại, ghi
`balance_plan_execution_failed`, giữ pose trước correction và đi tiếp;
`balance_converged` không được đánh dấu true nếu có lỗi thực hiện.

## Replay vị trí chân

Bật `--show-foot-placements` trong `viser_player.py`. Viền cam là vị trí robot
trước balance tại đầu từng pha tiếp xúc; viền xanh lam là touchdown dự kiến sau
chỉnh. Chỉ hiển thị hai màu original/planned. Viền được chiếu lên XY,
không phải miền an toàn. Viewer báo độ trôi XYZ lớn nhất của từng marker so với
đầu pha và vận tốc giữa các frame cùng pha. Không dùng tâm bàn chân để che rung
xoay. Các thông số này đo trôi/rung, không chứng nhận cân bằng động lực học.

NPZ mới lưu `balance_feet_before`, `balance_feet_after`, `balance_foot_links`,
`balance_foot_sides`, `balance_human_reference_feet`, `balance_contact_phases`.
Vị trí robot trước balance chỉ dùng để so sánh; tham chiếu nguồn của thuật toán
vẫn lấy từ người. File G1/T1 cũ có `qpos_before_balance`, `balance_contacts` và
`balance_foot_targets` được tái tính FK để xem ngay, không retarget lại.

Các trường lưu bổ sung chỉ phục vụ replay và không thay đổi kết quả tối ưu.

```bash
python viser_player.py \
  --qpos-npz demo_results/g1/omomo_socp/sub3_largebox_003.npz \
  --robot-urdf models/g1/g1_29dof.urdf \
  --no-assume-object-in-qpos --show-foot-placements --loop
```

Bản trước thay đổi được sao lưu trong
`.codex/backups/before-foot-overlay-20261121/` ở gốc repository. File motion đã
retarget không bị sửa.

## Bản thử riêng: IK cả chuỗi chân từ T−5

Xem [balance_socp_leg5.md](balance_socp_leg5.md), chạy bằng
`examples/robot_retarget_socp_leg5.py`. Bản này dịch mục tiêu bàn chân nhiều
nhất, giảm dần qua các body của chân và về 0 tại hông; mỗi lượt IK bổ sung chỉ
có biến của chân được chọn. Runner hiện tại vẫn dùng flow T−1 mặc định.

## Bản thử riêng: 10 frame, điểm giữa chân trụ dịch nhẹ

Xem [balance_socp_leg10.md](balance_socp_leg10.md), chạy bằng
`examples/robot_retarget_socp_leg10.py`. Chân vung nhận độ dịch lớn nhất ở bàn
chân; chân trụ giữ neo bàn chân và nhận mục tiêu mềm nhỏ cho các point giữa
chân (mặc định tối đa 15% bước chỉnh chân vung). Các bản trước vẫn giữ timing cũ.
