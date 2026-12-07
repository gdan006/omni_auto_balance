> Flow đã được thay bằng **cộng offset vào source trước một lượt Omni IK**.
> Xem [balance_source_before_ik.md](balance_source_before_ik.md) cho code hiện tại.
> Các mô tả "Omni pose tạm rồi IK chân" bên dưới là lịch sử bản trước.

# Bản thử 10 frame: chân vung dịch mạnh, chân trụ có mục tiêu mềm nhỏ

Runner riêng: `examples/robot_retarget_socp_leg10.py`.
Code riêng: `src/balance_leg_chain10.py`.
Mode: `touchdown_ik_timing=leg_chain_10`.
Bản T−1 và bản 5 frame vẫn dùng runner cũ, mặc định cũ.
Snapshot trước tích hợp: `.codex/backups/before-leg-chain10-20261122-083412/`.

## Flow

1. Source người → Omni bình thường → pose thử q_trial, chưa chốt motion robot.
2. Trong 10 frame cuối trước touchdown T, khi chân sắp đặt đang vung, kiểm tra
   XCoM và tìm vị trí chân bằng VHIP/Taylor/SOCP như trước. Không thay loss tìm
   chân hoặc biến tối ưu của chân đang trụ. Tối đa 10 vòng tìm kiếm mỗi frame;
   không giải IK tương lai và không chạy IK cho từng điểm thử SOCP.
3. Từ T−10, nếu đã nhận kế hoạch chỉnh, bắt đầu IK bổ sung. Chân vung tiến về
   planned; các điểm giữa chân trụ nhận mục tiêu mềm nhỏ, còn marker bàn chân
   trụ giữ nguyên XYZ. Nếu kế hoạch mới chỉ được tìm muộn hơn thì bắt đầu từ
   frame đó. Gate đóng vẫn thực hiện kế hoạch đã nhận.
4. Tại T, XY chân đang đặt là mục tiêu mềm; Z touchdown vẫn được ràng buộc.
   Sau khi chấp nhận IK, dùng footprint thực đạt được làm neo XYZ tới hết pha trụ. Chân trụ trước đó
   cũng giữ neo đã chốt tới liftoff. Không tiếp tục đẩy các điểm chân trụ khi
   không còn một chân vung đang được chỉnh; lúc đó chỉ giữ bàn chân theo neo.
5. Chốt kết quả sau IK, rồi mới sang frame tiếp theo. Nếu không có kế hoạch
   chỉnh thì không bật IK bổ sung này. Lịch tiếp xúc không đổi.

Ví dụ T=66: frame 56 bắt đầu tìm chân và có thể bắt đầu IK ngay nếu có nghiệm;
frame 56–65 liên tục cập nhật và thực hiện mục tiêu; từ frame 66 giữ chân mới
ở neo đã nhận. Chiều cao chân vung vẫn là mục tiêu mềm của pose Omni; chỉ bàn
chân khi trụ có ràng buộc XYZ cứng trong contact_tolerance.

## Phân bố độ dịch

Từ pose Omni thử, lấy tâm marker bàn chân vung p_F,t và vị trí touchdown đã
chọn p_star. Mỗi frame trước touchdown:

    d_t = (p_star.xy − p_F,t.xy) / (T − t)

Tại T−10, bước chỉnh là 1/10 khoảng cách hiện tại; T−9 là 1/9 khoảng cách còn
lại; …; T−1 là toàn bộ phần còn lại. Nếu SOCP cập nhật p_star thì tính lại từ
pose và mục tiêu mới, không cộng dồn một offset cũ vào các point đã dịch.

Đặt u_i là chiều dài dọc cây body từ hông tới point i chia cho chiều dài từ
hông tới marker bàn chân (chuẩn hóa/clamp vào [0,1]). Đây là vị trí dọc chuỗi
chân, dùng để phân bố **độ dịch**; không kéo mọi point về cùng tọa độ touchdown.

Chân vung:

    a_i = u_i²
    x_i_des.xy = x_i(q_trial).xy + a_i * d_t
    x_i_des.z  = x_i(q_trial).z
    a_hip = 0; a_foot_marker = 1

Bàn chân nhận bước dịch lớn nhất, các point phía trên dịch ít dần về hông.

Chân trụ:

    b_i = rho * 4*u_i*(1−u_i)
    x_i_des.xy = x_i(q_trial).xy + b_i * d_t
    x_i_des.z  = x_i(q_trial).z
    b_hip = 0; b_foot_marker = 0

rho mặc định 0.15, cấu hình `balance.leg_stance_shift_ratio`. Các điểm giữa chân
trụ nhận mục tiêu tối đa 15% bước chỉnh d_t; bàn chân và hông không nhận offset
này. Cùng hướng XY với bước chỉnh chân vung, không thêm mục tiêu Z.

Các hệ số a_i/b_i nhân **độ dịch mục tiêu**, không đổi loss SOCP tìm chân hoặc
trọng số Omni toàn thân. Point targets là mục tiêu mềm của IK, không trực tiếp
ghi đè hình học của các đoạn xương.

## IK đồng thời cả hai chân, giữ bàn chân trụ

Bản 10 frame hiện dùng `src/balance_bilateral_ik.py`: một bài toán SOCP có chung
biến dq của cả hai chuỗi chân. Không giải lần lượt từng chân nữa. Nhờ vậy,
collision ở mỗi chân có biến của chính chân đó để điều chỉnh, thay vì trở thành
ràng buộc hằng số vô nghiệm khi đang giải chân bên kia.

    Bước ưu tiên 1:
      min_dq_legs Σ_foot_markers ||p_marker.xy + J_marker.xy*dq_legs − p_goal.xy||²

    Bước ưu tiên 2:
      min_dq_legs Σ_i_in_swing ||x_i + J_i,legs*dq_legs − x_i_des||²
                  + w_stance Σ_i_in_stance_interior ||x_i + J_i,legs*dq_legs − x_i_des||²
                  + 0.001*||dq_legs||²

Bước 2 giữ norm sai số XY chân vung không vượt nghiệm tốt nhất bước 1 quá
0.0001 m (dung sai tối ưu số), chứ không buộc sai số với planned phải nhỏ hơn
contact_tolerance. Nếu mục tiêu không với tới, vẫn nhận pose đạt gần nhất trong
miền khả thi của bài toán tuyến tính hóa. Đây là tối ưu cục bộ qua các vòng IK,
không phải bảo đảm cực tiểu toàn cục của FK phi tuyến.

`w_stance=0.1`, cấu hình `balance.leg_stance_point_weight`. Các điểm giữa chân
trụ hoàn toàn là mục tiêu mềm; đặt 0 để bỏ phạt bám các điểm đó. Đây khác với
`leg_stance_shift_ratio=0.15`, là hệ số độ dịch mục tiêu chứ không phải hệ số
loss. Marker bàn chân trụ chỉ nằm trong ràng buộc neo, không có chi phí kéo
ngược về pose Omni tạm.

Ràng buộc bàn chân trụ vẫn cứng:

    abs(p_marker(q_n) + J_marker,legs*dq_legs − anchor_marker) <= contact_tolerance

Áp dụng cho XYZ của mọi marker, nên giữ cả vị trí và hướng footprint trong dung
sai số hiện có (mặc định 1 mm mỗi thành phần). Không nới contact_tolerance và
không thêm slack cho bàn chân. Neo không đổi qua các frame trong cùng pha trụ;
"đứng yên" ở đây là giữ neo trong dung sai số, không hứa sai số số học bằng 0.

Chân vung tiến gần XY của bước target hiện tại bằng mục tiêu mềm, không có
ràng buộc bắt khớp chính xác XY. Trust region, giới hạn khớp và
collision giữ nguyên; chúng được áp dụng trên cùng dq của hai chân. Base,
waist, tay không có trong biến và giữ chính xác theo q_trial cùng frame. Omni
thường vẫn retarget toàn thân trước lượt IK bổ sung.

Bài toán hiện giải 12 khớp chân G1 cùng lúc. Solver vẫn chỉ xử lý frame hiện tại,
không giải IK quá khứ/tương lai. VHIP, SOCP tìm chân và thời điểm T−10 không đổi.

Khi correction đầu tiên dùng chân trụ chưa có plan cũ, lấy marker của frame
robot đã chốt trước đó làm neo (nếu tiếp xúc liên tục), hoặc marker thực tại
frame hiện tại khi mới tiếp xúc. Neo giữ tới hết pha, không bị thay bằng pose
Omni thử mới ở mỗi frame. Chân đã có planned touchdown tiếp tục dùng neo planned.

Với chân không dư bậc tự do, khóa base/hông và toàn bộ marker bàn chân có thể
khiến các point giữa chân không thể dịch theo mục tiêu mềm. Rho=0.15 là độ dịch
**mong muốn**, không phải cam kết độ dịch thực tế. Ưu tiên giữ bàn chân. Nếu
không tìm được nghiệm thỏa ràng buộc cứng, giữ pose Omni hiện tại nếu thỏa neo, ghi lỗi
thực hiện rồi đi tiếp; không tự cho phép base dịch hoặc nới collision.

## Chạy thử

```bash
cd /home/dangdz/holosoma/src/holosoma_retargeting/holosoma_retargeting

python examples/robot_retarget_socp_leg10.py \
  --task-type robot_only \
  --robot g1 \
  --data-format smplh \
  --data-path demo_data/OMOMO_new \
  --task-name sub3_largebox_003 \
  --save-dir demo_results/g1/omomo_socp_leg10 \
  --resume-retargeted demo_results/g1/robot_only/omomo/sub3_largebox_003.npz \
  --retargeter.balance.max-iterations 10 \
  --retargeter.balance.leg-stance-shift-ratio 0.15 \
  --retargeter.balance.leg-stance-point-weight 0.1
```

Replay hai màu original/planned:

```bash
python viser_player.py \
  --qpos-npz demo_results/g1/omomo_socp_leg10/sub3_largebox_003.npz \
  --robot-urdf models/g1/g1_29dof.urdf \
  --no-assume-object-in-qpos --show-foot-placements --loop
```

NPZ ghi `balance_correction_dofs=both_leg_chains_only`,
`balance_ik_lead_frames=10`, `balance_stance_point_shift_ratio`,
`balance_fixed_stance_phases` và các cờ/sai số thực hiện kế hoạch có sẵn.
Không đánh dấu balance_converged khi có lỗi ràng buộc cứng/thực hiện. Sai lệch
XY với planned được lưu riêng và không tự làm IK thất bại. Đây là bản thử nghiệm,
chưa có xác nhận thực thi thành công trên toàn OMOMO hoặc robot thật.

## Snapshot trước đổi solver hai chân

`.codex/backups/before-coupled-legs-20261122-085342/`.
NPZ mới thêm `balance_leg_ik_solver=coupled_two_legs` và
`balance_stance_point_weight`. Runner vẫn là `robot_retarget_socp_leg10.py`.

## Chạy từ source người mà không cần motion robot tham chiếu

Dùng `--retargeter.balance.preview-source human`; xem công thức và lệnh chạy ở
[balance_human_preview.md](balance_human_preview.md). Script
`scripts/test_lafan_dance_human_preview.sh` chuẩn bị đoạn dance 300 frame rồi chạy
cùng flow hiện có; không cần `--resume-retargeted`.

## Chân gần planned, neo bàn chân trụ vẫn cứng

Bản hiện tại không loại pose chỉ vì chân vung còn lệch XY với planned. Bỏ hard
XY của chân vung, ưu tiên tối thiểu hóa sai lệch rồi tối ưu các point mềm; vẫn
kiểm tra hard XYZ chân trụ, hard Z của chân đang landing, collision, khớp và tốc
độ. Không mở rộng contact_tolerance và không thêm slack vào chân trụ.

Tại touchdown đã có plan, không lấy vị trí planned chưa đạt làm neo mới. Cho
phép XY landing gần planned, yêu cầu Z theo mục tiêu touchdown, rồi chốt FK thực
đã được nhận làm neo. Nếu IK chân thất bại, ưu tiên giữ pose Omni hiện tại đã thỏa neo để chuyển
frame; đánh dấu execution_failed. Chỉ dùng lại pose trước khi không tìm được
pose hiện tại nào thỏa neo. Lịch
tiếp xúc không đổi, nên trường hợp không đạt landing đúng hạn chưa được chứng
nhận là chuyển động hợp lệ/cân bằng.

- `balance_foot_targets`: planned mong muốn, dùng vẽ cyan trong Viser.
- `balance_execution_foot_targets`: mục tiêu thực hiện và neo thực đã nhận.
- `balance_soft_foot_error_xy`: sai lệch XY lớn nhất trên các marker (mét), ghi
  ở các frame chỉnh swing/landing; có thể lớn hơn contact_tolerance mà vẫn nhận.
- `balance_landing_error_xy`: khoảng cách tâm bàn chân thực so với tâm planned
  tại lần nhận landing, theo từng phase.
- `balance_landing_accepted`: phase đã nhận được landing, không đồng nghĩa đã
  đạt chính xác vị trí planned.
- `balance_plan_execution_errors`: chỉ sai số ràng buộc cứng ở mode leg_chain_10;
  `balance_plan_execution_error_scope=hard_stance_xyz_and_landing_z`.

VHIP, SOCP tìm chân, nguồn nhìn trước từ người và cửa sổ 10 frame giữ nguyên.
Không cần đổi lệnh chạy leg10 hoặc script dance. Snapshot trước thay đổi:
`.codex/backups/before-soft-swing-20261122-104317/`.

## Sửa hiện tượng đứng hình do fallback

Bản trước sao chép toàn bộ pose frame trước mỗi khi IK chân thất bại. Trên file
dance 300 frame đã kiểm tra có 128 cặp frame lặp nguyên pose, dù các pose Omni
thử vẫn thay đổi. Đây là nguyên nhân tạo các đoạn đứng hình do code fallback.

Bản hiện tại:

1. Nếu đã có neo của chân đang trụ, đưa neo vào lượt Omni tạo pose thử ngay từ
   đầu frame. Omni vẫn dùng source/mesh/objective cũ và tối ưu toàn thân để theo
   chuyển động người, nhưng phải thỏa các neo tiếp xúc đã biết.
2. Khi mới tạo neo trong frame đang sửa, nếu pose Omni chưa thỏa thì giải lại
   Omni **chỉ frame hiện tại**, từ pose đã nhận trước, với neo đó. Đây là lượt
   Omni toàn thân tạo pose thử phù hợp tiếp xúc; không mở base/thân/tay trong
   lượt IK hai chân bổ sung.
3. Nếu IK chân không thành công, giữ pose Omni hiện tại khi đã thỏa neo. Không
   tự động chép nguyên frame trước và làm mất chuyển động thân/tay.
4. Chỉ khi cả pose hiện tại và lượt Omni có neo đều không đạt mới giữ pose trước
   như phương án cuối; log ghi rõ `previous_pose_anchor_failure`. Không nới neo,
   collision, khớp hoặc chứng nhận cân bằng giả để ép chuyển động.
5. Nếu pose Omni fallback tạo được landing hợp lệ theo Z và các neo cũ, chốt
   footprint thực đó làm neo mới, ghi `balance_landing_source=omni_fallback`.
   Planned mong muốn vẫn giữ riêng; IK failure vẫn được ghi, không chuyển thành
   IK thành công. Tránh tiếp tục kéo một chân đã đặt về planned chưa đạt.

NPZ thêm `balance_stance_projection_frames`, `balance_stance_projection_failed`,
`balance_motion_fallback` và `balance_landing_source`. Các mode fallback:

- `current_anchored_omni`: dùng pose Omni của frame hiện tại, neo đã đạt.
- `projected_current_omni`: dùng pose Omni hiện tại sau khi áp neo.
- `previous_pose_anchor_failure`: bất khả thi với neo hiện tại, dùng pose trước.
- `none`: không cần fallback.

Tầng VHIP/SOCP tìm vị trí chân, thời điểm T−10 và nguồn dự đoán từ người giữ
nguyên. Chỉ thay cách tạo pose Omni có tiếp xúc và cách chọn pose khi IK bổ sung
thất bại. Snapshot trước sửa:
`.codex/backups/before-unfreeze-20261122-110310/`.
