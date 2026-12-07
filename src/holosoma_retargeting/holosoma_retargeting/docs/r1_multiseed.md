# Chạy R1 với hull 10 mm và IK 10 lượt cho mỗi seed

## Trạng thái hiện tại — 30/11/2026

Đã tìm lại cấu hình chạy OMOMO ngày 25/10: `--retargeter.smooth-weight 0.8`,
điểm tracking SMPLH và chi phí ankle roll R1 `{12: 5, 18: 5}`. Hai script
R1/LAFAN hiện truyền lại smooth weight 0.8; mặc định chung G1 vẫn 0.2.
Tái kiểm tra OMOMO: `bash scripts/test_r1_sub3_largebox_legacy.sh`.
Không bảo đảm tái tạo bit-for-bit vì bộ giải dùng phiên bản hiện tại.

R1/LAFAN dùng mapping tương ứng SMPLH. Trước lượt Omni đầu tiên, dùng FK
của pose khởi tạo để đặt lại point tracking robot:
`r_i = R_i(q0)^T (source_i(0) - body_i(q0))`.
Không giải IK để hiệu chuẩn. Giữ `r_i` cố định trong local link và dùng
`p_i(q) = body_i(q) + R_i(q) r_i` cùng Jacobian đúng điểm trong loss.
Source giữ nguyên, không thêm gót hoặc dịch Z toàn bộ target; geometry và
point tiếp xúc vật lý không đổi. G1 giữ nguyên. Checkpoint truyền lại cùng
local offsets cho stage balance; không lấy offsets world từ source.

- Quan sát Omni sơ bộ: `bash scripts/test_lafan_r1_nominal_live.sh dance1_subject1 500`
- Cả pipeline: `bash scripts/test_lafan_r1_multiseed.sh dance1_subject1 500`
- Replay: `bash scripts/play_lafan_r1_multiseed.sh dance1_subject1 500`

Output mới: `demo_results/r1/lafan_robot_points_initial/` và
`demo_results/r1/lafan_robot_points_initial_live/`. Các mục bên dưới lưu lịch sử
những biến thể trước; các đoạn mô tả thêm gót/grounding không còn là flow hiện tại.

R1 baseline đã có mô hình 26 DOF, mapping LAFAN và giới hạn vận tốc URDF.
Không thể chỉ đổi `--robot g1` thành `--robot r1` trong script G1 cũ, vì:

1. Bộ tạo cặp collision trước đó chỉ cho phép G1.
2. Baseline R1 chỉ có hai điểm tham chiếu trên mỗi chân: ankle roll và toe.
   Hai điểm tạo thành đoạn thẳng, không đủ dựng hull có diện tích cho một chân.
3. Replay mặc định dùng URDF G1 và cần trỏ sang model R1 tương ứng.

Đã bổ sung adapter R1 riêng; thuật toán tìm chân và IK multiseed không đổi.

## Chạy và replay

```bash
conda activate hsretargeting
cd /home/dangdz/holosoma/src/holosoma_retargeting/holosoma_retargeting
bash scripts/test_lafan_r1_multiseed.sh dance1_subject1 3945
bash scripts/play_lafan_r1_multiseed.sh dance1_subject1 3945
```

Đổi motion và số frame ở cả hai lệnh khi test clip khác. Có thể dùng 1000
frame cho lần thử đầu. Script retarget chạy cả Omni baseline R1 và lượt
balance. Có thể thêm `--resume-retargeted <R1_checkpoint.npz>` nếu đã có
checkpoint R1 đúng motion và số frame. **Không dùng checkpoint G1 cho R1**:
R1 có 33 qpos, còn G1 hiện tại có 36 qpos.

Output riêng:
`demo_results/r1/lafan_omni_height_10mm_multiseed/<motion>_r1_10mm_multiseed_f0_n<N>/`.

## Các thay đổi kỹ thuật

- `omni_leg_collision_config` hỗ trợ tên link chân R1 tương ứng, giữ nguyên
  bất đẳng thức và dung sai collision của solver. Không tắt collision để chạy.
  Một số body R1 như ankle pitch không có collision geom riêng; solver bỏ
  qua body rỗng và dùng các geom hiện có của model.
- `src/balance_r1_multiseed.py` lấy các đỉnh thật trong dải 3 mm thấp nhất
  của mesh bàn chân, chọn bốn đỉnh trải ra theo bốn hướng XY. Dải này phục
  vụ lấy mẫu hình học, không phải ngưỡng tiếp xúc của thuật toán.
- Tạo riêng `models/r1/r1_26dof_balance.xml` và bản URDF đi kèm. Thêm bốn
  marker sphere mỗi chân, bán kính 5 mm như G1: một geom hiển thị và một
  geom tiếp xúc cho mỗi marker. Density bằng 0, không thêm khối lượng hoặc
  joint. Model baseline không bị sửa; model balance có thêm các sphere proxy.
- Lượt Omni sơ bộ dùng model và các marker baseline R1 cũ. Adapter chỉ đổi
  constants của lượt balance trên một bản sao; không ghi đè cấu hình gốc.
- Lượt balance dùng bốn marker mặt đế mỗi chân để tạo hull, kiểm tra độ cao
  và neo. Mặt dưới sphere được đặt tại điểm đế đã lấy mẫu; tâm marker cao hơn
  điểm đó 5 mm theo trục Z cục bộ của bàn chân. Kiểm tra độ cao trừ bán
  kính 5 mm giống G1, không dùng tâm cầu như điểm tiếp xúc.
- Replay được trỏ tới URDF/XML R1 balance. Metadata contact, CoM và hull
  dùng cùng tám marker được lưu khi retarget.

Các file model R1 gốc được giữ nguyên. G1 giữ các cặp collision và script
trước đó. Giới hạn vận tốc 26 khớp R1 được đọc theo tên trong URDF, không
mượn các giá trị G1.

## Kiểm tra đã thực hiện

- Load model R1 baseline và model balance: cùng 33 qpos, 32 DOF vận tốc,
  thứ tự joint qpos không đổi và tổng khối lượng không đổi.
- Từng bàn chân có hull bốn đỉnh không thẳng hàng và nhánh chân sáu khớp.
- Khởi tạo retargeter R1 thực; lấy đủ 26 giới hạn vận tốc; bài toán ràng buộc
  tốc độ cơ bản giải được bằng Clarabel.
- Kiểm tra script/CLI và hồi quy G1. Chưa chạy retarget toàn bộ motion R1.

Đây là tích hợp kỹ thuật, chưa chứng minh chất lượng motion hoặc cân bằng
động của R1. Các hệ số SOCP/IK hiện kế thừa bản multiseed, chưa được tune
riêng theo thí nghiệm R1.


## Bố trí giống G1

G1 có 5 sphere mỗi chân trong model, nhưng `FOOT_STICKING_LINKS` của hull
chọn sphere 1–4: hai gót và hai mũi. Sphere 5 không thuộc tập hull này.
Tâm bốn sphere G1 trong hệ tọa độ `ankle_roll_link`:

| Điểm G1 | X (mm) | Y (mm) | Z tâm (mm) | Bán kính (mm) |
|---|---:|---:|---:|---:|
| 1, gót | -50 | 25 | -30 | 5 |
| 2, gót | -50 | -25 | -30 | 5 |
| 3, mũi | 120 | 30 | -30 | 5 |
| 4, mũi | 120 | -30 | -30 | 5 |

R1 cũng có bốn sphere 5 mm theo thứ tự gót +Y, gót -Y, mũi +Y, mũi -Y.
XY và cao độ đế lấy từ mesh R1; không sao chép tọa độ G1. Sphere được gắn
cứng vào ankle roll, nên vị trí thế giới thay đổi theo FK khi chân quay.
Công thức độ cao áp dụng cho cả hai robot:

$$h_s(q)=\min_{i\in\mathcal F_s}\left(z_i(q)-0.005-z_g\right).$$

Ngưỡng hull hiện tại vẫn 10 mm. Chỉ khi đạt điều kiện lịch tiếp xúc và độ
cao thì toàn bộ bốn marker của chân đó tham gia hull. Neo IK vẫn dùng
quy tắc witness hiện có; không thay thuật toán hay ngân sách seed.

Model balance R1 được tạo lại khi khởi tạo retargeter. Muốn có output với
sphere mới, chạy lại retarget R1; chỉ replay file cũ không thay kết quả IK
đã lưu trước đó.

## Sửa tích hợp tiếp xúc R1 ngày 27/11/2026

Kiểm tra file dance1_subject1 tại frame 47 cho thấy đế mesh trái/phải cao
58.90 / 54.13 mm. Đây là độ cao FK thật, không phải lỗi Viser: thứ tự joint
URDF/XML trùng nhau, sai khác FK gốc bàn chân dưới 1 micromet. Frame này dùng
pose Omni chưa sửa (`reuse_nominal_anchor_valid`). Lịch source báo hai chân
tiếp xúc nhưng lọc độ cao robot sơ bộ làm lịch planning thành `[False,False]`.
Vì executor không nhận yêu cầu hạ chân, pose lơ lửng được giữ lại.

Sửa riêng adapter/runner R1, không sửa G1 và registry baseline chung:

1. Runner R1/LAFAN dùng lại hai body toe target đã có trong model, tương tự
   bản fix R1/SMPLH: `LeftToeBase -> left_toe_target`,
   `RightToeBase -> right_toe_target`. Không dùng tâm ankle roll để đại diện
   mũi chân. Mapping custom người dùng truyền rõ vẫn được giữ.
2. Lịch source là **yêu cầu tiếp xúc** cho executor R1. Chân đang cao vẫn
   nhận mục tiêu Z tiếp cận đất mềm, có giới hạn tốc độ, thay vì bị loại mất
   yêu cầu trước khi có cơ hội hạ chân.
3. Quy tắc **được tạo hull** vẫn yêu cầu đế <= 10 mm; neo vẫn phải có witness
   FK thực trong 3 mm. Không đánh dấu một chân đang ở 6 cm là đã tiếp xúc.
4. Giữ nguyên SOCP tìm chân, ngân sách mỗi seed, giới hạn khớp/tốc độ,
   collision, dung sai neo và model baseline. Không hạ toàn bộ qpos bằng một
   offset Z cố định và không sửa vị trí lưới sàn để che lỗi.

Kiểm tra offline chỉ pass thực thi 60 frame đầu từ checkpoint cũ (không
retarget lại cả clip): frame 47 có mesh đế trái/phải cách sàn khoảng
1.63 / 0.895 mm; cả hai có hull và neo, audit tốc độ và neo đạt. Kết quả này
không bảo đảm mọi đoạn của toàn clip đã được xử lý. Frame đầu vẫn giữ quy
ước nguồn Omni chưa có cờ tiếp xúc; các frame tiếp cận được hạ dần theo
quỹ đạo/rate limit, không ép pose nhảy ngay xuống đất.

Chạy lại pipeline R1 đầy đủ để cả lượt Omni dùng toe mapping vừa khôi phục:

```bash
bash scripts/test_lafan_r1_multiseed.sh dance1_subject1 3945
bash scripts/play_lafan_r1_multiseed.sh dance1_subject1 3945
```

File motion cũ không tự đổi khi cập nhật code. Phải retarget lại; replay
file cũ vẫn thể hiện các pose lơ lửng đã lưu. Ngưỡng 10 mm và source contact
là ước lượng tiếp xúc hình học/động học, không chứng nhận lực chịu tải.


## Gót source và robot trong lượt Omni sơ bộ — phiên bản hiện tại

Đã bỏ cơ chế ép/phạt độ cao gót, biến slack và sphere gót có collision của
bản trước. Stage 1 hiện dùng `R1NominalHeelPointStage` trong
`src/r1_nominal_heel.py`: thêm hai cặp landmark tương ứng trái/phải vào
interaction mesh. Không thêm hàm phạt gót riêng, không thêm ràng buộc gót
với mặt đất, không sửa các bất đẳng thức Omni hiện có.

Model sơ bộ riêng `models/r1/r1_26dof_nominal_heel_points.xml` có hai body
marker cố định `left_nominal_heel_point`, `right_nominal_heel_point`, không
có geom, khối lượng hoặc joint mới. Điểm đặt ở giữa phía sau mặt đế mesh
R1. Vì không có collision geom, nó chỉ là điểm dùng tính FK/Jacobian và
Laplacian, không làm phát sinh tiếp xúc vật lý hay một mặt sàn giả.

### Ước lượng điểm source khi dữ liệu không có heel

LAFAN không cung cấp heel joint. Code ước lượng **điểm gót ảo** từ mắt cá
$A$, mũi chân $T$ và gối $K$; không gán độ cao gót bằng 0 và không mặc định
gót ngang mặt đất. Từ các điểm này xây hệ trục bàn chân:

$$
e_1=\frac{T-A}{\|T-A\|},\qquad
 e_2=\frac{e_1\times(K-A)}{\|e_1\times(K-A)\|},\qquad
 e_3=e_1\times e_2,\qquad B=[e_1,e_2,e_3].
$$

Dùng các điểm ankle/toe/knee R1 tại cấu hình tham chiếu và điểm heel trên
mesh để tính tọa độ mẫu:

$$
v_H=(B^R)^T(H^R-A^R).
$$

Tại mỗi frame source:

$$
H_t^S=A_t^S+\frac{\|T_t^S-A_t^S\|}{\|T^R-A^R\|}B_t^S v_H.
$$

Như vậy điểm gót đi theo hướng, tư thế và tỷ lệ bàn chân source. Đây là
một giả định hình học dựa trên mẫu robot và hướng cẳng chân; không phải
đo gót thật, không chứng minh được tiếp xúc gót. Khi hướng shin và hướng
ankle–toe thẳng hàng, code dùng trục tọa độ ít song song nhất để hoàn thành
hệ trục; dữ liệu ankle/toe trùng nhau hoặc không hữu hạn bị từ chối.

Hai điểm được thêm vào source với tên `L_Heel`, `R_Heel` và ánh xạ tới hai
body robot tương ứng. Bộ giải Omni dùng cùng objective Laplacian trên mesh
mở rộng, cùng vòng lặp và cùng các ràng buộc gốc. Không có trọng số loss gót
riêng hoặc ngưỡng chiều cao gót riêng.

### Giới hạn ở stage sơ bộ

- Stage 1 tạm mở rộng source để giải IK; dữ liệu người gốc không bị ghi đè.
- Checkpoint vẫn lưu `human_joints` theo skeleton gốc, đồng thời lưu riêng
  `nominal_heel_source_points` và các tên/method để truy vết ước lượng.
- Stage 2 nhận skeleton gốc và solver balance cũ, không nhận hai landmark
  gót ảo, không thêm điểm nào vào hull hay neo của stage này.
- Checkpoint ghi `nominal_stage_name=R1NominalHeelPointStage`,
  `original_omni_stage=False` để phân biệt với baseline chưa thêm landmark.
  Thuật giải/objective Omni giữ nguyên dạng nhưng tập correspondence đã đổi.

Chạy lại cả lượt sơ bộ, không resume checkpoint cũ:

```bash
bash scripts/test_lafan_r1_multiseed.sh dance1_subject1 500
bash scripts/play_lafan_r1_multiseed.sh dance1_subject1 500
```

Các tham số cũ `--nominal-heel.height-weight`, `--nominal-heel.tolerance`
và `--nominal-heel.sphere-radius` đã được bỏ. Không còn cơ chế kéo gót về
sàn ở stage sơ bộ. Việc thêm correspondence không tự bảo đảm gót chạm sàn.

### Khởi tạo tiếp xúc khi R1 bị lơ lửng ở đầu clip

Trong bản R1, sau Omni sơ bộ và trước SOCP:

1. Kiểm tra source có chân trụ ở đầu clip. Nếu flag frame 0 trống do chưa
   có sai phân, xét flag frame 1; vẫn yêu cầu toe source thấp và vận tốc
   đứng nhỏ theo cấu hình hiện có. Không hạ clip bắt đầu bằng pha bay.
2. Nếu chưa có chân trụ robot chạm đất, tính khoảng cách nhỏ nhất từ các
   collision geom robot tới ground. Dịch riêng tọa độ root Z ở tư thế đầu:

   $$\Delta z_0=-\min_g d(g,\mathrm{ground}),\qquad
   q_{0,z}^{\mathrm{init}}=q_{0,z}^{\mathrm{Omni}}+\Delta z_0.$$

   Các góc khớp và root XY giữ nguyên. Kiểm tra lại cấu hình và ít nhất
   một chân source đang trụ có sole marker đạt điều kiện tiếp xúc 3 mm.
   Nếu không đạt thì không áp dụng phép dịch cứng này.
3. Chạy contact IK hiện có từ tư thế khởi tạo đó để đưa chân còn lại
   xuống dần và nối chuyển động. Các giới hạn tốc độ vẫn tham chiếu
   chuyển động Omni gốc. Đây là một lượt contact IK trước planner trên
   toàn clip, không phải cộng cùng một offset Z cho mọi frame.
4. SOCP nhận motion đã xử lý tiếp xúc, sau đó chạy IK cuối như trước.
   Ngưỡng hull 10 mm và neo tiếp xúc không đổi. Các bản G1 không dùng
   bước khởi tạo R1 này.

`qpos_before_balance` vẫn là Omni sơ bộ để so sánh. Reference đã xử lý
tiếp xúc lưu trong `qpos_grounded_planning_reference`; thông tin khởi tạo
lưu trong các trường `balance_initial_grounding_*`. Nếu tư thế đầu đã
chạm đất thì bỏ qua lượt khởi tạo/contact bổ sung này.
