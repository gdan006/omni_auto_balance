# Quỹ đạo dịch chân trước lượt retarget cuối

Bản riêng, giữ các runner cũ. Mặc định không ép CoM vào tâm hull, vẫn tìm chân theo hướng tiến CoM.

## Hai bước độc lập: Omni gốc rồi mới balance

`examples/robot_retarget_smooth_legs.py` chạy hai instance retargeter độc lập:

1. **OriginalOmniStage:** cấu hình Omni người dùng truyền vào, `balance.enable=False`.
   Vòng `iterate` được giữ nguyên từ repository HEAD: cùng loss, tiêu chí dừng và cách trả
   iterate cuối; không dùng best-feasible, bù sai số hoặc nearest-feasible của balance.
   Chống va chạm 2 cm và hull 10 cm do phương pháp mới thêm vào chưa được bật.
   Nếu người dùng đã cấu hình self-collision gốc một cách tường minh thì giữ cấu hình đó.
2. Lưu checkpoint `SAVE_DIR/omni_original/TASK.npz`. Bổ sung metadata provenance/fps;
   các giá trị `qpos` và `human_joints` không bị chỉnh khi ghi provenance.
3. **SmoothLegRetargeter:** đọc checkpoint, chuẩn bị interaction mesh và mới bật các ràng buộc,
   cơ chế sửa tính khả thi, tìm chân/góc lệch và làm mượt. Bước này bắt buộc có nominal input.

Truyền `--resume-retargeted PATH` sẽ bỏ qua bước 1 và dùng trực tiếp checkpoint đã chỉ định,
vẫn kiểm tra tương thích source/rate trong loader. Vi phạm ràng buộc **mới** của checkpoint
không được kích hoạt chạy lại Omni gốc bằng cấu hình balance. Nếu bước 2 lỗi, checkpoint gốc
vẫn được giữ để replay/đối chiếu. Script full pipeline và replay giữ nguyên lệnh chạy.

Log phân biệt rõ `STAGE 1/2` và `STAGE 2/2`. Output balance ghi
`balance_nominal_stage_isolated=True` và `balance_pipeline_stages`.

## Hướng dự phòng mở rộng hull

Chạy **đủ pipeline từ motion người**, mặc định 2.000 frame đầu `dance2_subject1`:

```bash
bash scripts/test_lafan_full_angles.sh
bash scripts/play_lafan_full_angles.sh
```

Script này gọi runner `robot_retarget_smooth_legs.py` với angular fallback và sửa tính khả thi bật,
chạy lại Omni sơ bộ, touchdown, tìm chân hai chân tiếp xúc và IK làm mượt cuối.
Output riêng: `demo_results/g1/lafan_full_angles/`. Truyền tên motion/số frame khác:
`bash scripts/test_lafan_full_angles.sh dance1_subject1 3945`.
Thêm `--prepare-only` để kiểm tra nguồn và xem lệnh mà không chạy IK.

Mặc định bật `forward_center.angular_fallback` ở khâu tìm chân theo hướng CoM của pha hai chân tiếp xúc.
Khâu SOCP touchdown hai chiều có sẵn vẫn giữ nguyên. Flow tìm chân theo hướng CoM:

1. Thử theo hướng tiến CoM $e$ như trước; nếu nghiệm đạt mục tiêu thì không thử hướng lệch.
2. Khi một hướng không cho dịch chuyển cải thiện hoặc bị IK/FK từ chối, lần tiếp theo trên chân đó
thử hướng lệch, tương đối với hướng $e$ ban đầu của frame:

$$
d_\theta=\cos\theta\,e+\sin\theta\,[-e_y,e_x]^\top,\qquad
\Delta p=\alpha d_\theta,\quad\alpha\ge0.
$$

3. Với mỗi góc 15°, 30°, 45°, so diện tích hull hình học ở hai phía bằng một độ dịch thăm dò nhỏ.
Ưu tiên phía mở hull rộng hơn theo thứ tự góc tăng dần, sau đó thử các phía đối diện khi còn budget.
Độ dịch thăm dò chỉ để xếp hướng, không được chép vào output và không chạy thêm SOCP/IK.
4. Mỗi lần thử chạy SOCP vô hướng hiện có trên tia được chọn, giữ nguyên giới hạn dịch tích lũy
theo pha tiếp xúc và giới hạn reach hiện có. Khoảng tìm bị thu hẹp do một hướng lỗi không làm
thu hẹp các hướng khác. Khi loss khoảng cách phẳng, có thể đề xuất một bước nhỏ để mở rộng hull.
5. Giải IK với chân còn lại giữ neo rồi tính FK thật: CoM/hull không được xấu đi;
ưu tiên merit khoảng cách tốt hơn, nếu bằng nhau thì hull có diện tích lớn hơn.
Chống va chạm, giới hạn khớp, neo chân và kích thước hull vẫn được kiểm tra như trước.

Hai chân tiếp tục luân phiên theo thứ tự ưu tiên cũ. Tất cả hướng dùng chung
`double_support.max_attempts` (mặc định 10), không phải 10 lần cho mỗi hướng;
vì vậy không nhất thiết thử hết mọi góc ở cả hai chân. Số vòng IK cho một ứng viên vẫn theo cấu hình cũ.

Log có `angle=...`, `outside=...`, `hull_area=...`; mỗi attempt trong
`balance_com_hull_ds_events` lưu hướng, góc, hình học và kết quả FK.
`balance_com_hull_ds_search_mode` ghi rõ mode đang chạy.
Tắt riêng nhánh hướng lệch bằng `--forward-center.no-angular-fallback`.

Khâu này chạy ở bước 2, sau Omni gốc. Các cơ chế sửa tính khả thi và đổi hướng tìm chân
chỉ thuộc bước balance; chúng không thay đổi lượt OriginalOmniStage.

### Test riêng góc lệch trên 2.000 frame đã lưu

```bash
bash scripts/test_angles_2000.sh
bash scripts/play_angles_2000.sh
```

Mặc định dùng 2.000 frame đầu của `dance2_subject1`, lấy từ
`demo_results/g1/lafan_omni_original/dance2_subject1/dance2_subject1.npz`.
Runner `examples/test_saved_omni_angles.py` giữ nguyên `human_joints` đã preprocess trong
file Omni, tránh đổi mặt phẳng sàn khi cắt clip; không chạy lại nominal IK.
Đây là test riêng double-support/góc lệch: bỏ lượt touchdown và lượt làm mượt cuối.
Các ứng viên chân vẫn chạy IK/FK với các ràng buộc hiện tại; các frame baseline không sửa
được giữ làm tham chiếu, chưa được chứng nhận đạt ràng buộc mới.
Output ghi `balance_quick_test=True`, `balance_quick_test_scope` và tổng số hướng lệch
đã thử/đã nhận. Dữ liệu nằm riêng trong `demo_results/g1/angle_quick_test/`.
Cuối log in `ANGLE-QUICK: tested ... angled candidates; accepted ...`.
Chỉ chuẩn bị dữ liệu, không chạy IK: `bash scripts/test_angles_2000.sh --prepare-only`.

## Ràng buộc Omni và kích thước hull

Ở bước balance, runner làm mượt bật cơ chế self-collision có sẵn của Omni cho 36 cặp body giữa hai chân G1
(hông, đùi, cẳng chân, cổ chân, bàn chân), giữ khoảng cách tối thiểu mặc định 2 cm.
Các cặp người dùng cấu hình thêm vẫn được giữ. Giới hạn khớp, chống xuyên đất và neo chân trụ
vẫn dùng bộ giải Omni khi thử chân và làm mượt. Lượt sơ bộ dùng instance OriginalOmniStage độc lập.
Nghiệm được giữ phải đạt kiểm tra FK về collision/joint và neo chân;
cache Omni được giữ làm tham chiếu, không được chạy lại bằng các ràng buộc mới.

### Sửa tư thế về miền khả thi gần nhất

Mặc định bật `smooth_leg.feasibility_restoration` ở bước balance. Toàn bộ bước dưới đây chỉ giải IK
cho **frame hiện tại**, trong budget `n_iter` đang có (thường 10; lượt khởi tạo vẫn theo budget cũ).

1. Nửa đầu budget giải loss Omni như trước. Giữ nghiệm khả thi có loss Omni thấp nhất.
2. Nếu chưa có nghiệm khả thi, chọn $q_{best}$ trong các nghiệm đã tính của frame này:
ưu tiên độ vi phạm nhỏ nhất sau khi chuẩn hóa theo tolerance; khi bằng nhau, chọn loss Omni thấp hơn.
3. Dùng các vòng còn lại để giải SOCP gần nhất, tuyến tính hóa lại tại mỗi nghiệm:

$$
\min_{\Delta q}\ \|q_n+\Delta q-q_{best}\|_2^2
\quad\text{s.t. các ràng buộc Omni gốc được tuyến tính hóa tại }q_n.
$$

Trong pha này, bỏ biên bù tích lũy, giữ nguyên giới hạn khớp, chống xuyên, self-collision,
neo chân trụ, touchdown và chiều dài hull. Loss bám source và các phạt mượt không cạnh tranh
với mục tiêu khoảng cách tư thế trong pha sửa; chúng vẫn được tính để báo cáo loss Omni.
Hàm mục tiêu khoảng cách được nhân một hằng số dương để xử lý ổn các sửa đổi cỡ micromet;
hằng số này không đổi nghiệm tối ưu.
4. Tính FK thật và chỉ giữ nghiệm đạt các tolerance gốc. Trong các nghiệm sửa đã đạt,
chọn nghiệm gần $q_{best}$ nhất. Đây là nghiệm gần nhất cục bộ tìm được trong budget,
không phải chứng nhận cực tiểu toàn cục của miền FK phi tuyến.

Nếu lượt source lỗi solver trước khi hết budget, chuyển sớm sang pha sửa và dùng các vòng còn lại.
Không chép pose frame trước làm kết quả. Nếu chưa có nghiệm solver nào, dùng seed hiện tại
làm tham chiếu cho bài toán sửa, rồi vẫn phải giải và kiểm tra FK.
Nếu hết budget mà không có nghiệm đạt, báo rõ `nearest_feasible_repair=True`; không ghi nghiệm vi phạm là đạt.

Log thành công: `Frame ...: nearest-feasible IK accepted ...; FK constraints passed`.
Tắt pha sửa để đối chiếu bản trước bằng `--smooth-leg.no-feasibility-restoration`.

Nếu nghiệm SOCP qua các ràng buộc tuyến tính nhưng FK phi tuyến còn lệch quá $10^{-6}$,
vòng IK tiếp theo của **chính frame đó** thêm lượng bù vào phía trong biên của nhóm bị vi phạm
(xuyên đất, self-collision, giới hạn khớp hoặc chiều dài hull). Lượng bù tăng theo sai số FK,
áp dụng cho mọi frame và được khởi tạo lại từ 0 ở mỗi lượt IK. Bỏ trần cố định 1 mm/1 mrad:
trần này từng làm frame 908 kẹt với self-collision residual khoảng 0,502 mm.
Với nhóm $g$ bị vi phạm, cập nhật $m_g\leftarrow m_g+\max(10^{-5},2r_g)$;
$r_g$ là sai lệch FK của chính nhóm đó, theo mét hoặc radian tương ứng.
Với va chạm, lượng bù được lưu **riêng theo từng cặp geom** để không ép các cặp đang đạt
phải cách xa thêm. Nếu một cặp mới lọt vào vùng phát hiện sau bước IK, vòng kế tiếp
tuyến tính hóa ràng buộc mới trước, không biến toàn bộ độ xuyên của cặp mới thành biên bù.
Giá trị `distmax` mà MuJoCo trả về cho cặp ngoài vùng truy vấn không được coi là một
ràng buộc khoảng cách đã được tuyến tính hóa hữu hiệu.
Các lượng bù này chỉ dùng trong pha loss Omni; pha sửa tính khả thi ở trên không sử dụng chúng.
Ngưỡng chấp nhận FK và các giới hạn cấu hình không được nới; không thêm vòng lặp ngoài budget.
Log khi không tìm được nghiệm sẽ ghi frame, residual từng nhóm và lượng bù đã dùng;
`anchor error` không áp dụng cho lượt Omni sơ bộ nên không in `inf` như một lỗi neo chân.

Chỉ yêu cầu **chiều dài hull thực tối thiểu 10 cm**, không ép bề rộng 5 cm hay diện tích 25 cm².
Chiều dài là khoảng cách giữa hai đỉnh xa nhất của hull XY, quay theo hull:

$$
\ell(H)=\max_{i,j}\|p_i^{xy}-p_j^{xy}\|_2 \ge 0.10\ \mathrm{m}.
$$

Với cặp xa nhất $(i,j)$ và $e=(p_i-p_j)/\|p_i-p_j\|$, thêm vào bài toán Omni/SOCP:

$$
\ell_n+e^\top(J_i^{xy}-J_j^{xy})\Delta q\ge0.10.
$$

Sau mỗi nghiệm, kiểm tra lại chiều dài từ FK thật. Hull dùng các marker chân đang tiếp xúc;
chân đang vung không đóng góp, pha bay bỏ qua ràng buộc hull. Không nới hull bằng padding.
Bàn chân G1 đặt phẳng thường đã dài hơn 10 cm, nên ràng buộc này không nhất thiết buộc hai chân tách thêm.
Tham số: `--smooth-leg.minimum-support-length 0.10`.

## Flow

1. Chạy flow tìm chân hiện có trên Omni sơ bộ để thu được vị trí chân khả thi đã nhận. Flow đó có các lượt IK thử; đây chưa phải lượt retarget mượt cuối.
2. Từ vị trí chân đã nhận, chọn mục tiêu theo từng pha tiếp xúc: lấy vị trí chân của frame chỉnh thành công cuối trong pha, bỏ các frame fallback và bỏ thay đổi dưới 2 mm.
3. Lập toàn bộ **quỹ đạo bù XY** trước lượt IK cuối. Trong pha vung, giữ hình dạng quỹ đạo Omni và cộng đường bù bậc 5:

$$
p_d(t)=p_{Omni}(t)+\Delta(t),\qquad \Delta(t)=\sum_{i=0}^5 a_i s^i,\quad s=\frac{t-t_0}{T-t_0}.
$$

Chọn hệ số để khớp vị trí/vận tốc/gia tốc bù ban đầu và tại touchdown:

$$
\Delta(T)=p_{new}-p_{Omni}(T),\quad
\dot\Delta(T)=-\dot p_{Omni}(T),\quad
\ddot\Delta(T)=-\ddot p_{Omni}(T).
$$

Như vậy quỹ đạo XY mong muốn kết thúc tại vị trí mới với vận tốc/gia tốc ngang bằng 0 theo các đạo hàm tham chiếu ước lượng. Quỹ đạo Z vẫn theo source Omni để giữ hình dạng vung chân; chưa đặt điều kiện biên mới cho vận tốc Z.

Lượt đầu thường nối trong 10 frame trước touchdown; nếu chân đã được sửa ở pha trụ trước thì nối từ cuối pha trụ đó qua pha vung tiếp theo để không cắt mất độ dịch đang có. Không đợi chân chạm vị trí cũ rồi mới dịch.
4. Tạo mục tiêu cho cả chuỗi chân từ độ lệch bàn chân ở từng frame: toe/foot 1 → ankle 0,8 → knee 0,35 → hip/thigh 0,1. Dựng lại source interaction mesh rồi giải Omni IK. Đây là mục tiêu cả chân trong bài toán Omni, **không khóa toàn bộ thân trên để chạy một solver leg-only tách rời**.
5. Thêm phạt sự thay đổi của **phần chỉnh khớp chân so với Omni**, thay vì bắt vận tốc hành động gốc nhỏ đi:

$$
\delta q_t=q^{leg}_t-q^{leg,Omni}_t,
$$

$$
E_{temp}=w_v\|\delta q_t-\delta q_{t-1}\|^2
+w_a\|\delta q_t-2\delta q_{t-1}+\delta q_{t-2}\|^2.
$$

Đây là sai phân theo frame, mặc định $w_v=0.5$, $w_a=1$. Chỉ các joint scalar của hai chuỗi chân tham gia phạt này, không lấy hiệu quaternion của root.
6. Khi touchdown, bám XY mềm và kiểm tra Z/neo như trước. Chốt chân tại FK thực tế đã đạt, giữ tâm đó đến liftoff; yaw vẫn theo cơ chế hiện có. Nếu chân không tới đúng mục tiêu, lưu sai số thay vì báo đạt giả.
7. IK frame nào lỗi thì dùng Omni gốc của chính frame đó, không xóa frame đã sửa trước. Anchor được khớp lại với pose fallback để không kéo theo một neo không còn đúng. Fallback vẫn có thể gây giật/trượt; quỹ đạo mong muốn mượt không bảo đảm kết quả robot luôn mượt khi có lỗi.

## Phạm vi và giới hạn

- Chân đang trụ từ đầu clip không có pha vung trước đó để nối tới vị trí mới: không tạo đường nối mới, ghi `initial_or_flight_landing_kept_nominal` nếu có target bị bỏ qua. Giữ kết quả đã có ở vùng không được nối, không xóa các chỉnh sửa thành công chỉ vì không có cửa sổ vung.
- Landing ngay sau pha bay cũng không tạo đường nối mới theo chính sách pha bay hiện có. Các vùng không được nối giữ output của bước trước.
- Không thay lịch tiếp xúc hoặc tự thêm bước nhấc chân. Không chứng nhận giới hạn lực, mô-men hay ổn định động lực học.
- Độ lệch chân tối đa và hướng tìm vẫn do planner hiện có quy định; làm mượt không biến một mục tiêu ngoài tầm với thành khả thi.
- Lượt IK cuối chạy theo source gốc cộng đường bù đã tạo, không làm mượt trực tiếp góc khớp sau IK vì cách đó có thể làm trượt chân.
- Kết quả CoM/hull được tính lại từ FK sau lượt cuối; dữ liệu metric của planner trước smoothing không được coi là metric cuối.

## Chạy dance 1.000 frame

```bash
conda activate hsretargeting
cd /home/dangdz/holosoma/src/holosoma_retargeting/holosoma_retargeting
bash scripts/test_lafan_smooth_legs.sh dance2_subject1 1000
bash scripts/play_lafan_smooth_legs.sh dance2_subject1 1000
```

Kết quả: `demo_results/g1/lafan_smooth_legs/dance2_subject1_f0_n1000/`.

Kiểm tra lệnh không retarget: thêm `--prepare-only` sau tên motion và số frame. Đổi cửa sổ nối bằng `--smooth-leg.lead-frames 15`. Đổi trọng số phạt bằng `--smooth-leg.correction-velocity-weight` và `--smooth-leg.correction-acceleration-weight`.

Code: `src/balance_smooth_leg_trajectory.py`; runner: `examples/robot_retarget_smooth_legs.py`. Hook objective trong `interaction_mesh_retargeter.py` chỉ có hiệu lực khi truyền `leg_motion_target`, các runner cũ không truyền nên giữ hành vi mặc định.

## Output chẩn đoán

- `balance_smooth_leg_paths_xy`: đường tâm chân mong muốn theo frame.
- `balance_smooth_leg_path_records`: đoạn nối, touchdown, điểm đích, frame nguồn và hệ số quintic.
- `balance_smooth_leg_active`: chân/frame theo đường mới.
- `balance_smooth_leg_errors_xy`: sai số chân FK so với đường mong muốn.
- `balance_smooth_leg_failures`: frame lỗi và exception khi dùng fallback Omni.
- `balance_smooth_leg_tracking_ok`: không có fallback và sai số bám đường không quá tolerance mặc định 1 cm. Đây không phải chứng nhận cân bằng động.
