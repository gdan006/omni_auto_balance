# Bản kiểm tra tiếp xúc và giới hạn tốc độ cập nhật

Code: `src/balance_contact_velocity.py` và `src/balance_contact_transition.py`.
Entry: `examples/robot_retarget_contact_velocity.py`.
Giữ bản `full_angles` và dữ liệu cũ để đối chiếu. Bản mới dùng bộ tìm chân SOCP
hiện có, quỹ đạo bù bậc 5 và IK giữ neo qua pha tiếp xúc; bổ sung các bước dưới đây.

## Kết quả đọc file cũ

File: `demo_results/g1/lafan_full_angles/dance2_subject1_full_angles_f0_n2000/dance2_subject1_full_angles_f0_n2000.npz`.
2.000 frame, 30 FPS. FK độc lập trùng với `balance_feet_after` đã lưu.

| Đại lượng | Bản chỉnh chân cũ | Omni sơ bộ |
|---|---:|---:|
| Vận tốc tâm bàn chân lớn nhất | 15,090 m/s | 5,765 m/s |
| Vận tốc tịnh tiến gốc lớn nhất | 6,457 m/s | 2,321 m/s |
| Vận tốc quay gốc lớn nhất | 34,241 rad/s | 12,328 rad/s |
| Vận tốc khớp lớn nhất | 35,237 rad/s | 15,517 rad/s |

- Frame **1457** ghi hai chân tiếp xúc, nhưng điểm đế thấp nhất chân phải
  cao **17,27 cm**. Ngón chân phải của source cũng cao khoảng **18,97 cm**.
- Có **322 nhãn chân tiếp xúc** trong output cũ mà mọi marker đế được cấu hình
  của chân đó đều cao hơn mặt đất 3 cm. Đây là số nhãn chân, không phải số frame riêng biệt.
- Frame **1458** chuyển từ cửa sổ chỉnh chân sang không chỉnh: bàn chân phải
  dịch hơn 50 cm trong một frame, tương đương **15,09 m/s**.
- Vượt vận tốc URDF tại các frame **1331, 1343, 1458**: gối giới hạn 20 rad/s;
  hip yaw phải giới hạn 32 rad/s. Omni sơ bộ trong clip không vượt các giới hạn này.

Nguyên nhân: lịch cũ chỉ xét dịch chuyển XY của ngón chân; `step_size=0.2`
giới hạn mỗi bước lặp IK, không giới hạn chuyển động giữa hai frame. Nhánh hết
cửa sổ chỉnh chân và fallback có thể chép pose khác cùng frame mà không kiểm tra
tốc độ từ pose vừa ghi ở frame trước.

## Flow mới

1. **Omni sơ bộ hoàn chỉnh.** Instance `OriginalOmniStage` riêng, balance tắt.
   Lưu checkpoint rồi mới chạy bước chỉnh chân. Script mới mặc định chạy lại bước này.

2. **Lọc lịch tiếp xúc dự kiến ở bước balance.** Giữ một nhãn source chỉ khi đế robot
   gần đất, ngón chân người đủ thấp và không đi lên/xuống quá nhanh:

   $$s_{f,t}=s^{\mathrm{source}}_{f,t}
   \land\big(\min_i z_{f,i}(q_t^0)\le z_g+0.03\big)
   \land\big(z^{\mathrm{human}}_{f,t}\le z_{\mathrm{floor}}+0.05\big)
   \land\big(|\Delta z^{\mathrm{human}}_{f,t}|/\Delta t\le0.4\big).$$

   Ngưỡng dùng mét và giây. $z_{\mathrm{floor}}$ lấy phân vị 1% độ cao hai ngón chân.
   Bỏ đoạn tiếp xúc chỉ dài một frame. Đây là ước lượng hình học, không phải đo lực tiếp xúc.
   Kiểm tra trên clip cũ: frame 1457 thành **[True, False]**; tổng cộng loại 405 nhãn
   do độ cao, vận tốc đứng hoặc đoạn tiếp xúc quá ngắn.
   Đây chỉ là yêu cầu đặt chân; không đủ để xác nhận chân sau chỉnh đã chạm đất.

3. **SOCP tìm chân như trước.** Dùng lịch đã lọc, tìm chân và tạo quỹ đạo bù.
   Hull dự đoán của bước chân tương lai được dùng để tìm vị trí chân. Khi đánh giá
   hull hỗ trợ hiện tại ở pha hai chân trụ, mỗi chân phải có điểm tiếp xúc thật theo FK.
   Ứng viên IK mất điểm tiếp xúc của một chân trụ sẽ bị loại.

   Với marker cầu $i$ có tâm $z_i(q)$ và bán kính $r_i$, điều kiện đưa chân $f$
   vào hull hỗ trợ hiện tại là:

   $$s^{\mathrm{actual}}_{f,t}=s^{\mathrm{requested}}_{f,t}\land
   \left[\exists i\in f:\;-\epsilon_p\le z_i(q_t)-r_i-z_g\le\epsilon_g\right].$$

   Mặc định $\epsilon_g=0.003$ m (3 mm), $\epsilon_p$ theo dung sai xuyên đất
   của bộ IK (mặc định 1 mm). Điều kiện áp dụng riêng cho từng bàn chân.
   Không cần mọi điểm đế cùng chạm đất. Bàn chân được xác nhận mới đóng góp footprint XY.

4. **IK frame hiện tại với giới hạn tốc độ.** Gọi $q_t^0$ là Omni sơ bộ,
   $e_{t-1}=q_{t-1}-q_{t-1}^0$ cho các tọa độ vô hướng. Khởi tạo từ
   $q_t^0+e_{t-1}$; quaternion được ghép bằng phép quay, không cộng từng thành phần.
   Giữ ràng buộc neo, góc khớp, collision và hull hiện có. Bổ sung:

   $$|q_{t,j}-q_{t-1,j}|\le v^{\mathrm{URDF}}_{j}\Delta t,$$
   $$|(q_{t,j}-q^0_{t,j})-e_{t-1,j}|\le v_{\mathrm{corr}}\Delta t,
   \qquad v_{\mathrm{corr}}=4\ \mathrm{rad/s}\ \text{(mặc định)},$$
   $$\|e^{\mathrm{base}}_t-e^{\mathrm{base}}_{t-1}\|_2\le0.75\Delta t,$$
   $$\|e^{\mathrm{foot}}_{f,t}-e^{\mathrm{foot}}_{f,t-1}\|_2\le0.75\Delta t.$$

   Với chân, $e^{\mathrm{foot}}_{f,t}=\bar p_f(q_t)-\bar p_f(q_t^0)$.
   Giới hạn phần bù góc quay gốc là 2 rad/s. Dùng nón SOCP trên quaternion:

   $$a=q_{\mathrm{ref}}^Tq,\qquad
   a\ge0,\quad\|q-aq_{\mathrm{ref}}\|_2\le\tan(\omega_c\Delta t/2)\,a.$$

   Nón này giữ giới hạn góc sau chuẩn hóa quaternion. Cùng bán cầu được chọn
   theo seed hiện tại. URDF đọc theo tên khớp, không dựa vào thứ tự trong file.
   Các giới hạn phần bù không phải vận tốc tuyệt đối của chân: động tác gốc vẫn
   có thể đá chân nhanh; phần chỉnh thêm bị giới hạn. Vận tốc khớp tuyệt đối
   luôn chịu giới hạn URDF.
   $v_{\mathrm{corr}}$ là một tham số chung cho tất cả khớp và motion; không có
   ngoại lệ theo tên cổ tay hoặc số frame. Mức mặc định được tăng từ 2 lên 4 rad/s.
   Giới hạn phần bù quay gốc vẫn là 2 rad/s; vị trí gốc và chân giữ các ngưỡng riêng.
   Ngưỡng tịnh tiến phần bù gốc mặc định là 0,75 m/s, áp dụng chung cho mọi motion;
   ngưỡng phần bù bàn chân cũng là 0,75 m/s. Hai ngưỡng này không phải vận tốc tuyệt đối.
   Khi đánh giá cho paper, giữ cùng cấu hình trên nhiều nhóm chuyển động và báo cáo
   độ nhạy theo $v_{\mathrm{corr}}$; giá trị 4 không tự bảo đảm khả thi cho mọi motion.

5. **Bỏ neo khi nhấc chân, giữ liên tục phần bù.** Khi chân rời trụ hoặc hết
   cửa sổ chỉnh chân, lấy phần bù XYZ từ FK của pose vừa ghi. Nối đoạn bậc 5
   đưa phần bù về 0 với vận tốc cuối bằng 0; thời lượng tự tăng nếu 10 frame
   không đủ để thỏa tốc độ. Không đưa offset về 0 ngay khi `active=False`.
   Cả mục tiêu và kết quả FK đều bị giới hạn thay đổi phần bù 0,75 m/s.
   Dịch source theo XYZ với trọng số giảm từ bàn chân lên đùi rồi mới giải IK.

6. **Tiếp đất theo kết quả thực tế.** Trong 10 frame cuối trước yêu cầu đặt chân,
   giảm dần phần bù Z; khi yêu cầu tiếp đất có hiệu lực, dùng mục tiêu Z mềm để
   đưa điểm thấp nhất của đế về mặt đất, giữ độ nghiêng bàn chân. Không ép tất cả
   marker khớp Z cứng ngay tại touchdown dự kiến. Chỉ chốt neo khi FK pose được
   chấp nhận đã có điểm tiếp xúc. Nếu chân chưa xuống kịp, tiếp tục đưa xuống
   trong giới hạn tốc độ và ghi `balance_contact_deferred`; chân đó chưa vào hull.
   Lịch source được giữ nguyên, lịch tiếp xúc thực tế được ghi riêng.

7. **FK từng ứng viên → chọn nghiệm tốt nhất → ghi pose.** Kiểm tra neo, vận tốc
   và các điều kiện của bộ IK trước khi chọn theo loss. Dung sai kiểm tra tốc độ
   tương đương $10^{-6}$ m hoặc rad trên mỗi bước, ngoài giới hạn đã đặt.
   Kiểm tra cả pose cùng frame được dùng lại hoặc fallback. Không nhảy thẳng về
   Omni khi phần bù chưa thể giảm hết trong một frame. Trong pha bay, target là
   Omni gốc; phần bù cũ vẫn phải chuyển tiếp theo giới hạn tốc độ, không tìm chân mới.
   Mặc định tối đa 10 vòng IK; nếu không có pose đạt thì lưu prefix và chẩn đoán,
   không chép pose frame trước hoặc ghi một bước nhảy vi phạm giới hạn.

8. **Viser dùng cùng quy tắc tiếp xúc.** `balance_contacts` lưu tiếp xúc thực theo FK.
   `balance_ground_contact_marker_mask` lưu các điểm làm bằng chứng chạm đất;
   `balance_support_marker_mask` chọn footprint của các chân đã được xác nhận.
   Trong nội suy, kiểm tra lại điểm đáy cầu đang hiển thị trước khi vẽ hull.
   Nếu các điểm tiếp xúc không tạo được polygon có diện tích thì không vẽ miền giả.
   Hull là footprint XY của các bàn chân đủ điều kiện, không phải phép đo lực tiếp xúc.

## Lỗi chuyển tiếp gần frame 950

Trong file cũ, chân phải giữ offset XY khoảng 31 cm đến frame 976. Sang 977,
`contact` và `active` cùng tắt, offset mục tiêu bị đưa về 0; chân dịch 23,88 cm
trong một frame (7,16 m/s), trong khi Omni chỉ dịch 3,30 cm. SOCP tại touchdown
977 ghi `already_inside`; cú giật phát sinh khi bỏ phần bù, không phải bước dịch SOCP mới.
Bản cập nhật giữ offset tại liftoff và nối lại từ FK, với giới hạn tốc độ như trên.

## Chạy thử

Đối chiếu riêng frame 545 với cùng pose đầu vào, đủ neo/collision/URDF và kiểm tra FK:

| Ngưỡng phần bù tịnh tiến gốc (m/s) | Kết quả | Loss |
|---:|---|---:|
| 0,50 | Vô nghiệm | — |
| 0,55 | Đạt, chạm trần phần bù | 0,221859 |
| 0,60 | Đạt, chạm trần phần bù | 0,207118 |
| 0,65 | Đạt, chạm trần phần bù | 0,200766 |
| 0,75 | Đạt, phần bù thực dùng 0,694694 m/s | 0,199278 |
| 1,00 | Đạt, gần như cùng nghiệm với mức 0,75 | 0,199278 |

Chọn 0,75 làm cấu hình chung vì có dự phòng cho ca đã kiểm tra và tăng lên 1,00
không cải thiện loss ở ca này. Đây là phép thử một frame, không phải bằng chứng
đã chạy thành công toàn clip hay mọi motion. Vận tốc gốc thực ở nghiệm này khoảng
0,214286 m/s, hai chân vẫn giữ neo và tiếp xúc. Không có ngoại lệ theo frame hoặc khớp.

```bash
conda activate hsretargeting
cd /home/dangdz/holosoma/src/holosoma_retargeting/holosoma_retargeting
bash scripts/test_lafan_contact_velocity.sh dance2_subject1 2000
bash scripts/play_lafan_contact_velocity.sh dance2_subject1 2000
```

Output ở `demo_results/g1/lafan_contact_velocity/dance2_subject1_contact_velocity_f0_n2000/`.
Để chỉ chuẩn bị clip và in lệnh, thêm `--prepare-only` vào script test.
Có thể thay tên motion và số frame như các script cũ.

Các tham số nằm dưới `--contact-velocity.*`, ví dụ
`--contact-velocity.foot-correction-speed 0.5`.
`balance_rate_residuals` lưu sai lệch so với ngân sách mỗi bước theo thứ tự
`balance_rate_residual_names`; số dương trên $10^{-6}$ là vi phạm.
`balance_contacts_source` và `balance_contacts_planning` giữ hai lịch để đối chiếu.
`balance_contacts` là tiếp xúc thực sau IK. `balance_handoff_active`,
`balance_execution_goals_xyz` và `balance_actual_corrections_xyz` lưu quá trình nối phần bù.
`balance_contact_transition_version=2` xác nhận file được tạo từ bản sửa này.
Nếu IK lỗi, xem `failed_rate_residuals` và `failed_ik_checks` trong file chẩn đoán.

Đã kiểm tra riêng chuyển tiếp bằng solver/FK và các kiểm thử hồi quy. Kiểm tra có
giới hạn tại frame 237 từ dữ liệu chẩn đoán cũ tìm được pose đạt giới hạn tốc độ;
chân phải chưa chạm đất nên chưa được đưa vào hull. Đây không phải chạy lại full clip.
Chưa chạy lại toàn bộ 2.000 frame bằng bản mới; cần retarget lại, không dùng
output `full_angles` làm checkpoint Omni đầu vào vì file đó đã có chỉnh chân.
