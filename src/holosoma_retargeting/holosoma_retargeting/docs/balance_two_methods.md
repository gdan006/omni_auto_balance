# Hai bản dự đoán touchdown cho balance retargeting

## 1. Phạm vi và các file

Hai bản dùng chung pipeline đặt chân/IK hiện có, nhưng code dự đoán được tách:

| Bản | Module tính toán riêng | File chạy riêng |
|---|---|---|
| A: nhìn trước motion | `src/balance_lookahead.py` | `examples/robot_retarget_lookahead.py` |
| B: VHIP | `src/balance_vhip.py` | `examples/robot_retarget_vhip.py` |

Hai file chạy ép bật balance, chỉnh source (`source_mesh`) và chọn đúng phương
pháp tương ứng. Các tham số khác dùng CLI của `robot_retarget.py`.
`robot_retarget.py` cũ vẫn mặc định `constant_zmp`, không tự chuyển phương pháp.
Có thể chọn bằng `--retargeter.balance.touchdown-predictor lookahead` hoặc `vhip`.

Bản trước thay đổi này được sao lưu tại
`.codex/backups/before-two-predictors-20261116-162936/` ở gốc repository.
Thư mục này chứa ba file tích hợp trước khi thêm hai phương pháp. Không xóa hay
thay thế dữ liệu, model robot, hoặc kết quả thí nghiệm trước.

## 2. Dữ liệu và phần chung

Đầu vào gồm motion người đã scale/đổi hệ tọa độ, model robot có khối lượng,
lịch tiếp xúc và thời điểm touchdown. Quỹ đạo robot từ nominal IK hoặc file
resume chỉ là trạng thái khởi tạo; mục tiêu tương tác vẫn lấy từ người.

- Tính CoM robot: c = sum(m_i r_i(q))/sum(m_i).
- Tính vận tốc/gia tốc bằng Savitzky–Golay 5 mẫu, đa thức bậc 3.
- Vùng an toàn: convex hull chân đang tiếp xúc, lùi từng mép 5 mm.
- Điều kiện mở vòng sửa ở frame t vẫn là XCoM LIPM cục bộ:
  xi_trigger = c_xy + v_xy/sqrt(g/h).
- d_t = ||xi_trigger - project(xi_trigger, S_current_safe)||.
- Chỉ khi d_t > xcom_trigger_threshold mới mở vòng; mặc định 0.01 m.
  ZMP ở frame tương lai không tự mở vòng tại frame hiện tại.
- Khi vòng đã mở, phải đạt tất cả kiểm tra, không dừng chỉ vì XCoM hiện tại
  quay lại trong ngưỡng. Tối đa 10 vòng/frame, mỗi vòng tối đa 10 lần giải IK.

Bàn chân tương lai tham chiếu từ landmark chân người cộng offset hình học từ
landmark tương ứng của robot tới đế chân. Không coi toe là tâm đế chân.
Chân đang trụ ở đầu clip giữ điểm neo thực của robot. Giữ hướng/Z đế chân.

Sau khi có điểm dự đoán touchdown eta_hat:

1. Lấy S_next_0_safe tại touchdown gốc từ nguồn người đã ánh xạ.
2. s = project(eta_hat, S_next_0_safe).
3. Delta_p_ideal = eta_hat - s.
4. Giải min ||Delta_p - Delta_p_ideal||² với giới hạn dịch chân, tầm với,
   vận tốc vung còn lại; kiểm tra va chạm qua IK của project.
5. p_new = p_0 + Delta_p. Mỗi vòng tính từ p_0 bất biến, không cộng dồn.
6. Dùng blend bậc 5 alpha(s)=10s³-15s⁴+6s⁵ để nối tới touchdown.
7. Dịch đồng bộ XY các điểm ankle/foot/toe trong bản source tạm; giữ nguyên
   source gốc, các điểm môi trường, Z, và các điểm cơ thể khác.
8. Dựng lại mesh, adjacency, Laplacian nếu độ dịch thay đổi; cache chỉ dùng
   lại khi độ dịch giống hệt. Không thêm chi phí bám chân vung riêng.
9. IK với mục tiêu Omni, smoothness/regularization và các ràng buộc gốc.
   Khóa các marker chân trụ tại cùng điểm neo suốt pha trụ.
10. Tính lại trạng thái robot và kiểm tra touchdown, ZMP, sai số neo chân,
    vận tốc vung. Dựng thêm hai mẫu sau cửa sổ để đạo hàm không trộn mẫu
    CoM đã sửa với mẫu chưa sửa tại biên cửa sổ.

## 3. Bản A: nhìn trước quỹ đạo robot hiện có

### Công thức

Không ngoại suy bằng một ZMP cố định trong toàn bộ thời gian còn lại.
Ở mỗi vòng, lấy trực tiếp trạng thái trong cửa sổ robot hiện tại tại k_td:

    h_td = c_z[k_td] - ground_height
    eta_hat = c_xy[k_td] + v_xy[k_td] / sqrt(g/h_td)

Đây là XCoM nhìn trước của quỹ đạo hiện tại. Nó không phải lời giải capture
point chính xác cho chiều cao biến thiên và không chứng nhận khả năng phục hồi.
Sau khi chỉnh chân và IK, phải đọc lại trạng thái tương lai vì quỹ đạo đã đổi.

ZMP kiểm tra của bản A giữ mô hình LIPM cục bộ như code trước:

    u[k] = c_xy[k] - h[k]/g * a_xy[k]

Độ cao lấy theo frame, nhưng công thức vẫn bỏ qua gia tốc đứng và động lượng
góc. Đây là giới hạn có chủ ý của bản A để tách tác dụng của cách dự đoán.

### Thuật giải/flow

```text
Motion người + robot khởi tạo + lịch tiếp xúc
    → FK robot toàn clip, đạo hàm CoM
    → frame t: đo XCoM cục bộ với vùng an toàn hiện tại
    → trong ngưỡng: ghi nhận, chuyển frame
    → vượt ngưỡng: chọn touchdown tiếp theo
        → đọc c_td, v_td, h_td từ quỹ đạo robot hiện tại
        → tính eta_hat theo công thức nhìn trước
        → chiếu lên vùng chân tham chiếu, tính Delta_x/Delta_y
        → chọn vị trí khả thi → chỉnh source → dựng lại Laplacian → IK
        → tính lại CoM/XCoM/ZMP và kiểm tra
        → đạt: chuyển frame; chưa đạt: lặp trong giới hạn
    → kiểm tra toàn clip trước khi công nhận kết quả
```

### Cách chạy

Trong môi trường hsretargeting:

```bash
cd /home/dangdz/holosoma/src/holosoma_retargeting/holosoma_retargeting
python examples/robot_retarget_lookahead.py \
  --task-type robot_only --robot g1 --data-format smplh \
  --data-path demo_data/OMOMO_new --task-name sub3_largebox_003 \
  --save-dir demo_results/g1/omomo_lookahead \
  --resume-retargeted demo_results/g1/robot_only/omomo/sub3_largebox_003.npz \
  --retargeter.balance.xcom-trigger-threshold 0.01 \
  --retargeter.balance.max-iterations 10
```

## 4. Bản B: VHIP với ZMP và tần số thay đổi

### Giả thiết và đầu vào

Đất ngang; bỏ qua biến thiên động lượng góc quanh CoM. Không tối ưu lại độ
cao, vận tốc ban đầu hoặc lịch tiếp xúc. Dùng độ cao, gia tốc đứng và ZMP suy
ra từ quỹ đạo robot hiện tại; cập nhật lại chúng sau mỗi vòng IK.

    h[k] = c_z[k] - ground_height
    lambda[k] = (g + a_z[k]) / h[k]
    c_ddot_xy = lambda * (c_xy - u)
    u[k] = c_xy[k] - a_xy[k] / lambda[k]

Cần h > 0 và g+a_z > 0. Code từ chối khi vi phạm, không clamp để chạy qua.
Các mẫu quỹ đạo truyền vào được kiểm tra đầy đủ; do đó một quỹ đạo nominal
không thỏa điều kiện này có thể bị từ chối ngay khi bản VHIP được sử dụng.

### Tần số DCM và dự đoán

Không thay đơn giản omega=sqrt(g/h[k]) vào phép ngoại suy cũ. Đặt:

    omega_dot = omega² - lambda
    eta = c_xy + v_xy/omega
    eta_dot = (lambda/omega) * (eta - u)

Để xác định nghiệm Riccati, bản này dùng điều kiện biên hữu hạn:

    omega(k_td) = sqrt(lambda(k_td))

Điều này giả sử lambda được giữ hằng sau touchdown để xác định tần số cuối;
không phải chứng minh có một chuyển động dừng khả thi sau touchdown.

1. Nội suy tuyến tính lambda[k], u[k] trên [t, t_td].
2. Tích phân ngược omega_dot từ touchdown về frame hiện tại.
3. Tính eta(t) = c_xy(t) + v_xy(t)/omega(t).
4. Tích phân xuôi eta_dot với u và lambda thay đổi, lấy eta_hat(t_td).
5. Dùng eta_hat trong phép chiếu/tối ưu chân chung ở mục 2.

Code dùng solve_ivp với max_step=dt, rtol=1e-8, atol=1e-10. Không có fallback
âm thầm sang LIPM khi giải thất bại. Sai số mô hình/đạo hàm có thể bị khuếch
đại trong một khoảng dài dù đã dùng VHIP; phương pháp này không bảo đảm hết
ngoại suy lớn hoặc bảo đảm hội tụ.

### Kiểm tra sau IK

Tính lại lambda và required ZMP theo gia tốc đứng sau IK. Ở touchdown, kiểm
tra eta_td = c_xy_td + v_xy_td/sqrt(lambda_td), tương ứng điều kiện biên trên,
trong vùng an toàn của chân mới. ZMP phải ở trong vùng đỡ của các chân thực
sự đang tiếp xúc, trước và sau touchdown theo đúng lịch.

Để giữ điều kiện kích hoạt đã chốt, gate vẫn dùng XCoM LIPM cục bộ. Trong
NPZ VHIP, trường balance_xcom dùng c+v/sqrt(lambda) làm đại lượng kiểm tra ở
mỗi mẫu; chỉ tại touchdown nó trùng tần số biên của bài toán dự đoán đó. Nó
không phải toàn bộ đường cong DCM với omega(t) giải ngược. Các khoảng cách
balance_trigger_distances ghi riêng đại lượng dùng để kích hoạt.

### Thuật giải/flow

```text
Motion người + robot khởi tạo + lịch tiếp xúc
    → FK/đạo hàm robot → kiểm tra gate XCoM hiện tại
    → trong ngưỡng: theo dõi, chuyển frame
    → vượt ngưỡng: chọn touchdown tiếp theo
        → tính h, a_z, lambda, ZMP trên quỹ đạo hiện tại
        → kiểm tra điều kiện VHIP
        → giải omega ngược từ điều kiện biên touchdown
        → giải DCM xuôi với ZMP/lambda biến thiên
        → chiếu DCM touchdown, tính vị trí chân khả thi
        → chỉnh source → dựng lại mesh/Laplacian → IK
        → tính lại lambda/ZMP/DCM touchdown trên kết quả
        → kiểm tra → đạt thì chuyển frame, chưa đạt thì lặp
    → kiểm tra toàn clip, không bỏ qua lỗi do quỹ đạo ban đầu
```

### Cách chạy

```bash
cd /home/dangdz/holosoma/src/holosoma_retargeting/holosoma_retargeting
python examples/robot_retarget_vhip.py \
  --task-type robot_only --robot g1 --data-format smplh \
  --data-path demo_data/OMOMO_new --task-name sub3_largebox_003 \
  --save-dir demo_results/g1/omomo_vhip \
  --resume-retargeted demo_results/g1/robot_only/omomo/sub3_largebox_003.npz \
  --retargeter.balance.xcom-trigger-threshold 0.01 \
  --retargeter.balance.max-iterations 10
```

Cơ sở VHIP/DCM: Caron et al., Capturability-based Pattern Generation for Walking
with Variable Height: https://arxiv.org/abs/1801.07022.

## 5. So sánh và diễn giải kết quả

- A đọc trạng thái tương lai từ FK/IK; không tích phân động lực học tới touchdown.
- B dự đoán DCM bằng mô hình VHIP, có thay đổi gia tốc đứng và ZMP.
- Cả hai không thay lịch bước, không tự nới tầm với/giới hạn dịch chân, không
  thêm mục tiêu CoM độc lập hoặc bộ điều khiển phản hồi ZMP vào IK.
- Cả hai đều có thể không hội tụ. Vi phạm ZMP trước touchdown có thể không sửa
  được chỉ bằng dịch chân tương lai; không được đánh dấu thành công khi chưa đạt.
- Xem balance_touchdown_predictor và balance_model trong kết quả để xác định
  đúng phương pháp. Kết quả và file chẩn đoán của hai bản lưu ở thư mục riêng.
- Đây là hai phương pháp có kiểm thử công thức/tích hợp, chưa phải kết quả xác
  nhận toàn clip OMOMO thành công hay xác nhận lực/ma sát/torque khả thi.

Kiểm thử từ gốc repository:

```bash
PYTHONPATH=src/holosoma_retargeting python -m pytest \
  --confcutdir=src/holosoma_retargeting src/holosoma_retargeting/tests -q
```
