# Bản giữ neo chân trụ qua toàn bộ pha tiếp xúc

Bản riêng: `src/balance_persistent_anchors.py`, chạy bằng
`examples/robot_retarget_persistent_anchors.py`. Giữ bản smooth-legs cũ để đối chiếu.
Không thay đổi bước Omni sơ bộ, thuật toán tìm chân SOCP, tìm góc lệch hay quỹ đạo bù bậc 5.
Thay đổi nằm ở bước IK cuối: không được thả hoặc đặt lại neo khi cửa sổ chỉnh chân kết thúc.

## Flow

1. **Omni gốc → checkpoint.** Chạy instance `OriginalOmniStage` riêng, balance tắt.
   Nếu có `--resume-retargeted` thì đọc checkpoint và bỏ qua bước này.
   Các ràng buộc thêm của bước balance không truyền ngược vào Omni sơ bộ.

2. **Tìm chân và tạo quỹ đạo.** Dùng bộ tìm chân hiện có trên checkpoint;
   kết quả là đề xuất vị trí chân và quỹ đạo bù XY trong 10 frame trước touchdown.
   Dịch các điểm chân vào source rồi mới giải IK như bản smooth-legs.
   Một đề xuất dịch chân đang có tiếp xúc không được phép ghi đè neo ở bước cuối.

3. **Quản lý neo theo lịch tiếp xúc.** Gọi $s_{f,t}$ là trạng thái tiếp xúc chân $f$.
   Khi chân vừa chạm đất, chốt tâm bàn chân bằng FK của pose thực sự được chấp nhận:

   $$a_f=\bar p_f(q_{t_{\mathrm{TD}}}),\qquad
   \bar p_f(q)=\frac{1}{N_f}\sum_{i=1}^{N_f}p_{f,i}(q).$$

   Neo $a_f$ giữ nguyên cho đến khi $s_{f,t}=0$. Chốt neo mới ở lần touchdown tiếp theo.
   Frame đầu có tiếp xúc cũng được chốt neo từ pose Omni đầu tiên.

4. **IK ở frame hiện tại.** Với chân đã có neo, dùng các ràng buộc hiện có:

   $$\left\|\bar p_f(q_n)+\bar J_f(q_n)\Delta q-a_f\right\|_\infty\leq\tau,$$

   $$\left|p^z_{f,i}(q_n)+J^z_{f,i}(q_n)\Delta q-z^{\mathrm{TD}}_{f,i}\right|\leq\tau.$$

   Không cố định tọa độ XY của từng marker vào touchdown. Giữ cửa sổ XY của Omni
   so với frame trước để cho phép quay nhẹ tại chỗ:

   $$\left\|p^{xy}_{f,i}(q_n)+J^{xy}_{f,i}(q_n)\Delta q
       -p^{xy}_{f,i}(q_{t-1})\right\|_\infty\leq\tau_{\mathrm{Omni}}.$$

   Mặc định $\tau=\tau_{\mathrm{Omni}}=0.001\,\mathrm{m}$.
   Neo được kiểm tra ở mọi frame tiếp xúc, kể cả khi không còn quỹ đạo chỉnh chân.
   Nếu pose cùng frame đã đạt neo thì dùng trực tiếp; nếu chưa đạt thì giải IK.
   Không giải lại IK cho frame quá khứ trong bước này.

5. **Kiểm tra FK rồi ghi pose.** Tính FK phi tuyến của ứng viên; sai lệch neo và
   cửa sổ marker phải không quá $1.1$ lần ngưỡng tương ứng, theo hệ số kiểm tra hiện có.
   Đây là ngưỡng theo từng tọa độ; không phải tổng khoảng cách Euclid bằng 1 mm.
   Chân có thể dao động trong dung sai nhưng sai số không được tích lũy bằng cách đặt lại neo.
   Các điều kiện này được kiểm tra **ở từng vòng IK, trước khi xếp hạng theo loss**.
   Chọn loss nhỏ nhất trong các nghiệm đã đạt toàn bộ điều kiện; không chọn nghiệm
   loss thấp vi phạm cửa sổ marker rồi mới loại ở cuối. Khi chưa có nghiệm đạt,
   tiếp tục các vòng còn lại và cơ chế sửa tính khả thi trong cùng ngân sách IK.

6. **Xử lý IK lỗi.** Chỉ dùng pose Omni hoặc pose đề xuất của **cùng frame** khi
   chúng vẫn đạt kiểm tra neo. Không dùng pose frame trước và không đặt lại neo.
   Nếu không có pose đạt, dừng và lưu phần đã chấp nhận trong
   `*_balance_failed.npz`, kèm frame lỗi và hai pose bị từ chối.
   File đó là dữ liệu chẩn đoán, không phải kết quả hoàn chỉnh.
   Trong pha bay dùng Omni gốc; sau khi tiếp đất chốt neo từ vị trí thực tế mới.

Các ràng buộc khớp, collision và chiều dài hull của bộ IK hiện tại vẫn được dùng khi giải IK.
Fallback cùng frame chỉ được xác nhận về neo, không được gắn nhãn là đã hội tụ balance.
Lịch tiếp xúc được giữ nguyên; bản này không sửa phát hiện tiếp xúc từ source.

## Chạy và replay

```bash
conda activate hsretargeting
cd /home/dangdz/holosoma/src/holosoma_retargeting/holosoma_retargeting

# 2.000 frame đầu; tự dùng checkpoint Omni full_angles tương ứng nếu đã có.
bash scripts/test_lafan_persistent_anchors.sh dance2_subject1 2000

# Replay, có so sánh với checkpoint Omni trước balance.
bash scripts/play_lafan_persistent_anchors.sh dance2_subject1 2000
```

Thay tên motion và số frame để test LAFAN khác. `--prepare-only` chỉ chuẩn bị
source clip và in lệnh, không chạy retarget. Kết quả ở
`demo_results/g1/lafan_persistent_anchors/<motion>_persistent_anchors_f0_n<count>/`.

Trong NPZ có `balance_anchor_positions`, `balance_anchor_phase_starts`,
`balance_anchor_errors_xyz`, `balance_anchor_frame_modes` và `balance_anchor_ok`
để đối chiếu neo với FK. Giữ neo không đồng nghĩa đã chứng minh cân bằng động;
khả năng đạt vị trí planned vẫn phụ thuộc nghiệm IK trong các ràng buộc.
`balance_anchor_ik_checks` ghi sai số neo và marker từng vòng. Nếu dừng, có thêm
`failed_ik_pose`, `failed_ik_checks`, `failed_foot_target`, `failed_contacts` và
`failed_hard_sides` để xác định điều kiện bị vi phạm ngay tại frame lỗi.
