# Bản riêng: Omni sơ bộ → quét touchdown → dịch chân để hull chứa CoM

## Flow

1. Retarget toàn motion bằng Omni gốc, chưa thêm balance. Có thể dùng lại file Omni đã lưu, được kiểm tra cùng source và FPS.
2. Quét các frame chuyển chân từ không tiếp xúc sang tiếp xúc. Chỉ xét nếu frame trước có chân còn lại đang trụ; landing sau pha bay không có chân trụ hiện tại thì bỏ qua.
3. Lấy CoM robot tại touchdown $c_{xy}(T)$ từ FK của motion sơ bộ/đã chỉnh trước đó. Lấy footprint chân trụ ở $T-1$ và footprint chân sắp đặt ở $T$.
4. Tạo miền lồi nhỏ nhất bao các marker đế chân chiếu XY, không nới buffer:

$$
P_T(s)=\operatorname{ConvHull}\big(F_{\mathrm{stance}}(T-1)\cup(F_{\mathrm{next}}(T)+[s_x,s_y,0]^\top)\big).
$$

Nếu $\operatorname{dist}(c_{xy}(T),P_T(0))\le1$ mm thì giữ motion đó.

5. Nếu ở ngoài, tìm độ dịch chân kế tiếp bằng SOCP tuần tự, tối đa 10 vòng:

$$
\min_s\;\operatorname{dist}(c_{xy}(T),P_T(s))^2+0.001\|s\|^2,
\qquad \|s\|\le0.30\;\mathrm m.
$$

Residual là vector từ điểm chiếu trên hull tới CoM. Khởi tạo bằng ứng viên không dịch và một ứng viên đưa tâm chân kế tiếp về phía CoM trong giới hạn dịch, chọn score tốt hơn. Cách này tránh plateau khi cạnh hull gần CoM nhất chỉ thuộc chân trụ cố định và đạo hàm theo chân mới bằng 0. Sau đó tuyến tính hóa theo $\delta s=0$, Jacobian sai phân hữu hạn; giải norm-quadratic dưới ràng buộc nón bậc hai. Đánh giá lại khoảng cách thật sau mỗi bước. Giữ nghiệm hình học tốt nhất, không giả sử bài toán tuyến tính hóa là tối ưu toàn cục.

6. Cộng độ dịch vào source với ramp 10 frame trước touchdown; dịch toe nhiều, ankle/knee ít hơn như cơ chế hiện tại. Dựng lại mesh rồi giải Omni IK cho các frame bị ảnh hưởng. Tâm chân trụ vẫn giữ neo, cho phép quay theo cửa sổ marker. Chân mới bám XY mềm, Z theo chân nominal. Khi tiếp đất thành công, neo theo chân thực tế và duy trì đến hết pha trụ; sau liftoff giảm offset về 0 trong cửa sổ ngắn trước touchdown tiếp theo.
7. Kiểm tra lại **CoM và chân FK thực tế tại touchdown**. Chỉ nhận đoạn nếu khoảng cách tới hull hai chân thực tế giảm hoặc đã đạt ngưỡng, và không làm xấu các touchdown đã nhận trước đó. Nếu chỉ cải thiện nhưng chưa vào hull thì ghi `improved_not_contained`, không báo hội tụ.
8. Nếu IK lỗi ở bất kỳ frame trong đoạn thử hoặc kiểm tra sau IK không đạt, bỏ toàn bộ đoạn thử và giữ đoạn output hiện có. Không chép pose frame trước để che lỗi; lưu nguyên nhân và frame lỗi trong metadata event.

## Khác bản trước

- Tách rõ hai pass; không dùng gate XCoM từng frame, DCM hoặc VHIP.
- Tiêu chí mới là CoM tại touchdown và hull kết hợp hai vị trí chân.
- Không có buffer 10/30 cm. **30 cm là giới hạn dịch chân**, không phải nới hull.
- Không thêm bộ giới hạn khớp/collision khác; dùng các ràng buộc Omni hiện có và neo chân.
- Không thêm giới hạn tốc độ tổng 3 m/s trong tìm chân. Giới hạn increment và ràng buộc Omni vẫn áp dụng; chưa chứng nhận khả thi vận tốc/mô-men.
- Nếu chân cũ nhấc lên tại $T$, hull kết hợp vẫn là miền hình học của cặp bước, không phải support polygon vật lý. Kiểm tra hình học CoM không chứng minh cân bằng động.
- Bộ tìm chân trước IK vẫn dùng CoM cố định của motion đang xét; kiểm tra sau IK có thể loại ứng viên. Chưa có vòng tối ưu chung toàn bộ robot và bước chân.

## Chạy sprint 1.000 frame

```bash
conda activate hsretargeting
cd /home/dangdz/holosoma/src/holosoma_retargeting/holosoma_retargeting
bash scripts/test_lafan_sprint1_subject4_1000_com_hull.sh
bash scripts/play_lafan_sprint1_subject4_1000_com_hull.sh
```

Script tái sử dụng Omni sơ bộ nếu file đã có; nếu thiếu sẽ chạy Omni trước. Kết quả mới lưu riêng ở `demo_results/g1/lafan_com_hull/sprint1_subject4_f0_n1000/`.

Kiểm tra lệnh, không chạy retarget:

```bash
bash scripts/test_lafan_sprint1_subject4_1000_com_hull.sh --prepare-only
```

Runner dùng trực tiếp cho motion khác:

```bash
python examples/robot_retarget_com_hull.py \
  --task-type robot_only --robot g1 --data-format lafan \
  --data-path demo_data/lafan --task-name dance2_subject1 \
  --save-dir demo_results/g1/lafan_com_hull/dance2_subject1
```

File code: `src/balance_com_hull.py`. Không sửa dispatcher hay runner của các phương pháp cũ.

Viser sẵn có hiển thị hai chấm CoM và so sánh chân; miền xanh của overlay cũ vẫn là hull theo tiếp xúc thực tại frame đang phát, không nhất thiết là hull cặp bước $P_T$ dùng để tìm chân trong bản này.

## Dữ liệu chẩn đoán

`balance_com_hull_events` là mảng chuỗi JSON: touchdown, chân được sửa, khoảng cách trước, độ dịch, lịch sử hình học, đoạn IK, khoảng cách sau FK và lý do nhận/loại. `balance_com_hull_rejected_touchdowns` đánh dấu event bị loại; không đồng nhất với lỗi đứng hình.

`balance_converged=True` chỉ khi mọi event được xét đều đã nằm trong hull hoặc đạt ngưỡng sau sửa. Nó không phải chứng nhận ổn định động lực học và không đánh giá các landing sau pha bay đã bỏ qua.
