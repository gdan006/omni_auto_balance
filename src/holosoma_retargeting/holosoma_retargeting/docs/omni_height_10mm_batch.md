# Hull 10 mm và batch toàn bộ dance LAFAN

Bản mới giữ flow SOCP, tạo quỹ đạo và IK của biến thể hiện tại; chỉ đặt
`maximum_clearance=0.010` m. Giữ nguyên các bản 1/5/7/20 mm.
Chân được chọn khi lịch Omni đánh dấu tiếp xúc và điểm thấp nhất của mặt
dưới đế chân cách đất không quá 10 mm. Điều kiện này dùng khi lập kế hoạch,
kiểm tra hull hiện tại, tính hull kết quả và replay. Không đổi ngưỡng neo IK.

## Chạy batch

```bash
conda activate hsretargeting
cd /home/dangdz/holosoma/src/holosoma_retargeting/holosoma_retargeting
# Mặc định chạy FULL motion, cả Omni sơ bộ và hiệu chỉnh:
bash scripts/test_all_lafan_dance_10mm.sh
# Hoặc chỉ chạy tối đa 2.000 frame đầu mỗi motion:
bash scripts/test_all_lafan_dance_10mm.sh --frames 2000
# Chỉ liệt kê, không retarget và không ghi output:
bash scripts/test_all_lafan_dance_10mm.sh --dry-run
```

Danh sách lấy từ các file gốc `danceN_subjectN.npy` trong `demo_data/lafan`;
không quét các file crop/alias đã sinh. Hiện có 8 clip. Chạy tuần tự, lỗi
một clip thì ghi lỗi và chuyển sang clip kế tiếp. Không có tự động gửi
thông báo vào ChatGPT web. Khi người dùng ngắt batch thì dừng, không tiếp tục
clip kế tiếp.

Mỗi lần chạy có thư mục riêng:
`demo_results/g1/lafan_omni_height_10mm/batch_reports/<timestamp>/`.
Trong đó `summary.md`, `summary.json` và log từng clip được cập nhật sau mỗi
motion. Trạng thái `completed` nghĩa là lệnh chạy xong và file output đủ
frame, hữu hạn, đúng ngưỡng 10 mm; không mặc định coi là cân bằng thành công.
Báo cáo lưu riêng `balance_converged`. Nếu có runtime error hoặc output
không hợp lệ, batch kết thúc với exit code 1 sau khi thử các clip còn lại.

Có thể gửi `summary.md` vào cuộc trò chuyện hoặc yêu cầu đọc báo cáo trong
workspace để phân tích lỗi. Script không chạy một nền tảng nhắn tin ngoài
và không tự gửi log tới dịch vụ nào.

## Replay

```bash
bash scripts/play_lafan_omni_height_10mm.sh dance1_subject1 3945
# Nếu chạy batch --frames 2000:
bash scripts/play_lafan_omni_height_10mm.sh dance1_subject1 2000
```

Số frame replay phải khớp lần chạy. Output motion nằm riêng trong
`demo_results/g1/lafan_omni_height_10mm/<task>/`.

## File triển khai

- `src/balance_omni_height_10mm.py`: cấu hình và retargeter 10 mm.
- `examples/robot_retarget_omni_height_10mm.py`: runner một motion.
- `scripts/test_lafan_omni_height_10mm.sh`: chạy một motion.
- `scripts/play_lafan_omni_height_10mm.sh`: replay một motion.
- `examples/batch_lafan_dance_10mm.py`: điều phối batch và báo cáo.
- `scripts/test_all_lafan_dance_10mm.sh`: launcher batch.

Đã kiểm tra batch bằng hai clip giả lập: clip đầu lỗi, clip sau vẫn chạy và
báo cáo ghi đúng hai trạng thái. Đã dry-run trên danh sách thật; chưa chạy
retarget toàn bộ các clip thay người dùng.
