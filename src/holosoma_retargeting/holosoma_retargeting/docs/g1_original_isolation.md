# Tách Omni sơ bộ G1 khỏi các thay đổi R1/balance

`src/omni_g1_frozen.py` là bản sao nguyên byte của
`src/interaction_mesh_retargeter.py` tại Git commit
`bccd4d7` trong repository này. Commit đầy đủ và SHA-256 được ghi trong
`src/omni_g1_frozen.provenance.json`. Không sửa hay format snapshot này.

`G1OriginalOmniStage` kế thừa snapshot, không kế thừa solver dùng chung đã
thêm balance. Adapter chỉ bỏ các đối số API mới không dùng trong baseline;
không thay loss, solver, ràng buộc, vòng lặp, cách khởi tạo hay helper FK.
Balance bật hoặc smooth weight khác giá trị gốc 0.2 sẽ bị từ chối.

Hai đường vào đều được bảo vệ:

- Script Omni riêng gọi `examples/robot_retarget.py` với G1, robot-only,
  balance tắt: dùng `G1OriginalOmniStage`.
- Stage sơ bộ của runner hai bước gọi `OriginalOmniStage`: factory trả về
  `G1OriginalOmniStage` khi robot là G1. Các subclass R1 vẫn dùng implementation
  R1 hiện có. Stage balance G1 vẫn dùng thuật toán mới như trước.

Khởi tạo G1 vì vậy cũng giữ đúng thao tác `q_locked_list[:, -7:] =
object_poses_augmented` của snapshot, không áp dụng sửa khởi tạo từ nhánh
chung. Đây là khôi phục hành vi baseline theo yêu cầu, không đánh giá thao tác
đó là đúng về mặt mô hình robot-only.

Kiểm thử xác nhận hash snapshot, đường dispatch G1/R1, solver và iterate kế
thừa đúng bản gốc, và dữ liệu khởi tạo thật sự giữ hành vi snapshot. Chưa chạy
lại toàn bộ motion để khẳng định đầu ra giống từng số với các file lịch sử.

Các NPZ Omni/balance cũ và các file đã chuyển cho Modal được giữ nguyên.
Chúng không được đổi nhãn thành kết quả của lượt chạy snapshot mới. Khi dùng
`--resume-retargeted`, runner vẫn dùng đúng checkpoint được truyền vào,
không tự tạo lại baseline từ snapshot.
