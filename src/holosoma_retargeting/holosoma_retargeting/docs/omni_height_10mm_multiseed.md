# Bản riêng: hull 10 mm, mỗi seed một ngân sách IK

Code: `src/balance_omni_height_10mm_multiseed.py`.
Bản 10 mm cũ và các bản ngưỡng khác được giữ nguyên.

## Cơ chế

Trong lượt IK thực thi cuối tại mỗi frame, thử lần lượt các hệ số:

$$
\alpha\in\{1,0.5,0.25,0\},\qquad
q_t^{ref}=q_{t-1}+(q_t^O-q_{t-1}^O),
\qquad q_t^{seed}(\alpha)=q_{t-1}+\alpha(q_t^{ref}-q_{t-1}).
$$

Root rotation vẫn dùng nội suy trên SO(3), như bản cũ. Seed vượt giới hạn
khớp hoặc vận tốc khớp bị bỏ qua theo kiểm tra cũ.

Mỗi seed đủ điều kiện có **tối đa 10 lượt IK riêng** theo cấu hình mặc định.
Nếu seed đó thất bại, reset ngân sách và trạng thái vòng giải để thử seed
kế tiếp. Nếu seed trả về nghiệm được chấp nhận theo các kiểm tra hiện tại,
dừng tìm seed khác và chuyển sang frame kế tiếp. Bên trong một seed, solver
vẫn dùng cơ chế tìm iterate tốt nhất và dừng hội tụ hiện có; không bắt buộc
chạy đủ 10 lượt khi đã hội tụ sớm.

Tối đa 40 lượt giải trên một frame nếu cả 4 seed đều được thử và dùng hết
ngân sách. Đây là thay đổi duy nhất về cách giải. Giữ loss, SOCP tìm chân,
ngưỡng hull 10 mm, quỹ đạo phần bù, neo chân, giới hạn vật lý và chính sách
kiểm tra FK của bản 10 mm hiện tại. Không nới collision để lấy nghiệm.
Nếu tất cả seed đều thất bại, executor vẫn thử fallback cùng frame theo
cơ chế cũ; nếu không có fallback hợp lệ thì lưu prefix và báo lỗi.

Metadata mới: `balance_seed_trials` gồm frame, alpha, trạng thái và số lượt
giải của từng seed; `balance_seed_budget_mode` xác định ngân sách riêng.
Lượt Omni sơ bộ độc lập và planner không được đổi sang cơ chế mới này.

## Chạy lại hai clip từng lỗi, dùng lại Omni sơ bộ

```bash
conda activate hsretargeting
cd /home/dangdz/holosoma/src/holosoma_retargeting/holosoma_retargeting

bash scripts/test_lafan_omni_height_10mm_multiseed.sh dance1_subject3 3945 \
  --resume-retargeted demo_results/g1/lafan_omni_height_10mm/dance1_subject3_omni_height_10mm_f0_n3945/omni_original/dance1_subject3_omni_height_10mm_f0_n3945.npz

bash scripts/test_lafan_omni_height_10mm_multiseed.sh dance2_subject2 6771 \
  --resume-retargeted demo_results/g1/lafan_omni_height_10mm/dance2_subject2_omni_height_10mm_f0_n6771/omni_original/dance2_subject2_omni_height_10mm_f0_n6771.npz
```

Các lệnh dùng lại Omni sơ bộ, nhưng chạy lại planner và IK hiệu chỉnh từ đầu
clip. Không tiếp tục thẳng từ frame lỗi. Không dùng checkpoint khác motion
hoặc số frame.

Replay:

```bash
bash scripts/play_lafan_omni_height_10mm_multiseed.sh dance1_subject3 3945
bash scripts/play_lafan_omni_height_10mm_multiseed.sh dance2_subject2 6771
```

Chạy tất cả dance với pipeline đầy đủ:

```bash
bash scripts/test_all_lafan_dance_10mm_multiseed.sh
# Hoặc giới hạn mỗi motion:
bash scripts/test_all_lafan_dance_10mm_multiseed.sh --frames 2000
```

Batch vẫn lưu báo cáo lỗi, tiếp tục motion kế tiếp và không tự gửi thông báo
vào ChatGPT web. Output riêng ở `demo_results/g1/lafan_omni_height_10mm_multiseed/`.

## Kiểm chứng

Đã kiểm tra riêng từ prefix cũ đã lưu, không retarget lại toàn motion:

| Frame | Seed 1.0 | Seed 0.5 | Seed sau đó |
|---|---|---|---|
| dance1_subject3, frame 3347 | thất bại sau 10 lượt | đạt sau 9 lượt giải | không thử |
| dance2_subject2, frame 5196 | thất bại sau 10 lượt | đạt sau 10 lượt giải | không thử |

Các nghiệm thử riêng qua các kiểm tra hiện tại; frame 5196 giữ neo phải
trong dung sai FK hiện có. Kết quả này không đảm bảo mọi frame phía sau đều
thành công. Chưa chạy lại toàn bộ clip.
