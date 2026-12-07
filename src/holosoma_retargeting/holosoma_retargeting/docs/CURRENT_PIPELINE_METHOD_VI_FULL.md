# Current pipeline: Omni + Balance — luồng xử lý và công thức trong code

Ngày đối chiếu mã nguồn: **05/12/2026**. Ngôn ngữ: tiếng Việt.

Tài liệu mô tả thuật toán **retarget motion offline** đang được gọi bởi entry point G1 `robot_retarget_omni_height_10mm_multiseed.py` và các launcher tương ứng. Có phụ lục cho nhánh R1 uniform-scale và nhánh CoM inset 5 cm. Công thức được viết lại từ mã nguồn, không lấy tên lớp hoặc docstring cũ làm bằng chứng về hành vi thực thi.

**Phạm vi:** tạo motion robot từ motion người; chưa phải thuật toán điều khiển động lực học hoặc thuật toán PPO. Motion sau retarget có thể được chuyển định dạng và dùng làm reference để train tracker. Một checkpoint tracker cũ không tự mang tất cả các thay đổi mới nhất của retargeter.

## Mục lục

1. [Nhận diện phiên bản và entry point](#1-nhận-diện-phiên-bản-và-entry-point)
2. [Ký hiệu](#2-ký-hiệu)
3. [Sơ đồ tổng thể](#3-sơ-đồ-tổng-thể)
4. [Nguồn chuyển động, scale và contact schedule](#4-nguồn-chuyển-động-scale-và-contact-schedule)
5. [Nominal Omni độc lập](#5-nominal-omni-độc-lập)
6. [CoM, marker và support hull](#6-com-marker-và-support-hull)
7. [Touchdown planner hai chiều](#7-touchdown-planner-hai-chiều)
8. [Planner hai chân trụ](#8-planner-hai-chân-trụ)
9. [Đưa phần bù vào source interaction mesh](#9-đưa-phần-bù-vào-source-interaction-mesh)
10. [Quỹ đạo phần bù bậc năm](#10-quỹ-đạo-phần-bù-bậc-năm)
11. [Executor IK và chuyển tiếp tiếp xúc](#11-executor-ik-và-chuyển-tiếp-tiếp-xúc)
12. [Hàm mục tiêu IK](#12-hàm-mục-tiêu-ik)
13. [Ràng buộc cứng của IK](#13-ràng-buộc-cứng-của-ik)
14. [Multi-seed, FK và phục hồi nghiệm khả thi](#14-multi-seed-fk-và-phục-hồi-nghiệm-khả-thi)
15. [Tham số đang dùng](#15-tham-số-đang-dùng)
16. [Nhánh CoM cách biên 5 cm](#16-nhánh-com-cách-biên-5-cm)
17. [Nhánh R1 uniform-scale](#17-nhánh-r1-uniform-scale)
18. [Output, kiểm tra và giới hạn](#18-output-kiểm-tra-và-giới-hạn)
19. [Lệnh chạy và bảng nguồn](#19-lệnh-chạy-và-bảng-nguồn)

## 1. Nhận diện phiên bản và entry point

### 1.1. Nhánh chính của G1

- [Entry point](../examples/robot_retarget_omni_height_10mm_multiseed.py): `OmniHeight10mmMultiSeedRetargetingConfig`.
- [Runner hai stage](../examples/robot_retarget_smooth_legs.py): `run()`.
- [Launcher LAFAN](../scripts/test_lafan_omni_height_10mm_multiseed.sh).
- Launcher Chunwan không thêm 5 cm: `scripts/retarget_chunwan_balance_original.sh`, tính từ root repository.

Runner buộc `balance.enable=True`, `placement_optimizer="qp"`, `ik_target_mode="source_mesh"` ở stage Balance. **Tên cấu hình `qp` ở đây là khóa dispatch, không có nghĩa toàn bộ planner chỉ chạy một QP chung.** Các lớp con override `_refine_balance()` để chạy touchdown planner, double-support planner, rồi executor. Không được suy luận rằng nhánh XCoM/VHIP hoặc `balance_coupled_socp.py` đang hoạt động chỉ vì những file này cùng tồn tại.

Chuỗi kế thừa thực tế của executor:

```text
OmniHeight10mmMultiSeedRetargeter
  -> OmniHeight10mmRetargeter
  -> OmniHeightRetargeter
  -> AdaptiveContactRetargeter
  -> ContactVelocityRetargeter
  -> PersistentAnchorRetargeter
  -> SmoothLegRetargeter
  -> ForwardCenterRetargeter
  -> CoMHullDoubleSupportRetargeter
  -> CoMHullRetargeter
  -> InteractionMeshRetargeter
```

Điểm quan trọng về dispatch: `ContactVelocityRetargeter._smooth_leg_pass()` gọi **`refine_contact_transitions()`**. Vì vậy, executor đang chạy không phải nguyên xi vòng lặp cũ trong `SmoothLegRetargeter._smooth_leg_pass()` hay `PersistentAnchorRetargeter._smooth_leg_pass()`. Các hàm lập quỹ đạo/cost của những lớp đó vẫn được tái sử dụng.

### 1.2. Code hiện tại và motion đã lưu

Các output cũ mang tên `lafan_omni_height_10mm` có thể dùng ngân sách IK chung giữa các seed; output `...10mm_multiseed` dùng ngân sách riêng. Metadata trong NPZ và phiên bản source tại thời điểm tạo output mới là bằng chứng về thuật toán đã chạy.

Folder policy `src/holosoma/holosoma/current_pipeline/` là nơi chứa checkpoint tracker. Tên folder này không xác định đầy đủ phiên bản retarget đã tạo reference để train checkpoint đó. Tài liệu này mô tả **mã nguồn retarget hiện tại**, không khẳng định các checkpoint 16k/20k cũ được train lại bằng phiên bản này.

## 2. Ký hiệu

| Ký hiệu | Ý nghĩa |
|---|---|
| $t=0,\ldots,T-1$ | Frame motion offline |
| $f,\ \Delta t=1/f$ | FPS và khoảng thời gian giữa hai frame |
| $x_{t,i}\in\mathbb R^3$ | Landmark người sau tiền xử lý |
| $q_t^O$ | Pose robot nominal Omni, trước Balance |
| $q_t$ | Pose robot được nhận sau Balance |
| $q^{(k)},\Delta q$ | Pose hiện tại và bước cập nhật trong một lần IK |
| $q=[p_b,Q_b,\theta]$ | Root XYZ, quaternion `wxyz`, các khớp vô hướng |
| (c(q)) | CoM robot tính bằng FK và khối lượng model |
| $F_i(q),\rho_i$ | Tâm marker đế chân và bán kính sphere của marker |
| $b_{t,s}\in\{0,1\}$ | Yêu cầu contact của chân $s\in\{L,R\}$ |
| $a_{t,s}\in\{0,1\}$ | Contact được xác nhận hình học sau FK |
| $H,\Pi_H(c)$ | Convex hull XY và phép chiếu Euclid lên hull |
| $d_H(c)=\|c_{xy}-\Pi_H(c_{xy})\|_2$ | Khoảng cách ngoài hull; bằng 0 khi ở trong |
| $u\in\mathbb R^2$ | Phần dịch XY của bàn chân trong planner |
| $J_i$ | Jacobian vị trí marker/link đối với biến tối ưu |

G1 29 DoF có `qpos` dài 36; R1 26 DoF có `qpos` dài 33. Quaternion có 4 thành phần nhưng chỉ 3 bậc tự do vật lý. Solver cập nhật trong tọa độ `qpos` rồi chuẩn hóa quaternion; không được đồng nhất bước `qpos` với một vector vận tốc khớp thuần túy.

## 3. Sơ đồ tổng thể

```mermaid
flowchart TD
  A[Motion người: LAFAN hoặc SMPL-X FK] --> B[Đổi hệ trục, normalize mặt đất, scale]
  B --> C[Contact schedule từ dịch chuyển XY của toe]
  B --> D[Stage 1: nominal Omni độc lập, Balance tắt]
  D --> E[Lưu checkpoint nominal qO và source]
  E --> F[Stage 2: load nominal, FK CoM và marker]
  C --> G[Lọc yêu cầu contact bằng clearance nominal 10 mm]
  F --> G
  G --> H[Touchdown: tìm dịch chân XY bằng sequential SOCP]
  H --> I[IK thử và FK, chấp nhận hoặc giữ đoạn cũ]
  I --> J[Hai chân trụ: tìm theo hướng tiến, đổi chân và thử góc]
  J --> K[IK thử, FK và truyền thay đổi trong contact phase]
  K --> L[Quỹ đạo phần bù bậc năm và release liên tục]
  L --> M[Executor từng frame: soft approach hoặc hard anchor]
  M --> N[Multi-seed IK với budget riêng từng seed]
  N --> O[Chuẩn hóa quaternion, FK, kiểm tra anchor và tốc độ]
  O --> P{Có pose được nhận?}
  P -->|Có| Q[Commit frame và cập nhật contact/anchor]
  Q --> M
  P -->|Không| R[Thử nominal hoặc planner cùng frame qua kiểm tra]
  R -->|Đạt| Q
  R -->|Không đạt| S[Lưu prefix và diagnostics, báo lỗi]
  Q --> Z[Lưu NPZ đầy đủ khi hết motion]
```

Đây là pipeline **offline nhiều lượt**: có thể đọc nominal của toàn clip và tương lai của contact schedule. “IK từng frame” ở executor không có nghĩa toàn thuật toán là online/causal.

## 4. Nguồn chuyển động, scale và contact schedule

Nguồn: [robot_retarget.py](../examples/robot_retarget.py), [utils.py](../src/utils.py).

### 4.1. Tiền xử lý

Với LAFAN: loader chuyển Y-up sang Z-up, hiệu chỉnh `Spine1` theo code bằng cách trừ 0,06 ở trục Z trước tiền xử lý chung, và chọn scale từ cấu hình motion. Với SMPL-X: input cho retarget là `global_joint_positions` đã được tạo bằng FK SMPL-X; scale tính từ chiều cao robot chia chiều cao người trong input.

Tiền xử lý chung dùng toe để chọn mặt đất:

$$
z_{min}=\min_{t,s}x_{t,toe_s,z}.
$$

Nếu $z_{min}\ge 0.1$ m thì code trừ thêm chiều cao mat 0,1 m khỏi giá trị chuẩn hóa. Sau đó:

$$
\widetilde x_{t,i}=s\big(x_{t,i}-z_{norm}e_z\big).
$$

Scale là theo cấu hình/data-format thực tế; không có một hệ số duy nhất đúng cho tất cả motion. Nhánh R1 uniform có thêm bước fit một scalar và translation, xem mục 17.

### 4.2. Contact nguồn của Omni

`extract_foot_sticking_sequence_velocity()` dùng:

$$
b^O_{t,s}=\mathbf1\left[\|x_{t,toe_s,xy}-x_{t-1,toe_s,xy}\|_2\le0.01\right].
$$

**0,01 ở đây là mét mỗi frame, không phải m/s.** Ở 30 FPS, nó tương ứng ngưỡng dịch chuyển trung bình 0,30 m/s. Frame đầu được đặt không contact bằng cách tạo dịch chuyển giả lớn hơn ngưỡng.

Detector này chỉ nhìn chuyển động XY, nên một chân đứng yên trên không cũng có thể được yêu cầu contact. Nhánh hiện tại bổ sung hai tầng kiểm tra độ cao khác nhau, thay vì coi contact nguồn là lực tiếp xúc thật.

### 4.3. Lọc hull/planning 10 mm trên G1

Gọi clearance của sphere:

$$
h_{t,i}=F_{t,i,z}-\rho_i-z_g.
$$

Yêu cầu contact dùng trong stage Balance G1:

$$
b_{t,s}=b^O_{t,s}\land
\left[\min_{i\in s}h^O_{t,i}\le0.010\right].
$$

Clearance này được tính từ nominal ở lần lọc đầu. Khi xét hull/ứng viên trong planner, `_current_support_contacts()` tính lại cùng phép kiểm tra với chân hiện tại.

Đây là kiểm tra **một phía**: `<=10 mm`, không tự chặn clearance âm lớn. Không được mô tả nó thành điều kiện sphere phải ở trong dải ±10 mm. Kiểm tra contact cho anchor cuối dùng dải hai phía chặt hơn ở mục 11.

**10 mm không phải margin CoM cách biên hull.**

## 5. Nominal Omni độc lập

Runner chạy stage nominal trước, `balance.enable=False`, rồi lưu vào `omni_original/<task>.npz`. Nếu có `--resume-retargeted`, runner dùng nominal được chỉ định thay vì giải lại stage này; loader còn kiểm tra tính tương thích source, kích thước pose và FPS.

Với G1, `OriginalOmniStage.__new__()` chuyển sang [G1OriginalOmniStage](../src/g1_original_omni.py), kế thừa implementation [omni_g1_frozen.py](../src/omni_g1_frozen.py). Adapter:

- Chặn bật Balance trong nominal.
- Giữ `smooth_weight=0.2` của snapshot.
- Sửa tương thích enum MuJoCo cho ánh xạ đạo hàm khớp hinge/slide; không thay công thức mục tiêu retarget.

Nominal dùng interaction mesh, tracking Laplacian, regularization tư thế và smoothing giữa frame; có giới hạn khớp, foot sticking và non-penetration theo cấu hình của stage. Không được gán toàn bộ kiểm tra FK/best-feasible của executor mới cho implementation frozen này.

Vòng nominal thường có tối đa 50 lần lặp ở frame đầu, 10 ở frame sau, và có thể dừng sớm khi cost gần như không đổi. Những con số này là số lần giải IK nội bộ, **không liên quan 8k/16k/20k iteration train PPO**.

## 6. CoM, marker và support hull

Nguồn: [balance.py](../src/balance.py), lớp `RobotBalanceKinematics`.

CoM được MuJoCo tính cho subtree robot:

$$
c(q)=\frac{\sum_{b\in robot}m_b\,p_b^{CoM}(q)}{\sum_{b\in robot}m_b}.
$$

Không lấy pelvis thay CoM và không dùng một vật độc lập bên ngoài để cộng vào CoM robot. FK dùng `mj_forward`, lấy `subtree_com` và vị trí world của các marker đế.

Hull hình học:

$$
H=\operatorname{conv}\{F_{i,xy}:i\text{ thuộc các chân được chọn}\}.
$$

Trong planner cơ sở, `sole_polygon(points, 0.0)` dùng hull thật của các marker, **không inflate và không inset**. Nếu điểm đã trong hull, phép chiếu trả lại chính điểm đó và `outside_support=0`; nếu ở ngoài, chiếu lên đoạn biên gần nhất.

CoM ở trong 1 mm tolerance có nghĩa $d_H(c)\le0.001$ m. Đây là tolerance khoảng cách **ngoài** hull, không phải bắt CoM nằm sâu 1 mm bên trong. Hull cần tối thiểu ba điểm không thẳng hàng; contact suy biến không được biến thành vùng đỡ diện tích giả.

Hull này là hình học của marker chân theo lịch contact; khác hull của các điểm tiếp xúc đang chịu lực trong simulator khi evaluate policy.

## 7. Touchdown planner hai chiều

Nguồn: [balance_com_hull.py](../src/balance_com_hull.py).

### 7.1. Chọn event

Chọn touchdown của chân (s) tại $t\ge1$ khi:

$$
b_{t,s}=1,\quad b_{t-1,s}=0,\quad b_{t-1,1-s}=1.
$$

Nghĩa là chân mới vào contact và ở frame trước còn chân kia trụ. **Tiếp đất sau pha bay hai chân không tự thuộc nhóm event này.** Pha hai chân trụ sau đó có thể được xử lý bởi planner ở mục 8.

Hull dự kiến kết hợp chân trụ ở (t-1) và chân đáp ở (t):

$$
H_t(u)=\operatorname{conv}\left(F^{stance}_{t-1,xy}\cup(F^{landing}_{t,xy}+u)\right).
$$

Đây là tổ hợp hình học trước/sau touchdown, không chứng nhận cả hai chân chịu lực đồng thời tại (t).

### 7.2. Mục tiêu tìm dịch chân

Giữ CoM cố định trong một lượt tìm hình học:

$$
r(u)=c_{t,xy}-\Pi_{H_t(u)}(c_{t,xy}),\qquad
E(u)=\|r(u)\|_2^2+\lambda_u\|u\|_2^2.
$$

Tính Jacobian sai phân trung tâm với $\epsilon=0.001$ m:

$$
J_{:,j}=\frac{r(u+\epsilon e_j)-r(u-\epsilon e_j)}{2\epsilon}.
$$

Mỗi lần giải:

$$
\begin{aligned}
\min_{\delta\in\mathbb R^2}\quad&
\|r(u)+J\delta\|_2^2+\lambda_u\|u+\delta\|_2^2\\
\text{s.t.}\quad&\|u+\delta\|_2\le0.30,\\
&\|\delta\|_2\le r_{trust}.
\end{aligned}
$$

Đây là bài toán lồi có ràng buộc nón bậc hai, giải qua CVXPY/Clarabel. Khởi tạo trust radius 0,05 m, tối đa 10 vòng. Có seed dịch về phía CoM, bị chặn trong bán kính 0,30 m, để thoát trường hợp đạo hàm bằng 0 do cạnh gần nhất chỉ thuộc chân cố định. Seed chỉ được giữ nếu objective thật giảm.

Sau mỗi bước, **dựng lại hull thật và tính lại objective**, chỉ giữ bước tốt hơn; nếu không cải thiện thì chia đôi trust radius, sàn $10^{-5}$ m.

### 7.3. IK xác nhận kế hoạch

Planner đưa phần dịch vào source target, chạy IK trên cửa sổ trước touchdown, suốt stance và đoạn release. Đoạn thử nằm trong một transaction: thất bại không ghi đè đoạn đang có.

Sau IK, tính lại cả CoM và chân bằng FK. Chấp nhận khi khoảng cách CoM–hull thực tế cải thiện hoặc đã đạt tolerance, đồng thời không làm xấu các touchdown đã nhận trước đó quá tolerance. Vì cho phép `improved_not_contained`, **một kế hoạch được nhận không có nghĩa CoM chắc chắn đã vào hull**.

Nếu mọi ứng viên không đạt thì giữ motion hiện có và ghi lý do từ chối; planner không tự sửa lịch contact.

## 8. Planner hai chân trụ

Nguồn: [balance_com_hull_forward_center.py](../src/balance_com_hull_forward_center.py), [balance_com_hull_double_support.py](../src/balance_com_hull_double_support.py).

### 8.1. Trigger và hàm đánh giá

Quét các frame $b_{t,L}=b_{t,R}=1$, sau khi kiểm tra lại clearance của hai chân hiện tại. Đặt (C(H)) là centroid **diện tích** polygon:

$$
M(c,F)=w_o\,d_H(c)^2+w_c\|c_{xy}-C(H)\|_2^2.
$$

Hiện $w_o=10,\ w_c=0$. Do đó thuật toán đang ưu tiên containment; **không có mục tiêu kéo CoM về chính giữa hull**, dù tên lớp có chữ `Center` và code vẫn tính `center_error`.

Frame đạt khi $d_H(c)\le0.001$ m. Điều kiện center tolerance 0,02 m chỉ có hiệu lực dừng khi `center_weight>0`.

### 8.2. Hướng và chân ưu tiên

- Chọn chân sẽ rời contact sớm hơn làm chân ưu tiên, giữ chân trụ lâu hơn.
- Hướng tìm đầu tiên là hướng vận tốc CoM nominal.
- Nếu tốc độ dưới 0,01 m/s: thử displacement nhìn trước tối đa 5 frame.
- Nếu vẫn gần đứng yên: dùng hướng từ centroid hull tới CoM hiện tại.
- Nếu CoM đúng tại tâm: hướng bằng 0, không tạo hướng world-X tùy ý.

Thử luân phiên hai chân, tổng tối đa 10 attempt cho mỗi frame DS. Bán kính dịch tính từ origin của **contact phase**, không cộng lại một ngân sách mới cho mỗi frame: chân ưu tiên 0,60 m, chân còn lại thường 0,30 m. Vai trò ưu tiên có thể cập nhật phase limit khi quét các frame.

### 8.3. Tìm trên một tia

Với vector đơn vị (d), dịch chân $u=a d,\ a\ge0$. Hàm residual gồm:

$$
r(a)=\begin{bmatrix}
\sqrt{w_o}\,[c_{xy}-\Pi_{H(a)}(c_{xy})]\\
\sqrt{w_c}\,[C(H(a))-c_{xy}]
\end{bmatrix}.
$$

Lấy 9 mẫu đều trên $[0,a_{max}]$, chọn mẫu có $\|r(a)\|^2+\lambda a^2$ nhỏ nhất. Sau đó thử **một** bước tuyến tính hóa scalar:

$$
\min_\delta\ \|r(a)+j\delta\|_2^2+\lambda(a+\delta)^2,
\quad 0\le a+\delta\le a_{max},\quad |\delta|\le0.05.
$$

Subproblem scalar này là **QP lồi với ràng buộc tuyến tính**, cũng được giải bằng Clarabel; không nên gọi mọi lời giải trong pipeline là một SOCP duy nhất. Ngưỡng sai phân là 0,001 m. Bước scalar chỉ được giữ nếu objective hình học thật tốt hơn baseline.

Giới hạn advance còn lại trong disk phase có công thức:

$$
a_{max}=\max\left(0,-o^Td+\sqrt{(o^Td)^2+R^2-\|o\|^2}\right),
\quad o=\bar F_{moving,xy}-origin_{phase}.
$$

Nếu biệt thức âm, allowance bằng 0.

### 8.4. Angular fallback và hậu kiểm

Sau hướng thẳng, thử các góc ±15°, ±30°, ±45°. Ở mỗi độ lớn góc, phía làm hull rộng hơn khi probe được xếp trước; probe chỉ đánh giá hình học, chưa commit pose.

Có thể nhận bước tăng diện tích tại merit không đổi để thoát plateau. Nhánh cơ sở yêu cầu khoảng cách không xấu đi và **IK/FK thực tế cũng phải qua kiểm tra**. Nhánh 5 cm tắt đường nhận area-only này.

Ứng viên sau IK phải nằm trong phase displacement limit; distance không được xấu hơn ngoài tolerance; merit phải cải thiện hoặc diện tích tăng ở merit ngang nhau. IK thay đổi CoM, nên đánh giá sau IK là bắt buộc, không dùng mỗi CoM cố định của lượt tìm hình học.

Sau khi nhận, thay đổi được truyền trong phase và release. Nếu một frame propagation thất bại, code có thể giữ pose đã nhận trước đó hoặc quay về nominal riêng frame đó; log `previously_accepted_pose` / `original_omni`. Đây là hành vi của **planner preview**, khác fallback bị kiểm tra chặt của executor cuối.

## 9. Đưa phần bù vào source interaction mesh

Nguồn: `graded_source_offsets()`, `graded_leg_offsets()`, `graded_xyz_offsets()`, `SourceBalanceContext.target_point_offsets()`.

Pipeline sửa target landmark cho lượt IK, không chỉ kéo bàn chân sau khi đã retarget xong:

$$
x'_{t,i}=x_{t,i}+w_i\Delta p_{t,s}.
$$

Ở pass DS/executor, trọng số theo tên landmark:

| Landmark | Trọng số phần bù |
|---|---:|
| Toe hoặc foot | 1,0 |
| Ankle chân đang di chuyển | 0,8 |
| Ankle chân còn lại | 1,0 |
| Knee hoặc `LeftLeg`/`RightLeg` | 0,35 |
| Hip/thigh/upleg | 0,10 mặc định |
| Torso, tay và điểm khác | 0 |

`graded_xyz_offsets()` dùng cùng ý tưởng cho phần bù Z. Khi cả hai chân là soft, biến `moving_side` được chọn theo chân soft đầu tiên trong code; không phải một bài toán tối ưu trọng số riêng từng chân.

Pass touchdown ban đầu dùng `graded_source_offsets()`: toe 1; ankle/foot 0,8; knee 0,35; hip 0, cùng phần bù nội bộ chân trụ theo `leg_stance_shift_ratio`. `hold_planted_source_offsets()` dịch toe và ankle như nhau ở chân neo để không tự thêm yaw target.

Sau khi sửa điểm, code **dựng lại interaction mesh, tetrahedra và adjacency**, rồi tính target Laplacian. Vì adjacency có thể đổi, đây không nhất thiết là phép cộng một residual tuyến tính cố định vào mesh cũ.

Với adjacency hiện tại:

$$
\ell_i(v)=v_i-\sum_{j\in\mathcal N_i}w_{ij}v_j,
\qquad w_{ij}=1/|\mathcal N_i|.
$$

Uniform weights là mặc định trong `calculate_laplacian_matrix()`. Các điểm ground/object theo context góp vào quan hệ không gian nhưng không có Jacobian chuyển động robot.

Việc thân/tay nhận offset 0 **không khóa góc thân/tay**: IK toàn thân vẫn có thể thay chúng để đạt mục tiêu và ràng buộc.

## 10. Quỹ đạo phần bù bậc năm

Nguồn: [balance_smooth_leg_trajectory.py](../src/balance_smooth_leg_trajectory.py), `plan_leg_paths()`.

Lấy tâm marker mỗi chân nominal $p^O_s(t)$, tâm của motion planner $p^P_s(t)$. Chọn các phase có thay đổi được nhận, bỏ frame fallback; shift phải ít nhất 0,002 m. Với mỗi phase, code dùng ứng viên phù hợp cuối cùng để chọn goal.

Không tạo phần bù touchdown cho phase bắt đầu ở frame 0 hoặc đáp ngay sau một frame không có chân nào trụ; log `initial_or_flight_landing_kept_nominal`. Executor vẫn có thể tiếp cận mặt đất theo contact request.

Quỹ đạo đích:

$$
p^*_s(t)=p^O_s(t)+\delta_s(t),\qquad
\delta_s(t)=\sum_{k=0}^5c_k\tau^k,\quad\tau=(t-t_0)/D.
$$

Giải sáu điều kiện biên vị trí/vận tốc/gia tốc. Với giá trị đầu $p_0,v_0,a_0$, cuối $p_1,v_1,a_1$ của **phần bù**:

$$
c_0=p_0,\quad c_1=Dv_0,\quad c_2=\tfrac12D^2a_0,
$$

$$
\begin{bmatrix}1&1&1\\3&4&5\\6&12&20\end{bmatrix}
\begin{bmatrix}c_3\\c_4\\c_5\end{bmatrix}
=
\begin{bmatrix}
p_1-c_0-c_1-c_2\\Dv_1-c_1-2c_2\\D^2a_1-2c_2
\end{bmatrix}.
$$

Code dùng vận tốc/gia tốc phần bù ở touchdown bằng âm vận tốc/gia tốc nominal để **tổng quỹ đạo chân** có tốc độ/gia tốc XY bằng 0 khi chạm. Không phải lúc nào phần bù cũng có đạo hàm biên bằng 0.

Trong phase trụ, target tâm chân giữ ở goal cố định. Cửa sổ chuẩn bị mặc định 10 frame, nhưng có thể dài hơn khi nối tiếp một correction đã có. Bậc năm làm mượt target Cartesian; **không bảo đảm góc khớp đầu ra có jerk nhỏ**.

## 11. Executor IK và chuyển tiếp tiếp xúc

Nguồn thực thi: [balance_contact_transition.py](../src/balance_contact_transition.py), `refine_contact_transitions()`.

### 11.1. Contact request khác contact thật theo FK

Một marker là ground witness khi:

$$
-\epsilon_{pen}\le h_i(q)\le\epsilon_{touch},
\quad\epsilon_{pen}=0.001\text{ m},\quad\epsilon_{touch}=0.003\text{ m}.
$$

Một chân được xác nhận khi có ít nhất một witness:

$$
a_{t,s}=b_{t,s}\land\bigvee_{i\in s}\mathbf1[-0.001\le h_i(q_t)\le0.003].
$$

Đây vẫn là **xác nhận hình học bằng FK**, chưa có lực pháp tuyến và chưa chứng minh bàn chân chịu tải.

| Trạng thái chân | Executor xử lý |
|---|---|
| Có contact request, chưa có ground witness | Soft approach, chưa neo cứng |
| Đã có witness sau pose được nhận | Lưu anchor cho phase |
| Request còn và anchor tồn tại | Hard constraint tâm chân XY + ground witness |
| Request tắt | Bỏ anchor, release correction liên tục |

Anchor không được dựng chỉ từ footprint tương lai. Ở bản adaptive hiện tại, `_execution_stance_xy_only=True`: giữ tâm XY tuyệt đối trong phase, nhưng không khóa mọi marker XY/yaw và không khóa toàn bộ hướng bàn chân.

### 11.2. Mục tiêu hạ chân và giới hạn thay đổi mục tiêu

Khi chân được yêu cầu trụ nhưng chưa neo, phần bù Z mong muốn đưa sphere thấp nhất về plane, giữ độ nghiêng nominal:

$$
\delta_{s,z}^{desired}=-\min_{i\in s}(F^O_{t,i,z}-\rho_i-z_g).
$$

Đây là **soft target XYZ**. Executor không ép một bước nhảy Z ngay tại contact flag.

Giới hạn thay đổi request correction:

$$
\delta_t=\delta_{t-1}+\operatorname{clipNorm}
(\delta^{desired}_t-\delta_{t-1},\ v_{corr}\Delta t),
\quad v_{corr}=0.75\text{ m/s}.
$$

### 11.3. Release sau nhấc chân

Khi request tắt, tạo `CorrectionRelease` từ correction XYZ đã thực sự đạt ở frame trước về 0, dùng polynomial bậc năm. Khởi tạo số frame:

$$
N\ge\max\left(N_{lead},\left\lceil\frac{1.875\|\delta\|f}{v_{corr}}\right\rceil,2\right).
$$

Hệ số 1,875 là mức đỉnh đạo hàm của quintic rest-to-rest chuẩn. Code còn kiểm tra vận tốc trên 101 mẫu và tăng thời gian ×1,4 nếu cần, tối đa 24 lần; không chỉ dựa vào công thức khởi tạo.

### 11.4. Tái sử dụng và fallback

Frame đầu giữ nominal hoặc initial pose riêng nếu adapter cung cấp. Frame sau chỉ reuse nominal khi không còn soft goal và nominal qua kiểm tra anchor/rate hiện hành. Nếu IK thất bại, thử nominal cùng frame rồi planner cùng frame, mỗi pose phải qua `violation()`; nếu vẫn không đạt thì báo lỗi và lưu prefix.

Không tự lặp frame trước để lấp chỗ trống và không mặc định coi mọi fallback là một motion hoàn chỉnh.

## 12. Hàm mục tiêu IK

Nguồn: [interaction_mesh_retargeter.py](../src/interaction_mesh_retargeter.py), `solve_single_iteration()`; [balance_adaptive_contact.py](../src/balance_adaptive_contact.py).

### 12.1. Tuyến tính hóa FK và Laplacian

$$
F_i(q^{(k)}+\Delta q)\approx F_i(q^{(k)})+J_i\Delta q.
$$

Gọi (v(q)) là các điểm robot và ground/object của mesh, (L) là Laplacian với adjacency của context, 

$$
\ell_0=\operatorname{vec}(Lv(q^{(k)})),\qquad
J_L=(L\otimes I_3)J_V.
$$

Biến `lap_var` thỏa:

$$
\ell=\ell_0+J_L\Delta q.
$$

### 12.2. Tổng mục tiêu thông thường

Đặt $q^+=q^{(k)}+\Delta q$, $q_{prev}=q_{t-1}$. Ở G1 nhánh chính:

$$
E=E_{lap}+E_{pose}+E_{smooth}+E_{nominal}
+E_{foot,soft}+E_{leg,corr}+E_{adaptive,corr}.
$$

**Laplacian:**

$$
E_{lap}=\|W_L^{1/2}(\ell-\ell^{target})\|_2^2,
\quad W_L=10I\text{ trong constructor hiện tại}.
$$

**Regularization tư thế:**

$$
E_{pose}=(q^+)^T\operatorname{diag}(Q)q^+.
$$

`Q` khởi tạo bằng 0, chỉ các index trong `MANUAL_COST` được gán giá trị. Không có penalty 0,001 đồng đều cho mọi khớp dù biểu thức khởi tạo có `zeros * 1e-3`.

**Smoothing giữa frame:**

$$
E_{smooth}=w_s\|q^+-q_{prev}\|_2^2,\quad w_s=0.2\text{ ở G1 mặc định}.
$$

**Nominal tracking tùy chọn:**

$$
E_{nominal}=w_n\|q^+_{\mathcal I}-q^{nominal}_{t,\mathcal I}\|_2^2.
$$

Term này chỉ có khi runner cung cấp `q_a_nominal`, trọng số dương và tập `track_nominal_indices` không rỗng. `q_nominal_list` này không mặc nhiên chính là checkpoint $q^O$. Original task dùng trọng số init; augmentation có thể decay theo $\exp(-t/\tau)$.

**Soft foot tracking:**

$$
E_{foot,soft}=w_f\sum_{i\in soft}
\|F_i(q^{(k)})+J_i\Delta q-G_{t,i}\|_2^2,
\quad w_f=300\text{ trong launcher hiện tại}.
$$

XY và Z được thêm theo mask tương ứng. Với executor hiện tại, soft chân có cả XY và Z. Target là mềm: không có hard constraint bắt mọi chân swing đạt đúng footprint.

### 12.3. Làm mượt phần bù góc chân

Đặt $e_t=\theta_{leg,t}-\theta^O_{leg,t}$:

$$
E_{leg,corr}=0.5\|e_t-e_{t-1}\|_2^2
+1.0\|e_t-2e_{t-1}+e_{t-2}\|_2^2.
$$

Đây là penalty trên sai phân **phần bù**, giữ động tác nominal ở mức tương đối. Code không chia hai term này cho $\Delta t^2$ hoặc $\Delta t^4$, nên không được trình bày chúng như vận tốc/gia tốc vật lý đã chuẩn hóa theo giây. Đổi FPS có thể đổi tác dụng tương đối của trọng số.

### 12.4. Penalty correction toàn thân của adaptive executor

Reference mang correction cũ sang bước chuyển động nominal mới:

$$
q_t^{ref}=q_{t-1}+(q_t^O-q_{t-1}^O)
$$

cho tọa độ Euclid. Root rotation dùng:

$$
R_t^{ref}=R_{t-1}(R^O_{t-1})^{-1}R_t^O.
$$

Chọn quaternion cùng bán cầu với pose trước. Các term:

$$
E_{adaptive,corr}=
0.5\left\|\frac{\theta^+-\theta^{ref}}{4\Delta t}\right\|_2^2
+1.0\left\|\frac{p_b^+-p_b^{ref}}{0.75\Delta t}\right\|_2^2
+0.5\left\|\frac{Q_b^+-Q_b^{ref}}{2\Delta t/2}\right\|_2^2.
$$

Term quaternion là khoảng cách trong 4 tọa độ quaternion ở bán cầu đã chọn, với scale góc nhỏ; không phải loss geodesic chính xác trên SO(3).

**Các tốc độ 4 rad/s, 0,75 m/s, 2 rad/s ở term này là thang chuẩn hóa penalty mềm.** Adaptive override không còn áp hard correction box hoặc hard quaternion cone của lớp `ContactVelocityRetargeter` cũ. Riêng hard giới hạn tốc độ khớp URDF vẫn còn.

## 13. Ràng buộc cứng của IK

### 13.1. Giới hạn khớp và trust region

$$
q_{lb}\le q^+\le q_{ub},\qquad\|\Delta q\|_2\le0.2.
$$

Giới hạn được lấy từ model rồi áp `MANUAL_LB`, `MANUAL_UB` nếu cấu hình có. Norm trust region trộn root mét, quaternion và khớp radian theo tọa độ `qpos`, không phải một bán kính vật lý đồng nhất.

### 13.2. Non-penetration và self-collision

Với signed distance $\phi$ và Jacobian khoảng cách $J_\phi$:

$$
\phi+J_\phi\Delta q\ge-\epsilon_{pen}
$$

cho non-penetration; với self-collision:

$$
\phi_{self}+J_{self}\Delta q\ge\epsilon_{self}.
$$

Runner Balance tự bật các cặp body chân trái–chân phải, kết hợp 6 segment mỗi bên; tolerance self-collision mặc định 0,02 m. Các cặp người dùng cấu hình trước đó được giữ. Điều này không tương đương kiểm tra mọi cặp mesh trên toàn thân.

**Ngoại lệ quan trọng của nhánh OmniHeight:** ràng buộc non-penetration tuyến tính vẫn có trong solve, nhưng `_configuration_kinematic_violation()` loại residual `non_penetration` khỏi bước từ chối FK bổ sung. Do đó không thể khẳng định mọi pose cuối đều qua hậu kiểm penetration phi tuyến 1 mm. Joint bounds và self-collision vẫn được kiểm tra theo đường best-feasible; ground witness của chân neo vẫn có kiểm tra riêng.

### 13.3. Anchor chân trụ

Ở executor adaptive:

$$
\left|\overline F_{s,xy}^{lin}-A_{s,xy}\right|\le0.001
$$

theo từng tọa độ. $A_s$ được đo từ FK khi contact được xác nhận và giữ trong phase. Không khóa yaw marker-by-marker ở nhánh chính này.

Một marker witness đã chọn của chân neo còn phải thỏa tuyến tính:

$$
z_g+\rho_i-0.001\le F^{lin}_{i,z}
\le z_g+\rho_i+0.9\times0.003.
$$

Mức 0,9 ở cận trên tạo khoảng đệm tuyến tính; kiểm tra FK dùng tolerance 3 mm gốc.

### 13.4. Giới hạn tốc độ khớp thực

Đọc velocity limit từ URDF **theo tên khớp**, rồi:

$$
|\theta^+_j-\theta_{t-1,j}|\le\dot\theta^{URDF}_{max,j}\Delta t.
$$

Đây là hard constraint ở executor cuối, không phải bảo đảm được áp lên mọi frame nominal hoặc mọi IK preview của planner. Khi frame đầu được giữ nguyên, executor không có bước trước đó để kiểm tra tốc độ.

### 13.5. Giới hạn bước đi XYZ của marker

Đặt:

$$
D_{t,i}=\|F^O_{t,i}-F^O_{t-1,i}\|_2+0.75\Delta t.
$$

Trong solve:

$$
\|F_i^{lin}-F_i(q_{t-1})\|_2\le0.98D_{t,i}.
$$

FK hậu kiểm dùng $D_{t,i}$ chưa nhân 0,98. Đây là giới hạn **độ dịch XYZ thực giữa hai frame**, dựa trên độ dịch nominal cộng allowance; không phải đặt mọi chân dưới tốc độ tuyệt đối 0,75 m/s.

### 13.6. Những ràng buộc không hoạt động ở nhánh chính

- Không hard constraint CoM cách biên 5 cm trong IK cuối.
- Không biến quyết định CoM độc lập: `BalanceTarget.com` phải là `None`; truyền CoM target sẽ báo lỗi.
- Không hard constraint ZMP/XCoM, friction cone, torque, động lực học toàn thân hay giới hạn jerk/acceleration khớp.
- Không hard minimum support hull length 10 cm: lớp Adaptive thay `minimum_support_length` thành 0, dù `SmoothLegConfig` cơ sở ghi mặc định 0,10 m.
- Không hard yaw lock cho mọi marker chân trụ trong executor adaptive.

## 14. Multi-seed, FK và phục hồi nghiệm khả thi

Nguồn: [balance_omni_height_10mm_multiseed.py](../src/balance_omni_height_10mm_multiseed.py), `InteractionMeshRetargeter.iterate()`.

### 14.1. Seed theo độ lớn bước nominal

Thử tuần tự:

$$
\alpha\in\{1,0.5,0.25,0\},\qquad
q^{seed}=q_{t-1}+\alpha(q_t^{ref}-q_{t-1}).
$$

Root rotation dùng nội suy SO(3):

$$
R^{seed}=R_{t-1}\exp\left(\alpha\log(R_{t-1}^{-1}R_t^{ref})\right).
$$

Seed nào ngoài giới hạn góc hoặc vượt bước tốc độ URDF thì bỏ, chưa gọi solve. Mỗi seed hợp lệ được **ngân sách tối đa 10 lần solve riêng**. Dừng thử seed khi một seed trả về pose được nhận; không tìm nghiệm tốt nhất trên tất cả 4 seed. Tối đa 40 solve cho một lượt executor nếu cả bốn seed được thử hết; chưa tính planner preview trước đó.

Ở bản 10 mm chưa multiseed, adaptive executor dùng budget chung giữa seed; không nhầm hai hành vi.

### 14.2. Chọn iterate sau chuẩn hóa và FK

Mỗi solve cập nhật `qpos`, chuẩn hóa quaternion `wxyz`, rồi chạy FK. Trong cùng seed, lưu best feasible iterate theo objective; nếu đang restoration thì theo khoảng cách tới repair reference. Chỉ `OPTIMAL`/`OPTIMAL_INACCURATE` từ Clarabel chưa đủ để commit pose.

Các kiểm tra gồm anchor, joint/self-collision theo đường đang bật, callback ground/rate. Anchor chấp nhận FK ở $1.1\times0.001=0.0011$ m; callback tốc độ cho phép residual số học cỡ $10^{-6}$ trước khi coi vi phạm. Đây là dung sai, không phải nới góc/tốc độ tùy ý.

### 14.3. Bù lỗi tuyến tính hóa

Nếu FK phát hiện vi phạm ở constraint đã được linearize, vòng cùng frame có thể tích lũy margin:

$$
m_{next}=m+\max(10^{-5},2\,residual).
$$

Margin được đưa vào lần linearization tiếp theo; acceptance vẫn theo giới hạn gốc. Với contact mới ngoài query range ở lần trước, code chờ linearize contact mới thay vì coi toàn bộ lỗi là sai số Taylor.

### 14.4. Nearest-feasible restoration

Mặc định bật feasibility restoration. Với budget 10, nếu sau 5 solve source-tracking chưa có pose feasible, các lượt còn lại đổi mục tiêu thành:

$$
\min\ 10^6\|q^+-q^{repair}\|_2^2
$$

với **cùng các ràng buộc đang có**. Cũng có thể chuyển sớm khi solve lỗi. Reference sửa là iterate ít vi phạm nhất đã thấy; margin tích lũy được reset. Hệ số $10^6=1000^2$ làm các sửa rất nhỏ vẫn nổi trên absolute tolerance của solver.

Đây là chuyển mục tiêu từ fidelity sang proximity để tìm pose khả thi; không chứng minh giữ style/chuyển động gốc tốt. Cost được log vẫn là Omni objective, không nhất thiết là objective restoration vừa tối ưu.

### 14.5. Không có nghiệm

Thử fallback nominal rồi planner qua kiểm tra executor hiện hành. Nếu không pose nào đạt: `BalanceRefinementError`, lưu prefix hợp lệ cùng frame lỗi, các pose thử, target, contact và residual. Không nên đem file `*_balance_failed.npz` đi train như một motion full.

## 15. Tham số đang dùng

Bảng áp dụng launcher G1 10 mm multiseed hiện tại; CLI có thể override. Đọc effective constructor/override, không chỉ dataclass cha.

| Nhóm | Tham số | Giá trị |
|---|---|---:|
| Thời gian | Balance FPS | 30 Hz |
| Source contact | Dịch XY toe/frame | ≤0,01 m/frame |
| Hull | Clearance chân được chọn | ≤0,010 m |
| Anchor | Witness FK | −0,001 đến +0,003 m |
| Touchdown planner | Max shift | 0,30 m |
| Touchdown planner | Trust radius / FD step | 0,05 / 0,001 m |
| Touchdown planner | Max iterations | 10 |
| Hull | Containment tolerance | 0,001 m |
| DS | Max alternating attempts | 10 |
| DS | Preferred / other phase radius | 0,60 / 0,30 m |
| DS | Outside / center / shift weight | 10 / 0 / 0,001 |
| DS | Angular fallback | ±15°, ±30°, ±45° |
| Source | Thigh weight | 0,10 |
| Quỹ đạo | Lead frames / minimum shift | 10 / 0,002 m |
| IK | Soft foot weight | 300, launcher override từ default 1000 |
| IK | Step trust radius | 0,2 trong tọa độ qpos |
| IK | Smooth weight G1 | 0,2 |
| IK | Budget | 10 solve/seed, 4 seed |
| IK | Contact tolerance / FK factor | 0,001 m / 1,1 |
| IK | Self-collision tolerance | 0,02 m mặc định |
| IK | Minimum hull length hiệu lực | 0; bị Adaptive tắt |
| Temporal | Correction difference weights | 0,5 / 1,0 |
| Adaptive | Joint/base/angular penalty weights | 0,5 / 1,0 / 0,5 |
| Adaptive | Penalty scales | 4 rad/s; 0,75 m/s; 2 rad/s |
| Adaptive | Marker velocity allowance | 0,75 m/s cộng bước nominal |
| Release | Correction speed | 0,75 m/s |

`BalanceConfig` còn có `support_margin=0.005`, XCoM padding, VHIP, reach và swing-speed của nhánh khác. Không được lấy các default đó gán thành hard constraint đang hoạt động của CoM-hull pipeline này. Metadata cơ sở đặt support margin/padding bằng 0 cho flow hình học hiện tại.

## 16. Nhánh CoM cách biên 5 cm

Nguồn: [balance_com_inset.py](../src/balance_com_inset.py), [entry point](../examples/robot_retarget_com_inset.py). Đây là **biến thể opt-in**, không phải nhánh chính không ép 5 cm.

Chỉ áp dụng ở planner **double support**. Cho polygon CCW với cạnh $a_i\to b_i$, normal hướng ra ngoài $n_i$ chuẩn hóa:

$$
g_i=n_i^T(c_{xy}-a_i)+m,\qquad m=0.05\text{ m}.
$$

Điều kiện kế hoạch:

$$
g_i\le0\quad\forall i.
$$

Nghĩa là CoM trong hull và cách mọi biên ít nhất 5 cm. Trong tìm một tia, hull di chuyển cùng bàn chân; code lấy mẫu 33 điểm và tuyến tính hóa residual theo advance để tìm plan thỏa các halfspace với tolerance $10^{-6}$ m, sau đó kiểm tra lại hình học thật. Không nhận area-only fallback để vượt điều kiện margin.

Mục tiêu kế hoạch dùng excess $\max(0,0.05-\text{signed margin})$. CoM thay đổi sau IK nên plan khả thi chưa đảm bảo motion cuối đạt 5 cm.

**IK cuối không có ràng buộc 5 cm.** Code ghi rõ `balance_com_inset_enforced_in_final_ik=False`, tính margin sau IK và report `balance_com_inset_failed_frames`, không từ chối pose cuối chỉ vì margin này. Một chân trụ/pha bay không nhận ràng buộc 5 cm mới; vẫn đi qua các điều kiện cũ tương ứng của pipeline.

## 17. Nhánh R1 uniform-scale

Nguồn: [robot_retarget_r1_uniform_balance.py](../examples/robot_retarget_r1_uniform_balance.py), [robot_retarget_r1_nominal_live.py](../examples/robot_retarget_r1_nominal_live.py), [balance_r1_multiseed.py](../src/balance_r1_multiseed.py).

### 17.1. Fit toàn skeleton bằng một scalar

Giữ pose robot đầu đã hạ/fit của nominal-live, lấy điểm source $x_i$ và điểm robot FK $y_i$ ở frame đầu. Fit:

$$
\min_{s>0,t}\sum_i\|sx_i+t-y_i\|_2^2.
$$

Nghiệm code:

$$
s=\frac{\sum_i(x_i-\bar x)^T(y_i-\bar y)}{\sum_i\|x_i-\bar x\|_2^2},
\qquad t=\bar y-s\bar x.
$$

Nếu scalar không dương thì báo lỗi. Áp cùng (s,t) cho **mọi joint và mọi frame**:

$$
x'_{t,i}=s x_{t,i}+t.
$$

Không fit rotation, không scale riêng từng xương, không dùng per-point offset của biến thể R1 cũ. Một scalar + translation chỉ khớp tốt nhất theo least squares: **không bảo đảm mọi point frame đầu trùng tuyệt đối** khi tỉ lệ cơ thể khác nhau.

Displacement thỏa $x'_{t,i}-x'_{0,i}=s(x_{t,i}-x_{0,i})$: giữ dạng quỹ đạo tương đối dưới phép scale, không giữ nguyên biên độ mét ban đầu. Góc hình học của source được giữ bởi uniform scale, nhưng góc khớp robot sau IK không được bảo đảm giống nhau.

Stage Balance đọc lại (s,t) đã lưu và assert source trùng source nominal với tolerance $10^{-10}$. Headless nominal vẫn giữ heel objective weight 10 và launcher R1 dùng smooth weight 0,8; **đây không phải nominal G1 frozen thuần túy**.

### 17.2. Khác biệt mục tiêu và khởi tạo nominal R1

`LiveNominalR1` cung cấp `_current_cartesian_point_targets()`. Vì thế, ở **nominal R1 uniform**, solver dùng point tracking Cartesian thay term Laplacian trong objective:

$$
E_{point}=10\sum_i\|P_i(q^{(k)})+J_i\Delta q-x'_{t,i}\|_2^2.
$$

Vẫn có các term và constraint dùng chung tương ứng. Khi source foot đang trụ, thêm soft heel-height term:

$$
E_{heel}=10\sum_{s:b_{t,s}=1}
\left(P^{heel}_{s,z}(q^{(k)})+J^{heel}_{s,z}\Delta q-z_g\right)^2.
$$

Khởi tạo trước khi fit uniform scale có ba thao tác: hạ root Z tới chân thấp nhất; chạy nominal frame đầu; fit thêm landmark rồi level ankle và hạ gót. `fit_initial_source_pose()` tối ưu root translation và hinge joints, giữ root rotation của seed, bằng nonlinear least squares có residual:

$$
r_{init}=\begin{bmatrix}
P(q)-x_0\\
0.005(v-v_{seed})\\
20\min(0,\phi_{foot-ground}(q))
\end{bmatrix}.
$$

Giới hạn hinge trong phép fit lấy từ model. `ground_initial_heels()` fit ankle pitch/roll trong bounds để đưa thành phần ngang của hàng Z ma trận rotation bàn chân về 0, rồi dịch root Z theo heel thấp nhất. Sau các bước này mới lấy điểm FK để fit scalar/translation ở mục 17.1. “Giữ pose đầu” nghĩa là không thay pose đã chuẩn bị này để buộc mọi point trùng tuyệt đối bằng scale; không có nghĩa đầu vào chưa từng qua bước fit/grounding.

Stage Balance R1 dùng `R1MultiSeedRetargeter`, không mang hook point-target/heel-cost của `LiveNominalR1`; objective stage Balance quay về Laplacian + foot/temporal/adaptive terms đã trình bày. Vì vậy không nên viết rằng nominal và final Balance R1 có cùng objective point tracking.

### 17.3. Sole marker và contact request của R1

Adapter lấy đỉnh thật ở đáy mesh bàn chân, chọn bốn góc không thẳng hàng, thêm sphere bán kính 5 mm không thêm joint và không thêm khối lượng. Tâm sphere đặt cao hơn đáy theo bán kính để mặt dưới nằm trên mesh đáy.

R1 giữ **contact request nguồn** để chân nominal đang lơ lửng vẫn được soft approach xuống đất. Hull hiện tại vẫn qua ngưỡng 10 mm, anchor vẫn cần witness 3 mm. Đây là khác biệt có chủ ý so với bước lọc request nominal G1 ở mục 4.3.

Phần planner và executor còn lại kế thừa nhánh 10 mm multiseed. Uniform scale và hard joint limits không tự loại bỏ tư thế vặn góc hoặc nhảy nhánh IK.

## 18. Output, kiểm tra và giới hạn

### 18.1. Các trường NPZ cần đọc

| Trường | Nội dung |
|---|---|
| `qpos`, `fps` | Motion cuối và FPS; replay theo model đúng robot |
| `qpos_before_balance` | Nominal dùng làm baseline |
| `balance_feet_before`, `balance_feet_after` | FK marker trước/sau |
| `balance_foot_targets` | Target executor cuối; không luôn là raw SOCP proposal |
| `balance_contacts_source` | Schedule nguồn Omni |
| `balance_contacts_planning` | Schedule đã chọn cho planning |
| `balance_contacts` | Contact FK được xác nhận ở output cuối |
| `balance_hull_contacts` | Mask dùng báo cáo hull theo policy Omni + height |
| `balance_com` | CoM FK sau Balance |
| `balance_com_hull_events`, `...ds_events` | Event planner, attempt, accept/reject và lý do |
| `balance_smooth_leg_paths_xy`, `...active` | Quỹ đạo XY dự định và mask sửa |
| `balance_anchor_positions`, `...errors_xyz` | Anchor phase và sai lệch FK |
| `balance_contact_deferred` | Có request nhưng chưa xác nhận contact |
| `balance_handoff_active` | Đang release correction |
| `balance_rate_residuals`, `...names` | Residual giới hạn tốc độ/góc/witness; đọc kèm tên |
| `balance_seed_trials` | Frame, alpha, trạng thái và số solve mỗi seed |
| `balance_converged` | Flag tổng hợp kiểm tra; không phải chứng nhận động lực học |
| `source_uniform_scale`, `...translation` | Fit global source của R1 |

Một số lớp override metadata lớp cha. Ví dụ sau executor, `balance_contacts` là contact FK, còn `balance_hull_contacts` được OmniHeight ghi lại theo source schedule + clearance. Vì vậy không tráo hai mask này khi vẽ hoặc đánh giá.

`balance_smooth_leg_tracking_ok` là flag báo cáo lỗi bám target và fallback; không phải mọi false đều làm save bị chặn. File lưu thành công cũng có thể `balance_converged=False` hoặc có planner event `improved_not_contained`.

### 18.2. Ý nghĩa đúng của “Balance”

Phương pháp điều chỉnh hình học vị trí đặt chân và thực thi kinematic IK có continuity/rate/contact checks. Nó **không giải inverse dynamics toàn thân** và không chứng nhận motion robot thật khả thi.

Nhánh chính hiện không dùng XCoM/DCM/VHIP để quyết định placement, dù repository có các implementation đó. Không có friction-cone/force optimization; không giới hạn torque hoặc công suất motor trong bài toán retarget. Các số torque/power/slip ở evaluator chỉ xuất hiện sau khi policy chạy mô phỏng.

CoM ở trong hull là điều kiện hình học có ích nhưng không đủ cho chuyển động động; CoM ngoài hull không tự đồng nghĩa ngã. Ở flip/pha bay, giả định quasi-static càng hạn chế.

### 18.3. Vì sao còn tư thế khớp bất thường

- Hard bounds chỉ kiểm tra mỗi tọa độ khớp; trong range vẫn có thể vặn hông/vai rất lớn.
- Uniform scale không giải được chênh lệch tỉ lệ xương/mobility giữa người và robot.
- Soft target có thể bị hy sinh để đạt anchor, collision và velocity limits.
- Quintic Cartesian target không bảo đảm liên tục nhánh nghiệm IK hoặc jerk khớp nhỏ.
- Penalty temporal là mềm; chưa có hard bound acceleration/jerk.
- Restoration ưu tiên gần pose sửa khả thi, có thể giảm fidelity.
- Contact schedule dựa toe XY có thể không khớp tiếp xúc thật; clearance/witness chỉ là xác nhận hình học.
- Planner propagation có fallback cục bộ; executor cuối phải kiểm tra lại, nhưng chất lượng style vẫn cần đánh giá riêng.

### 18.4. Liên hệ train và evaluate tracker

Luồng sử dụng tiếp theo:

```text
Retarget NPZ qpos -> chuyển sang training motion với FK/velocity/joint names
                 -> train tracker theo reference đó -> export policy ONNX
                 -> inference MuJoCo hoặc evaluate nhiều seed
```

Giữ cả motion source/provenance, nominal và motion sau Balance để đối chiếu. Retarget chạy ở 30 Hz không đồng nghĩa reference train/evaluate luôn 30 Hz: file dance dùng trong bộ evaluate hiện có 6.574 frame, 50 Hz, 131,46 s. Phải kiểm tra file sau conversion/resampling.

`scripts/evaluate_dance1_subject1_quality.sh` là lớp đo tracker, không tham gia tối ưu retarget. Reset của bộ đánh giá hiện tại theo tracking termination đã lưu, không biến flag `balance_converged` thành nhãn ngã. Số iteration train PPO 8k/16k/20k khác hoàn toàn số solve IK mỗi frame.

## 19. Lệnh chạy và bảng nguồn

Các lệnh dưới đây là ví dụ tái lập entry point, không được chạy tự động khi tạo tài liệu.

### 19.1. G1 LAFAN full pipeline

```bash
cd /path/to/omni_auto_balance
export CONDA_ENV_NAME=hsretargeting
source scripts/source_retargeting_setup.sh
cd src/holosoma_retargeting/holosoma_retargeting

bash scripts/test_lafan_omni_height_10mm_multiseed.sh dance1_subject1 3945
```

### 19.2. G1 Chunwan không thêm CoM 5 cm

```bash
cd /path/to/omni_auto_balance
export CONDA_ENV_NAME=hsretargeting
source scripts/source_retargeting_setup.sh

bash scripts/retarget_chunwan_balance_original.sh 90_08_stageii
```

### 19.3. R1 global uniform scale + Balance

```bash
cd /path/to/omni_auto_balance
export CONDA_ENV_NAME=hsretargeting
source scripts/source_retargeting_setup.sh
cd src/holosoma_retargeting/holosoma_retargeting

bash scripts/test_lafan_r1_uniform_balance.sh dance1_subject1 3945
```

### 19.4. Replay kết quả với annotations

```bash
# Chạy từ folder holosoma_retargeting/holosoma_retargeting.
python viser_player.py \
  --qpos-npz demo_results/g1/chunwan_balance/90_08_stageii/90_08_stageii.npz \
  --robot-urdf models/g1/g1_29dof.urdf \
  --robot-xml models/g1/g1_29dof.xml \
  --no-assume-object-in-qpos \
  --show-motion-annotations --show-foot-placements --loop
```

Cam: marker trước Balance; hồng: target đã lưu; cyan: FK sau IK. Overlay vẽ outline tại frame đang xem, không tự giải lại retarget.

### 19.5. Nguồn chính để truy ngược công thức

Các đường dẫn bên dưới tương đối với file tài liệu này.

| Thành phần | File / hàm |
|---|---|
| Điều phối hai stage | [robot_retarget_smooth_legs.py](../examples/robot_retarget_smooth_legs.py), `run`, `omni_leg_collision_config` |
| Nominal G1 | [g1_original_omni.py](../src/g1_original_omni.py), [omni_g1_frozen.py](../src/omni_g1_frozen.py) |
| Loader/source/contact | [robot_retarget.py](../examples/robot_retarget.py), [utils.py](../src/utils.py) |
| FK/CoM/hull | [balance.py](../src/balance.py), `RobotBalanceKinematics`, `sole_polygon`, `project_support` |
| Touchdown XY | [balance_com_hull.py](../src/balance_com_hull.py), `find_foot_shift`, `_execute_event` |
| DS geometry | [balance_com_hull_forward_center.py](../src/balance_com_hull_forward_center.py), `find_forward_shift`, `_refine_double_support` |
| DS source/propgation | [balance_com_hull_double_support.py](../src/balance_com_hull_double_support.py), `graded_leg_offsets`, `_ds_solve_pose`, `_ds_propagate` |
| Source correction | [balance_source_offsets.py](../src/balance_source_offsets.py), `SourceBalanceContext` trong [interaction_mesh_retargeter.py](../src/interaction_mesh_retargeter.py) |
| Quintic/temporal loss | [balance_smooth_leg_trajectory.py](../src/balance_smooth_leg_trajectory.py), `plan_leg_paths`, `LegCorrectionTarget` |
| Final contact executor | [balance_contact_transition.py](../src/balance_contact_transition.py), `refine_contact_transitions`, `CorrectionRelease` |
| Rate wiring/URDF | [balance_contact_velocity.py](../src/balance_contact_velocity.py), `urdf_velocity_limits`, `_rate_reference` |
| Adaptive override | [balance_adaptive_contact.py](../src/balance_adaptive_contact.py), `_rate_constraints`, `_rate_errors`, `AdaptiveLegTarget` |
| Height filter | [balance_omni_height.py](../src/balance_omni_height.py), [10 mm config](../src/balance_omni_height_10mm.py) |
| Independent seed budget | [balance_omni_height_10mm_multiseed.py](../src/balance_omni_height_10mm_multiseed.py), `iterate` |
| IK objective/constraints/FK | [interaction_mesh_retargeter.py](../src/interaction_mesh_retargeter.py), `solve_single_iteration`, `iterate` |
| 5 cm planning only | [balance_com_inset.py](../src/balance_com_inset.py) |
| R1 entry/adapter | [robot_retarget_r1_uniform_balance.py](../examples/robot_retarget_r1_uniform_balance.py), [balance_r1_multiseed.py](../src/balance_r1_multiseed.py) |
| R1 scale fit | [robot_retarget_r1_nominal_live.py](../examples/robot_retarget_r1_nominal_live.py), `fit_uniform_source_scale` |

Tài liệu mô tả trạng thái source tại ngày ghi ở đầu file. Khi thay entry point, CLI, model hoặc implementation override, cần đối chiếu lại phần tương ứng; không dùng tên method hoặc hình vẽ cũ thay cho cấu hình thực tế.

### 19.6. Dấu vân tay source đã đối chiếu

SHA-256 rút gọn 16 ký tự đầu; dùng để nhận ra source đã đổi sau lần viết tài liệu, không thay cho lưu cấu hình chạy.

| File | SHA-256 prefix |
|---|---|
| [robot_retarget_omni_height_10mm_multiseed.py](../examples/robot_retarget_omni_height_10mm_multiseed.py) | `9e8a155668d05f9c` |
| [robot_retarget_smooth_legs.py](../examples/robot_retarget_smooth_legs.py) | `258e13636534901a` |
| [omni_g1_frozen.py](../src/omni_g1_frozen.py) | `587d7f5b2b9aeecd` |
| [interaction_mesh_retargeter.py](../src/interaction_mesh_retargeter.py) | `06ef810944746111` |
| [balance_com_hull.py](../src/balance_com_hull.py) | `d159f0f08e14f5d0` |
| [balance_com_hull_forward_center.py](../src/balance_com_hull_forward_center.py) | `0df1e0f166eecaa1` |
| [balance_contact_transition.py](../src/balance_contact_transition.py) | `dedcfd65e41af717` |
| [balance_adaptive_contact.py](../src/balance_adaptive_contact.py) | `cc76b8a6432ab20a` |
| [balance_omni_height.py](../src/balance_omni_height.py) | `0bfa1871c4808fb2` |
| [balance_omni_height_10mm_multiseed.py](../src/balance_omni_height_10mm_multiseed.py) | `c79f55292190d2f6` |
| [balance_com_inset.py](../src/balance_com_inset.py) | `dfb62de2fc484ba4` |
| [robot_retarget_r1_uniform_balance.py](../examples/robot_retarget_r1_uniform_balance.py) | `a84dbf7de0b81133` |
| [robot_retarget_r1_nominal_live.py](../examples/robot_retarget_r1_nominal_live.py) | `244d107bc057c94b` |
