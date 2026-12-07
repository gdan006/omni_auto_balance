# Thuật toán Balance bổ sung cho Omni Retarget — G1

**Phạm vi:** công thức và điều kiện của phần Balance trong current pipeline G1, clearance 10 mm, multi-seed IK. Omni được dùng để tạo nominal và giải retarget sau khi nhận target sửa; tài liệu không khai triển công thức nội bộ Omni.

## Flow

~~~mermaid
flowchart TD
  A[Đầu vào: nominal Omni và contact nguồn] --> B[FK CoM, chân và lọc clearance 10 mm]
  B --> C[Touchdown planner: tìm dịch chân XY]
  C --> D[IK thử qua Omni và đánh giá lại bằng FK]
  D --> E[Double-support planner: tìm theo tia và đổi chân]
  E --> F[Quỹ đạo correction bậc năm]
  F --> G[Contact transition, anchor và release]
  G --> H[Đưa target sửa và các term Balance vào Omni IK]
  H --> I[Multi-seed, hậu kiểm FK và commit frame]
  I --> J{Hợp lệ?}
  J -->|Có| K[Cập nhật contact và chuyển frame]
  K --> G
  J -->|Không| L[Fallback cùng frame hoặc lưu prefix lỗi]
  K --> M[Hết clip: lưu motion sau Balance]
~~~

## Ký hiệu theo OmniRetarget

Đối chiếu [OmniRetarget, mục III-A và phụ lục VI-D](https://arxiv.org/html/2509.26633v1#S3.SS1). Giữ quy ước pose/điểm/FK của bài; không khai triển objective Omni.

| Ký hiệu | Cách dùng |
|---|---|
| $q_t$ | Cấu hình robot ở frame $t$ |
| $p_{t,i}^{source},p_{t,i}^{target}$ | Điểm source/target |
| $p_t^F$ | Vị trí chân |
| $\bar q_n,dq_n$ | Iterate và bước SOCP tại frame đang xét |
| $J_F^n$ | Jacobian chân tại iterate |
| $Q$ | Trọng số smoothness, giữ nghĩa trong bài |

**Phần mở rộng Balance:**

- $q_t^O$: nominal Omni đầu vào; $q_t^{bal}$: motion sau Balance. Superscript $O$ là nhãn bổ sung ở tài liệu này, không phải ký hiệu nguyên bản của bài.
- $p_{t,i}^F(q)=f_i^F(q)$: vị trí marker đế theo FK; chỉ số $i$ mở rộng ký hiệu chân của bài cho nhiều marker. $\bar p_{t,s}^F$: tâm marker chân $s$; $p_{t,i}^{F,O}$: marker nominal.
- $\bar q_n$: pose iterate trong frame $t$; $q^+=\bar q_n+dq_n$: pose ứng viên, là viết tắt dùng trong các term Balance; sau chuẩn hóa và hậu kiểm mới nhận thành $q_t^{bal}$.
- $q_t=[p_t^B,r_t,\theta_t]$: root XYZ, quaternion wxyz và góc khớp. Dùng $r_t$ cho quaternion để không trùng $Q$ của bài; $R_t$ là rotation matrix tương ứng.
- $c(q),H,\Pi_H$: CoM, hull XY và phép chiếu lên hull; $\rho_i,z_g$: bán kính sphere marker và độ cao đất.
- $b^O_{t,s},b_{t,s},a_{t,s}$: contact nguồn, contact planning và contact FK; $s\in\{L,R\}$ là chân trái/phải.
- $n$: iteration IK; $t$: frame; $i,j$: index marker/khớp; $\Delta t=1/f$, mặc định $f=30$ Hz. Riêng polynomial dùng $t$ là thời gian vật lý.
- $\|\cdot\|_2$: norm Euclid; $|\cdot|$: trị tuyệt đối theo tọa độ; superscript $lin$: xấp xỉ tuyến tính tại $\bar q_n$.

Đầu vào Balance là nominal, source đã chuẩn hóa, contact nguồn và model. Các ký hiệu mở rộng chỉ đổi cách trình bày, không đổi công thức hoặc tham số trong code.

## Công thức Balance

### 1. CoM, clearance và support hull

**Tính gì:** Tính trọng tâm, chọn chân đủ gần đất và đo khoảng cách hình chiếu CoM ra ngoài vùng đỡ.

$$
c(q)=\frac{\sum_bm_b p_b^{CoM}(q)}{\sum_bm_b},
\qquad
h_i(q)=p_{t,i,z}^{F}(q)-\rho_i-z_g.
$$

$$
b_{t,s}=b^O_{t,s}\land
\left[\min_{i\in s}h_i(q_t^O)\le0.010\right].
$$

$$
H=\operatorname{conv}\{p_{t,i,xy}^{F}:i\text{ thuộc chân được chọn}\},
\qquad
d_H(c)=\|c_{xy}-\Pi_H(c_{xy})\|_2.
$$

$$
d_H(c)\le\epsilon_H,\qquad \epsilon_H=0.001\ {\rm m}.
$$

**Chú giải:** $m_b,p_b^{CoM}$ là khối lượng và vị trí CoM của body $b$. $h_i$ là clearance mặt sphere, $\rho_i$ là bán kính marker, $z_g$ là mặt đất. $\land$ yêu cầu đồng thời contact nguồn và clearance ≤10 mm. $\operatorname{conv}$ dựng hull nhỏ nhất; $\Pi_H$ chiếu điểm lên hull; $d_H=0$ khi CoM trong hull. $\epsilon_H=1$ mm là dung sai khoảng cách **ngoài** hull, không phải margin bên trong. Clearance 10 mm chỉ là ngưỡng chọn chân, không phải margin CoM.

### 2. Touchdown planner: dịch chân XY

**Tính gì:** Tìm dịch chuyển XY của chân sắp đáp để hull tiến gần CoM, đồng thời hạn chế dịch quá xa.

$$
b_{t,s}=1,\qquad b_{t-1,s}=0,\qquad b_{t-1,1-s}=1.
$$

$$
H_t(u)=\operatorname{conv}
\left(p^{F,stance}_{t-1,xy}\cup(p^{F,landing}_{t,xy}+u)\right),
\qquad
r(u)=c_{t,xy}-\Pi_{H_t(u)}(c_{t,xy}).
$$

$$
J_{r,:,j}=
\frac{r(u+\varepsilon e_j)-r(u-\varepsilon e_j)}
{2\varepsilon},
\qquad \varepsilon=0.001\ {\rm m}.
$$

$$
\begin{aligned}
\min_{\delta\in\mathbb R^2}\quad&
\|r(u)+J_r\delta\|_2^2+
0.001\|u+\delta\|_2^2\\
\text{s.t.}\quad&
\|u+\delta\|_2\le0.30,\qquad
\|\delta\|_2\le r_{trust},
\quad r_{trust}^{(0)}=0.05.
\end{aligned}
$$

**Chú giải:** ba điều kiện đầu chọn chân mới vào contact khi chân kia trụ ở frame trước. $F^{stance},F^{landing}$ là các marker chân trụ/đáp; $u$ là tổng dịch XY; $\delta$ là bước cập nhật. $r$ là vector từ hull gần nhất tới CoM; $J_r$ đo residual đổi thế nào khi dịch chân, dùng sai phân bước $\varepsilon$ theo hướng đơn vị $e_j$. Term đầu giảm lệch CoM–hull; hệ số 0,001 phạt độ dịch. Giới hạn 0,30 m chặn tổng dịch; $r_{trust}$ chặn mỗi bước. Sau solve phải dựng lại hull và kiểm tra IK/FK; cải thiện chưa nhất thiết đã đưa CoM vào hull.

### 3. Double-support planner

**Tính gì:** Khi hai chân cùng trụ, tìm dịch chân trên từng tia để cải thiện containment của CoM.

$$
b_{t,L}=b_{t,R}=1,\qquad
M(c,H)=10d_H(c)^2+w_c\|c_{xy}-C(H)\|_2^2,
\quad w_c=0.
$$

$$
u=ad,\qquad
r(a)=
\begin{bmatrix}
\sqrt{10}\,[c_{xy}-\Pi_{H(a)}(c_{xy})]\\
\sqrt{w_c}\,[C(H(a))-c_{xy}]
\end{bmatrix}.
$$

$$
a_0=\arg\min_{a\in\operatorname{linspace}(0,a_{max},9)}
\left(\|r(a)\|_2^2+0.001a^2\right).
$$

$$
\begin{aligned}
\min_\delta\quad&
\|r(a_0)+j\delta\|_2^2+0.001(a_0+\delta)^2\\
\text{s.t.}\quad&
0\le a_0+\delta\le a_{max},
\qquad |\delta|\le0.05.
\end{aligned}
$$

$$
o=\bar p^{F,moving}_{t,xy}-origin_{phase},
\qquad
a_{max}=
\max\!\left(0,-o^Td+
\sqrt{(o^Td)^2+R^2-\|o\|_2^2}\right).
$$

$$
R_{preferred}=0.60\ {\rm m},\qquad
R_{other}=0.30\ {\rm m},\qquad
\varphi\in\{0,\pm15^\circ,\pm30^\circ,\pm45^\circ\}.
$$

Nếu biệt thức âm thì $a_{max}=0$. Hướng tìm đầu tiên theo chuyển động CoM nominal; thử luân phiên hai chân, tối đa 10 attempt/frame.

**Chú giải:** $M$ là merit hình học; $C(H)$ là centroid diện tích hull. $w_c=0$ nên hiện chỉ giảm khoảng cách ngoài, không kéo CoM về tâm. $d$ là hướng đơn vị; $a$ là độ tiến trên tia; $a_0$ là mẫu tốt nhất trong 9 mẫu; $j=\partial r/\partial a$ là đạo hàm residual scalar. $origin_{phase}$ là tâm chân lúc bắt đầu phase; $o$ là độ lệch hiện tại từ origin; $R$ là bán kính tổng dịch của phase. $a_{max}$ là khoảng còn được tiến trên tia mà chưa ra ngoài disk đó. Chân ưu tiên là chân sẽ nhấc sớm hơn; $\varphi$ là góc đổi hướng tìm. Ràng buộc không cho tiến lùi trên một tia và giới hạn bước scalar 5 cm.

### 4. Quỹ đạo correction bậc năm

**Tính gì:** Tạo phần bù vị trí mượt theo thời gian, sao cho tổng target chân có tốc độ/gia tốc XY bằng 0 tại touchdown.

$$
p_s^{F,bal}(t)=p_s^{F,O}(t)+\eta_s(t),
\qquad
\eta_s(t)=\sum_{k=0}^5c_k\tau^k,
\qquad
\tau=\frac{t-t_0}{D}.
$$

$$
c_0=\eta_0,\qquad
c_1=D\dot\eta_0,\qquad
c_2=\frac12D^2\ddot\eta_0.
$$

$$
\begin{bmatrix}
1&1&1\\3&4&5\\6&12&20
\end{bmatrix}
\begin{bmatrix}c_3\\c_4\\c_5\end{bmatrix}
=
\begin{bmatrix}
\eta_1-c_0-c_1-c_2\\
D\dot\eta_1-c_1-2c_2\\
D^2\ddot\eta_1-2c_2
\end{bmatrix}.
$$

$$
\dot\eta_{touchdown}=-\dot p^{F,O}_{touchdown},
\qquad
\ddot\eta_{touchdown}=-\ddot p^{F,O}_{touchdown}.
$$

**Chú giải:** trong mục này $t$ là thời gian vật lý. $p_s^{F,O},p_s^{F,bal}$ là tâm chân nominal và target; $\eta_s$ là phần bù. $t_0,D,\tau$ là thời điểm đầu, thời lượng đoạn và thời gian chuẩn hóa 0–1. $c_k$ là hệ số đa thức; $\eta_0,\eta_1$ cùng các đạo hàm là điều kiện biên đầu/cuối; dấu chấm là đạo hàm theo giây. Hệ ma trận giải $c_3,c_4,c_5$ sau khi biết ba hệ số thấp. Đặt đạo hàm correction bằng âm đạo hàm nominal để tổng target dừng XY tại touchdown; chưa bảo đảm góc khớp sau IK mượt.

### 5. Contact, anchor và release

**Tính gì:** Chỉ neo chân khi FK xác nhận đã gần đất; hạ chân và trả correction về 0 một cách liên tục.

$$
a_{t,s}=b_{t,s}\land
\bigvee_{i\in s}
\left[-0.001\le h_i(q_t)\le0.003\right].
$$

$$
\eta_t=\eta_{t-1}+
\operatorname{clipNorm}
\left(\eta_t^{desired}-\eta_{t-1},0.75\Delta t\right).
$$

$$
\eta_{s,z}^{desired}
=-\min_{i\in s}
\left(p^{F,O}_{t,i,z}-\rho_i-z_g\right)
\quad\text{(pending contact)}.
$$

$$
\eta^{release}(0)=\eta_{achieved},\qquad
\eta^{release}(D)=0,\qquad
\|\dot\eta^{release}\|_2\le0.75\ {\rm m/s}
\quad\text{(kiểm tra trên 101 mẫu)}.
$$

**Chú giải:** $a_{t,s}$ là contact được FK xác nhận; $\bigvee$ nghĩa là cần ít nhất một sphere của chân nằm trong dải −1 đến +3 mm. $\eta^{desired}$ là correction mong muốn; clipNorm giữ hướng nhưng chặn độ dài thay đổi mỗi frame ở $0.75\Delta t$. Công thức Z hạ sphere thấp nhất về plane khi đang chờ tiếp đất. $\eta_{achieved}$ là correction thực đã đạt; release trả nó về 0, kéo dài thời gian nếu vượt tốc độ kiểm tra. Anchor là tâm chân đo tại contact đã xác nhận, giữ đến khi request tắt; xác nhận này là hình học, chưa đo lực.

### 6. Các penalty Balance bổ sung trong IK

**Tính gì:** Tìm pose vừa bám hình học source/target chân, vừa hạn chế correction đột ngột.

$$
q=\bar q_n,\qquad q^+=\bar q_n+dq_n,\qquad
p_{t,i}^{F,lin}=p_{t,i}^{F}(q)+J_{F,i}^{n}dq_n.
$$

Chỉ các term bổ sung được trình bày dưới đây; mục tiêu và ràng buộc sẵn có của Omni được giữ trong solver.

$$
E_{foot}=300\sum_{i\in soft}
\|p_{t,i}^{F,lin}-G_{t,i}\|_2^2.
$$

$$
e_t=\theta_{leg,t}-\theta^O_{leg,t},
\qquad
E_{leg}=0.5\|e_t-e_{t-1}\|_2^2+
\|e_t-2e_{t-1}+e_{t-2}\|_2^2.
$$

$$
q_t^{ref}=q_{t-1}+q_t^O-q_{t-1}^O
\quad\text{(tọa độ Euclid)},
\qquad
R_t^{ref}=R_{t-1}(R_{t-1}^O)^{-1}R_t^O.
$$

$$
E_{adaptive}=
0.5\left\|\frac{\theta^+-\theta^{ref}}{4\Delta t}\right\|_2^2+
\left\|\frac{p^{B,+}-p^{B,ref}}{0.75\Delta t}\right\|_2^2+
0.5\left\|\frac{r^+-r^{ref}}{\Delta t}\right\|_2^2.
$$

**Chú giải:** $J_{F,i}^{n}$ là Jacobian marker chân tại $\bar q_n$, dùng để viết các term Balance trên biến IK của solver. $G_{t,i}$ là target chân sau correction; soft là các marker/chiều đang bám mềm; 300 là trọng số foot tracking. $e_t$ là correction góc chân so với nominal: sai phân bậc một/hai giảm đổi correction và độ gắt của correction.

$q^{ref}$ mang correction trước đó sang bước nominal mới; $R$ là rotation matrix của root. $p^B,\theta,r$ trong $E_{adaptive}$ lần lượt là root position, góc khớp và quaternion. Các mẫu số chuẩn hóa mức lệch; trọng số 0,5/1/0,5 điều chỉnh mức phạt. Đây đều là **penalty mềm**, không phải hard correction cap. Term quaternion dùng khoảng cách bốn tọa độ ở cùng bán cầu; temporal góc dùng sai phân/frame, chưa chia cho lũy thừa $\Delta t$.

### 7. Ràng buộc Balance bổ sung trong executor

**Tính gì:** giữ chân đã trụ tại anchor, duy trì tiếp đất và chặn tốc độ cập nhật góc khớp/marker.

$$
\begin{aligned}
|\bar p_{t,s,xy}^{F,lin}-A_{s,xy}|&\le0.001
&& (s\text{ đã neo}),\\
z_g+\rho_i-0.001&\le p_{t,i,z}^{F,lin}\le z_g+\rho_i+0.0027
&& (i\text{ là witness}),\\
|\theta_j^+-\theta_{t-1,j}|&\le
\dot\theta_{max,j}^{URDF}\Delta t,\\
\|p_{t,i}^{F,lin}-p_{t-1,i}^{F}\|_2&\le0.98D_{t,i},\\
D_{t,i}&=\|p^{F,O}_{t,i}-p^{F,O}_{t-1,i}\|_2+0.75\Delta t.
\end{aligned}
$$

**Chú giải từng thành phần:**

- $\bar p_{t,s}^{F,lin}$: tâm marker chân dự đoán; $A_s$: anchor đo khi chân thực sự đạt ground witness. Giữ tâm XY trong 1 mm mỗi tọa độ, không khóa toàn bộ marker/yaw.
- Witness là một sphere của chân neo đã gần đất. $\rho_i,z_g$ quy đổi tâm sphere sang mặt đất; cận trên +2,7 mm tạo buffer trước ngưỡng FK +3 mm.
- $\dot\theta_{max,j}^{URDF}$: tốc độ giới hạn đọc theo tên khớp; nhân $\Delta t$ thành bước góc tối đa mỗi frame.
- $D_{t,i}$: độ dịch XYZ nominal cộng allowance 0,75 m/s × thời gian/frame. Hệ số 0,98 tạo buffer tuyến tính; hậu kiểm FK dùng $D$ chưa nhân 0,98.

Các ràng buộc anchor/witness chỉ áp cho chân đã neo; rate áp ở executor có frame trước. Giới hạn khớp, trust region và bất đẳng thức collision sẵn có được solver Omni giữ lại; runner Balance còn bật các cặp tự va chạm chân trái/phải. Không khai triển các công thức Omni đó ở đây.

**Phạm vi hiện tại:** không thêm hard CoM margin 5 cm vào planner cơ sở hoặc IK cuối; không có ràng buộc động lực học, torque hay jerk. Nhánh OmniHeight không dùng residual penetration để reject ở hậu kiểm FK bổ sung, dù bất đẳng thức penetration vẫn có trong solve.

### 8. Multi-seed, hậu kiểm và restoration

**Tính gì:** Thử nhiều mức bước nominal, kiểm tra nghiệm thực sau FK và sửa về pose khả thi nếu cần.

$$
q^{seed}=q_{t-1}+\alpha(q_t^{ref}-q_{t-1}),
\qquad
\alpha\in\{1,0.5,0.25,0\}.
$$

$$
R^{seed}=R_{t-1}
\exp\!\left[\alpha\log(R_{t-1}^{-1}R_t^{ref})\right].
$$

$$
r^+\leftarrow\frac{r^+}{\|r^+\|_2},
\qquad
\epsilon_{anchor}^{FK}=0.0011\ {\rm m},
\qquad
\epsilon_{rate}\simeq10^{-6}.
$$

$$
\min_{dq_n}10^6\|q^+-q^{repair}\|_2^2
\quad\text{(restoration nếu chưa có nghiệm feasible)}.
$$

Mỗi seed tối đa 10 solve riêng; dừng ở seed đầu tiên trả về nghiệm được nhận. FK kiểm tra anchor/rate/joint/self-collision theo đường đang bật. Non-penetration vẫn có trong solve nhưng nhánh OmniHeight không dùng residual penetration để reject ở hậu kiểm FK bổ sung. Không có nghiệm thì thử fallback cùng frame; vẫn lỗi thì lưu prefix.

**Chú giải:** $\alpha$ điều chỉnh mức lấy bước nominal; $q^{seed}$ là pose khởi tạo từng lần thử. $\log,\exp$ là ánh xạ rotation trên SO(3), dùng để nội suy hướng root. Chuẩn hóa $r^+$ đưa quaternion root về norm 1. $\epsilon_{anchor}^{FK}$ là dung sai anchor thực 1,1 mm; $\epsilon_{rate}$ là tolerance số học của residual rate.

$q^{repair}$ là iterate ít vi phạm nhất đã thấy; restoration tối thiểu hóa khoảng cách tới pose này, giữ các constraint đang có. Hệ số $10^6$ giúp solver phân biệt các sửa rất nhỏ. Trong mỗi seed giữ iterate feasible tốt nhất; không nhất thiết lấy iterate cuối. Restoration có thể giảm fidelity để lấy khả thi.

## Đưa output Balance vào Omni Retarget

1. **Output planner:** dịch chân XY theo phase và các frame được chấp nhận.
2. **Tạo target thực thi:** làm mượt correction, tạo target chân XYZ; phân biệt chân neo cứng và chân đang tiếp cận mềm.
3. **Sửa source target:** truyền correction từ bàn chân lên ankle/knee/hip với trọng số giảm dần, rồi dựng lại interaction mesh mục tiêu.
4. **Gọi Omni IK:** dùng target đã sửa cùng penalty/ràng buộc Balance ở trên; giữ cơ chế retarget và ràng buộc nền của Omni.
5. **Nhận kết quả:** FK lại CoM/chân, kiểm tra anchor/rate và tiêu chí đang bật; commit pose hợp lệ. Nếu thất bại, thử nominal/planner cùng frame; vẫn lỗi thì lưu prefix.

Motion cuối lưu qpos/FPS, nominal trước Balance, CoM/chân/target, contact, anchor và diagnostics. Các đề xuất chỉ cải thiện nhưng chưa đạt containment vẫn có thể được planner nhận; lưu file thành công không đồng nghĩa mọi frame đã cân bằng động lực học.

## Quy ước khi đọc cùng bài gốc

$\bar q_n$ luôn là iterate của solver, không dùng dấu bar này để chỉ nominal. Nominal dùng $q_t^O$; các target chân do Balance sinh dùng nhãn $F,bal$ hoặc $G_{t,i}$. CoM, hull, correction và contact là ký hiệu mở rộng, không hàm ý chúng có sẵn trong OmniRetarget.

Đơn vị/ngưỡng vẫn theo code current pipeline. Ví dụ detector contact nguồn trong code dùng dịch chuyển XY 0,01 m/frame, trong khi mô tả của bài ghi ngưỡng vận tốc 1 cm/s; đổi ký hiệu không thay thế khác biệt implementation này.
