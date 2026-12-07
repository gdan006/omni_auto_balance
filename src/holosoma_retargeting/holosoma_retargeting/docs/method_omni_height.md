# Method: Hiệu chỉnh vị trí đặt chân dựa trên CoM và miền hỗ trợ có kiểm tra độ cao

> Mô tả phiên bản `OmniHeightRetargeter`, được gọi bởi
> `examples/robot_retarget_omni_height.py` và `scripts/test_lafan_omni_height.sh`.
> Tài liệu phản ánh thuật toán đã triển khai; không đưa các nhánh VHIP, DCM,
> XCoM hoặc CMA-ES trước đây vào phương pháp hiện tại.

## 1. Tổng quan và biểu diễn bài toán

Cho chuỗi vị trí khớp người $\{X_t\}_{t=0}^{T-1}$, mô hình động học và khối
lượng robot, mục tiêu là tạo chuyển động robot giữ cấu trúc tương tác của
OmniRetarget, đồng thời giảm khoảng cách giữa hình chiếu CoM và miền bao lồi
của các bàn chân được chọn làm hỗ trợ. Phương pháp gồm ba khối:

**Omni sơ bộ → lập kế hoạch hiệu chỉnh chân bằng SOCP và kiểm tra IK/FK → tạo quỹ đạo phần bù và giải IK tuần tự.**

Ký hiệu $q_t^O$ là cấu hình robot từ Omni sơ bộ, $q_t$ là kết quả cuối,
$p_i(q)$ là vị trí thế giới của marker đế chân thứ $i$, $r_i$ là bán kính cầu
marker và $\mathcal F_s$ là tập marker của chân $s\in\{L,R\}$.
$\pi_{xy}$ biểu diễn phép chiếu lên mặt phẳng ngang; $\Delta t=1/f$ với $f$
là tần số motion. CoM robot được tính từ mô hình khối lượng:

$$
c(q)=\frac{\sum_b m_b c_b(q)}{\sum_b m_b}.
\tag{1}
$$

Đây là xử lý **offline**, sử dụng toàn bộ motion để biết trước các pha tiếp
xúc và trạng thái tại touchdown. CoM tương lai được lấy bằng FK của motion
robot đang xét, không phải từ một mô hình dự đoán VHIP.

## 2. Retarget sơ bộ và ước lượng tiếp xúc

Trước hết, chạy một lượt Omni gốc độc lập để thu được $q_t^O$. Các ràng buộc
và bộ lọc balance bổ sung chỉ áp dụng ở lượt hiệu chỉnh phía sau. Motion sơ
bộ được lưu riêng để làm tham chiếu và so sánh.

Với $x_{t,s}^{toe}$ là mũi chân người, giữ nguyên bộ phát hiện tiếp xúc của
code Omni:

$$
C_{t,s}^{O}=
\mathbb{I}\!\left[
\|\pi_{xy}(x_{t,s}^{toe}-x_{t-1,s}^{toe})\|_2
\leq \tau_{xy}
\right],\qquad \tau_{xy}=0.01\ \mathrm{m/frame}.
\tag{2}
$$

Frame đầu có $C_{0,s}^{O}=0$. Code dùng độ dịch giữa hai frame, không chia
cho $\Delta t$; tại 30 FPS ngưỡng trên tương đương 0.30 m/s.

Để loại các chân ít dịch ngang nhưng ở cao, bổ sung khoảng cách từ điểm thấp
nhất của mặt dưới đế chân đến mặt đất:

$$
h_s(q)=\min_{i\in\mathcal F_s}\bigl(p_{i,z}(q)-r_i-z_g\bigr).
\tag{3}
$$

Lịch dùng để lập kế hoạch được xác định trên motion sơ bộ:

$$
C_{t,s}^{plan}=C_{t,s}^{O}\land
\mathbb{I}\!\left[h_s(q_t^O)\leq h_{max}\right],
\qquad h_{max}=0.020\ \mathrm{m}.
\tag{4}
$$

Không thêm lọc vận tốc đứng hoặc thời lượng tiếp xúc tối thiểu vào biến thể
này. Ngưỡng 20 mm là điều kiện chọn chân tạo miền hình học; điều kiện neo IK
được định nghĩa riêng tại Mục 6.

## 3. Miền hỗ trợ và tiêu chí kích hoạt

Tại một cấu hình $q$, các chân được chọn theo lịch yêu cầu và điều kiện độ
cao hiện tại. Miền hỗ trợ là bao lồi nhỏ nhất của toàn bộ marker XY thuộc
những chân được chọn:

$$
\mathcal H(q,C)=\operatorname{conv}\!\left(
\bigcup_{s:C_s=1,\ h_s(q)\leq h_{max}}
\{\pi_{xy}(p_i(q)):i\in\mathcal F_s\}
\right).
\tag{5}
$$

Chỉ cần điểm thấp nhất của một bàn chân đáp ứng ngưỡng; sau khi chân được
chọn, toàn bộ footprint marker của chân đó tham gia hull. Không nới hull
thêm 10–30 cm và không áp ràng buộc chiều dài hull tối thiểu trong bản này.

Sai lệch CoM được định nghĩa qua phép chiếu Euclid lên hull:

$$
e(c,\mathcal H)=\pi_{xy}(c)-\Pi_{\mathcal H}(\pi_{xy}(c)),
\qquad d(c,\mathcal H)=\|e(c,\mathcal H)\|_2.
\tag{6}
$$

Nếu CoM đã nằm trong hull thì $d=0$. Chỉ kích hoạt tìm độ dịch khi sai lệch
lớn hơn $\varepsilon_c=0.001$ m tại sự kiện được kiểm tra. Hai trường hợp
được xử lý là touchdown có chân hỗ trợ trước đó và pha hai chân hỗ trợ.
Khi không có chân được chọn, không tạo hull hoặc gán một khoảng cách hữu hạn
giả; đoạn không có hỗ trợ không kích hoạt tìm chân theo tiêu chí này.

### 3.1. Hiệu chỉnh tại touchdown

Một sự kiện $t_d$ được xác định khi một chân chuyển từ không tiếp xúc sang
tiếp xúc theo $C^{plan}$ và chân còn lại có tiếp xúc ở frame trước. Dùng
marker chân hỗ trợ tại $t_d-1$ và chân sắp đặt tại $t_d$ để tạo hull ứng viên:

$$
\mathcal H_d(s)=\operatorname{conv}\!\left(
P_{stance,t_d-1}\cup(P_{landing,t_d}+s)
\right),\qquad s\in\mathbb R^2.
\tag{7}
$$

$P$ ở đây là các marker chiếu xuống XY. CoM tại $t_d$ được giữ cố định trong
bài toán hình học, rồi tính lại sau IK. Tìm độ dịch bằng mục tiêu:

$$
\min_{\|s\|_2\leq R}
\|e(c(q_{t_d}),\mathcal H_d(s))\|_2^2+\lambda_s\|s\|_2^2.
\tag{8}
$$

Do hull và phép chiếu phụ thuộc phi tuyến vào $s$, tại iterate $s^{(n)}$,
tuyến tính hóa residual bằng sai phân hữu hạn trung tâm:

$$
J_{:,k}^{(n)}\approx
\frac{e(s^{(n)}+\eta u_k)-e(s^{(n)}-\eta u_k)}{2\eta}.
\tag{9}
$$

Sau đó giải bài toán lồi với ràng buộc nón bậc hai:

$$
\begin{aligned}
\delta s^*={}&\arg\min_{\delta s}
\|e^{(n)}+J^{(n)}\delta s\|_2^2
+\lambda_s\|s^{(n)}+\delta s\|_2^2,\\
\text{s.t. }&\|s^{(n)}+\delta s\|_2\leq R,\qquad
\|\delta s\|_2\leq\rho.
\end{aligned}
\tag{10}
$$

Đây là xấp xỉ Taylor bậc nhất tại iterate hiện tại. Nếu viết theo gia số
$\delta s$ quanh 0 thì có dạng khai triển Maclaurin của residual theo gia số.
Không giả định residual khả vi tại mọi điểm đổi cạnh của hull.

Mỗi nghiệm thử được đánh giá lại bằng hình học phi tuyến. Chỉ nhận nếu mục
tiêu giảm; nếu không, giảm bán kính trust region. Code cũng thử một seed
hướng từ chân sắp đặt đến CoM để tránh vùng đạo hàm gần bằng 0. Giới hạn mặc
định là $R=0.30$ m và tối đa 10 lượt hình học. Sau đó thử IK trên đoạn chịu
ảnh hưởng của sự kiện và kiểm tra lại CoM bằng FK; ứng viên không cải thiện
hoặc làm xấu các touchdown đã nhận sẽ bị loại.

### 3.2. Hiệu chỉnh pha hai chân hỗ trợ

Khi cả hai chân đủ điều kiện nhưng CoM nằm ngoài hull, ưu tiên chỉnh chân
sẽ rời tiếp xúc sớm hơn, giữ chân hỗ trợ lâu hơn. Lấy hướng tìm kiếm $u$ từ
vận tốc CoM của Omni sơ bộ. Nếu vận tốc quá nhỏ, lần lượt dùng độ dịch CoM
trong tối đa 5 frame tiếp theo, rồi hướng từ tâm diện tích hull đến CoM.

Trên mỗi tia, đặt $s=a u$ với $a\geq0$. Dùng residual:

$$
r(a)=\sqrt{w_o}\,e(c,\mathcal H(a)),
\tag{11}
$$

và giải dạng vô hướng của (10):

$$
\begin{aligned}
\delta a^*={}&\arg\min_{\delta a}
\|r(a)+r'(a)\delta a\|_2^2+\lambda_s(a+\delta a)^2,\\
\text{s.t. }&0\leq a+\delta a\leq A,\qquad |\delta a|\leq\rho.
\end{aligned}
\tag{12}
$$

Trước mỗi cập nhật SOCP, code chấm 9 mẫu đều trên tia để chọn khởi tạo.
$A$ được giới hạn theo độ dịch tích lũy từ vị trí đầu pha. Script hiện tại
cho chân ưu tiên dịch tối đa 0.60 m; chân còn lại mặc định 0.30 m.

Nếu hướng tiến thất bại, thử các hướng lệch $\pm15^\circ$, $\pm30^\circ$ và
$\pm45^\circ$, ưu tiên dấu làm tăng diện tích hull. Hai chân được thử luân
phiên trong tối đa 10 attempts dùng chung cho các hướng. Mỗi ứng viên phải
qua IK/FK. Chỉ nhận khi sai lệch không xấu hơn và tiêu chí cải thiện đạt yêu
cầu; trên vùng phẳng có thể nhận ứng viên tăng diện tích ở cùng sai lệch để
hỗ trợ lượt chỉnh tiếp theo. Không bắt buộc CoM ở tâm hull vì trọng số tâm
trong script bằng 0. Hết ngân sách vẫn giữ kết quả khả thi tốt nhất đã nhận.

## 4. Nối vị trí chân mới vào quỹ đạo Omni

Từ các vị trí đã được planner chấp nhận, tạo quỹ đạo **phần bù** $\Delta p_s$
thay vì thay thế toàn bộ quỹ đạo chân gốc. Với $\sigma\in[0,1]$ là thời gian
chuẩn hóa của đoạn nối:

$$
\Delta p_s(\sigma)=\sum_{k=0}^{5}a_k\sigma^k,
\qquad
p_s^{target}(t)=p_s^O(t)+\Delta p_s(t).
\tag{13}
$$

Sáu hệ số được xác định bởi vị trí, vận tốc và gia tốc tại hai đầu đoạn.
Đoạn tiếp cận mặc định bắt đầu trong 10 frame trước touchdown, tùy khoảng
trống giữa các pha. Điều kiện cuối được đặt để mục tiêu XY của bàn chân có
vận tốc và gia tốc bằng 0 khi đến vị trí đặt chân.

Khi kế hoạch kết thúc hoặc chân rời tiếp xúc, phần bù đã đạt được được đưa
về 0 bằng một đoạn bậc 5 khác; không xóa tức thời. Thời lượng đoạn trả được
tăng nếu cần để đáp ứng giới hạn tốc độ mục tiêu phần bù 0.75 m/s. Trong
lượt thực thi cuối, thay đổi phần bù yêu cầu giữa hai frame còn được chặn:

$$
\|\Delta p_{t,s}^{req}-\Delta p_{t-1,s}^{actual}\|_2
\leq v_{corr}\Delta t,\qquad v_{corr}=0.75\ \mathrm{m/s}.
\tag{14}
$$

Đây là điều kiện trên **mục tiêu**, không thay thế kiểm tra vận tốc FK thực.
Quỹ đạo bậc 5 làm mượt mục tiêu; kết quả IK rời rạc không được mặc định là
liên tục gia tốc chỉ vì mục tiêu có tính chất đó.

## 5. Tích hợp phần bù vào interaction mesh và giải IK

### 5.1. Mục tiêu nguồn có hiệu chỉnh

Phần bù chân được cộng vào các landmark nguồn **trước khi** dựng mục tiêu
Laplacian và giải IK:

$$
\widetilde x_{t,j}=x_{t,j}+\beta_j\Delta p_{t,s(j)}.
\tag{15}
$$

Trọng số theo tên landmark: bàn chân/mũi chân 1.0, mắt cá chân đang chỉnh
0.8, gối 0.35 và hông/đùi 0.10; các điểm khác không nhận phần bù trực tiếp.
Mắt cá phía chân hỗ trợ dùng hệ số 1.0 để giữ hướng ankle–toe khi dịch mục
tiêu. Các điểm môi trường không bị dịch. Code cập nhật mục tiêu trên bản sao
của nguồn, không ghi đè motion người gốc.

IK tối ưu cấu hình robot với các bậc tự do được cấu hình; đây không phải bộ
giải chỉ mở khớp chân. Chỉ các mục tiêu nguồn tương ứng với chân nhận độ
dịch trực tiếp. Không giải một pose Omni hoàn tất rồi mới ghép thêm một pose
IK chân độc lập trong lượt thực thi cuối.

### 5.2. Hàm mục tiêu IK

Tại iterate $q^{(n)}$, tuyến tính hóa Laplacian robot và vị trí marker. Đặt
$q^+=q^{(n)}+\delta q$. Bài toán có mục tiêu:

$$
\min_{\delta q}\quad
E_{mesh}+E_{base}+E_{foot}+E_{leg}+E_{corr}.
\tag{16}
$$

Trong đó:

$$
E_{mesh}=\left\|W^{1/2}\left(
\ell(q^{(n)})+J_\ell^{(n)}\delta q-\ell(\widetilde X_t)
\right)\right\|_2^2,
\tag{17}
$$

$$
E_{base}=\|q^+\|_Q^2+
\|q^+-q_{t-1}\|_{W_s}^2+E_{nominal},
\tag{18}
$$

$$
E_{foot}=w_f\sum_{i\in\mathcal F_{soft}}
\left\|p_i(q^{(n)})+J_i^{(n)}\delta q-p_{t,i}^{target}\right\|_2^2,
\tag{19}
$$

$$
E_{leg}=w_v\|\epsilon_t-\epsilon_{t-1}\|_2^2+
 w_a\|\epsilon_t-2\epsilon_{t-1}+\epsilon_{t-2}\|_2^2,
\qquad \epsilon_t=q^+_{leg}-q^O_{t,leg}.
\tag{20}
$$

$E_{nominal}$ chỉ bật khi có pose nominal và trọng số tương ứng. $E_{base}$
trên đây là các hạng regularization của solver, không chỉ dành cho root.
Các đại lượng $\ell$ và Jacobian được dựng trên interaction mesh của frame.

Để khuyến khích giữ phần bù trước nhưng tránh khóa cứng nó, tạo tham chiếu:

$$
q_t^{ref}=q_{t-1}+(q_t^O-q_{t-1}^O),
\tag{21}
$$

áp dụng theo tọa độ vô hướng và tịnh tiến. Root rotation dùng:

$$
R_t^{ref}=R_{t-1}(R_{t-1}^{O})^T R_t^O.
\tag{22}
$$

Phạt mềm phần bù là:

$$
E_{corr}=w_j\left\|\frac{q_J^+-q_{t,J}^{ref}}{s_j\Delta t}\right\|_2^2
+w_b\left\|\frac{x^+-x_t^{ref}}{s_b\Delta t}\right\|_2^2
+w_r\left\|\frac{r^+-r_t^{ref}}{s_r\Delta t/2}\right\|_2^2.
\tag{23}
$$

$x$ là root translation, $r$ là root quaternion cùng bán cầu với tham chiếu.
Hạng quaternion là phạt chordal cục bộ, không phải khoảng cách góc chính xác.
Các $s_j,s_b,s_r$ chỉ chuẩn hóa phạt; không còn là hộp giới hạn cứng phần bù.

### 5.3. Seed thích nghi

Khởi tạo lần lượt với $\alpha\in\{1,0.5,0.25,0\}$:

$$
q_t^{seed}(\alpha)=q_{t-1}+\alpha(q_t^{ref}-q_{t-1}),
\tag{24}
$$

riêng root rotation nội suy trên $SO(3)$:

$$
R_t^{seed}(\alpha)=R_{t-1}\operatorname{Exp}\!\left(
\alpha\operatorname{Log}(R_{t-1}^TR_t^{ref})\right).
\tag{25}
$$

Bỏ các seed vượt giới hạn góc hoặc vận tốc khớp. Nếu một seed không giải ra
nghiệm chấp nhận được thì thử seed tiếp theo với ngân sách còn lại. Tổng số
lượt giải IK ở **một frame của pass cuối** không vượt 10 theo cấu hình hiện
tại. $\alpha=0$ chỉ khởi tạo tại pose trước; không đồng nghĩa xuất lại pose
cũ làm kết quả của frame mới.

## 6. Ràng buộc và neo chân trụ

Các bài toán con dùng Jacobian tại iterate hiện tại và giữ các ràng buộc
cứng sau trong lượt IK cuối:

$$
\begin{aligned}
q_{min}&\leq q^+\leq q_{max},\\
|q_{t,J}^+-q_{t-1,J}|&\leq v_J^{URDF}\Delta t,\\
\phi_k(q^{(n)})+J_{\phi_k}^{(n)}\delta q&\geq d_{k,min},\\
\|\delta q\|_2&\leq\varepsilon_q.
\end{aligned}
\tag{26}
$$

Ngưỡng $d_{k,min}$ phân biệt tự va chạm và xuyên môi trường; mặc định cho
phép xuyên môi trường trong dung sai 1 mm. Script bật các cặp tự va chạm
hai chân theo cơ chế solver Omni. Trust region mặc định là 0.2 trong tọa độ
cấu hình, không phải bán kính 0.2 m của bàn chân.

Một chân chỉ được chốt neo khi lịch $C^{plan}$ yêu cầu tiếp xúc và có ít nhất
một marker thỏa:

$$
-0.001\leq p_{i,z}(q_t)-r_i-z_g\leq0.003\quad\mathrm{m}.
\tag{27}
$$

Khi neo tại frame $t_a$, lưu tâm bàn chân $a_s$. Giữ vị trí XY của tâm đó
trong suốt pha tiếp xúc thực:

$$
\left\|\pi_{xy}\left(\overline p_s(q_t)-a_s\right)\right\|_\infty
\leq\varepsilon_a,\qquad \varepsilon_a=0.001\ \mathrm{m}.
\tag{28}
$$

Đồng thời giữ một marker witness gần đất. Không khóa XY mọi marker và
không khóa toàn bộ góc quay bàn chân trong pass cuối, do đó chân được quay
quanh tâm neo. Các giới hạn vận tốc marker và chống va chạm vẫn hạn chế mức
quay thực hiện được. Neo được bỏ khi lịch không còn yêu cầu tiếp xúc; lần
chạm đất sau được chốt từ FK thực, không kéo lại neo cũ.

Để hạn chế nhảy chân, với từng marker áp dụng:

$$
\|p_i(q_t)-p_i(q_{t-1})\|_2
\leq\|p_i(q_t^O)-p_i(q_{t-1}^O)\|_2+v_m\Delta t,
\quad v_m=0.75\ \mathrm{m/s}.
\tag{29}
$$

Solver dùng phiên bản tuyến tính hóa với 98% vế phải làm dự phòng sai số,
sau đó kiểm tra lại (29) bằng FK. Đây là giới hạn bổ sung so với chuyển động
Omni tại frame đó, không phải chặn toàn bộ tốc độ bàn chân ở 0.75 m/s.

## 7. Kiểm chứng nghiệm, cập nhật và xử lý thất bại

Mỗi nghiệm SOCP được chuyển về pose hợp lệ, chuẩn hóa quaternion và kiểm
tra bằng FK cho góc khớp, tự va chạm, neo và tốc độ. Bản `omni_height` hiện
không dùng residual chống xuyên môi trường sau FK để loại nghiệm; bất đẳng
thức chống xuyên 1 mm trong SOCP vẫn giữ nguyên. Vì vậy nghiệm được chấp
nhận không được hiểu là đã vượt qua kiểm chứng chống xuyên phi tuyến độc lập.
Các iterate qua những kiểm tra còn bật được chọn theo loss. Kiểm tra neo dùng
dung sai FK hiện có bằng $1.1\varepsilon_a$.

Trong pass cuối, phần ngân sách còn lại có thể dùng để khôi phục khả thi:
solver tìm pose gần một iterate tham chiếu nhất dưới cùng các ràng buộc,
thay vì tiếp tục tối ưu toàn bộ loss (16):

$$
\min_{\delta q}\left\|10^3\left(q^+-q^{restore}\right)\right\|_2^2.
\tag{30}
$$

Hệ số $10^3$ cải thiện thang số; không nới các ràng buộc. Nghiệm thử phải
qua kiểm tra FK trước khi commit. Khi hết ngân sách, có thể giữ nghiệm khả
thi tốt nhất dù chưa đạt đúng planned foot hoặc chưa đưa CoM hoàn toàn vào
hull. Sai lệch còn lại được lưu, không được xem là đã hội tụ.

Nếu lượt IK cuối không có iterate hợp lệ, thử các pose cùng frame từ Omni
sơ bộ và planner; chỉ nhận fallback qua kiểm tra neo/tốc độ của executor.
Nếu vẫn không có pose phù hợp, dừng, lưu prefix đã chấp nhận và chẩn đoán
`_balance_failed.npz`. Không tự chép pose frame trước để tiếp tục. Cơ chế
rollback của ứng viên planner và cơ chế dừng của pass cuối là hai trường
hợp khác nhau.

Sau toàn bộ hiệu chỉnh, tính lại CoM và hull bằng FK của kết quả:

$$
C_{t,s}^{out}=C_{t,s}^{O}\land[h_s(q_t)\leq0.020],
\qquad \mathcal H_t^{out}=\mathcal H(q_t,C_t^{out}).
\tag{31}
$$

Output lưu riêng lịch gốc, lịch planning, tiếp xúc FK phục vụ neo và lịch
hull cuối. Viser dùng lịch hull cuối cùng ngưỡng 20 mm, kiểm tra lại khi nội
suy; không lọc hull bằng ngưỡng neo 3 mm.

## 8. Phạm vi đánh giá và tham số

Tiêu chí chính là $d(c(q_t),\mathcal H_t^{out})$, kèm lỗi tracking chân, drift
neo, vận tốc marker và vi phạm ràng buộc. Trên tập frame có hull hợp lệ
$\mathcal V$, có thể báo cáo:

$$
\overline d=\frac{1}{|\mathcal V|}\sum_{t\in\mathcal V}d_t,
\qquad
P_{in}=\frac{1}{|\mathcal V|}\sum_{t\in\mathcal V}\mathbb I[d_t\leq\varepsilon_c].
\tag{32}
$$

Cần báo cáo cả tỷ lệ frame có hull; không gán $d_t=0$ cho frame thiếu hull.
Khi so sánh với Omni, dùng cùng quy tắc marker, lịch và ngưỡng độ cao cho
hai motion và nêu rõ tập frame được so sánh. Các chỉ số trong (32) là đề
xuất báo cáo, không phải kết quả thực nghiệm đã được chứng minh trong tài
liệu này.

| Thành phần | Giá trị mặc định của script |
|---|---:|
| Ngưỡng dịch XY mũi chân nguồn | 0.01 m/frame |
| Độ cao đế chân để tạo hull | 0.020 m |
| Sai lệch CoM để kích hoạt / dừng tìm hình học | 0.001 m |
| Bán kính dịch touchdown | 0.30 m |
| Dịch tích lũy chân ưu tiên / chân còn lại trong pha hai chân | 0.60 / 0.30 m |
| Trust region tìm chân / bước sai phân | 0.05 / 0.001 m |
| Ngân sách touchdown / pha hai chân | 10 lượt hình học / 10 attempts |
| Cửa sổ mục tiêu tiếp cận touchdown | 10 frame |
| Ngân sách IK pass cuối | tối đa 10 lượt giải/frame, dùng chung giữa các seed |
| $w_o$, trọng số tâm hull, $\lambda_s$ | 10, 0, 0.001 |
| $w_f$, $w_v$, $w_a$ | 300, 0.5, 1 |
| $(w_j,w_b,w_r)$ | $(0.5,1,0.5)$ |
| $(s_j,s_b,s_r)$ | $(4,0.75,2)$; dùng để chuẩn hóa phạt mềm |
| $v_{corr}$, $v_m$ | 0.75 m/s |
| Dung sai neo XY / ngưỡng witness đất | 1 mm / 3 mm |

Ngân sách 10 lượt của planner và của IK là **ngân sách riêng**. Planner có
thể thử IK nhiều frame trong một đoạn ứng viên; pass thực thi cuối mới đi
tuần tự từng frame. Toàn pipeline không phải một bài toán chỉ giải tổng
cộng 10 lần và không phải thuật toán online hoàn toàn.

Phương pháp hiện tại nhằm cải thiện **bao chứa CoM theo hình học** và tính
khả thi động học. CoM nằm trong hull không đủ chứng minh cân bằng động;
code này không tối ưu lực tiếp xúc, ma sát, ZMP hay phương trình động lực
học toàn thân. Ngưỡng gần đất 20 mm cũng không chứng nhận chân chịu tải.

## 9. Ánh xạ sang triển khai

| Khối | File / hàm chính |
|---|---|
| Chạy hai stage tách biệt | `examples/robot_retarget_smooth_legs.py::run` |
| Lượt Omni gốc | `src/omni_original_stage.py::OriginalOmniStage` |
| Điều kiện tiếp xúc nguồn | `src/utils.py::extract_foot_sticking_sequence_velocity` |
| Biến thể 20 mm | `src/balance_omni_height.py::OmniHeightRetargeter` |
| Tìm chân touchdown | `src/balance_com_hull.py::find_foot_shift` |
| Hai chân, hướng tiến và góc lệch | `src/balance_com_hull_forward_center.py` |
| Quỹ đạo phần bù bậc 5 | `src/balance_smooth_leg_trajectory.py::plan_leg_paths` |
| Seed và phạt mềm | `src/balance_adaptive_contact.py` |
| Thực thi, chốt neo và nối phần bù | `src/balance_contact_transition.py::refine_contact_transitions` |
| SOCP IK và kiểm tra FK | `src/interaction_mesh_retargeter.py` |
| Vẽ CoM và hull hiện tại | `src/motion_overlay.py` |
