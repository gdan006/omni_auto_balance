# Giải thích cơ chế IK với độ dịch giảm dần từ bàn chân lên chân

Tài liệu này giải thích cơ chế đang được dùng trong pipeline `omni_height`,
bao gồm bản ngưỡng hull 10 mm. Các số liệu bên dưới là **ví dụ minh họa có
thể tính lại**, không phải kết quả đo tại một frame cụ thể của motion dance.
Không có thay đổi code thuật toán trong tài liệu này.

## 1. Ý tưởng bằng lời

Giả sử thuật toán tìm vị trí chân nhận thấy bàn chân cần đặt về phía trước
thêm 12 cm so với vị trí Omni ban đầu. Nếu chỉ yêu cầu bàn chân đi thêm
12 cm nhưng giữ nguyên hoàn toàn các mục tiêu đầu gối, mắt cá và đùi, bộ
giải IK sẽ phải xử lý những yêu cầu có thể mâu thuẫn: bàn chân phải đi xa,
nhưng các bộ phận nối với bàn chân lại được yêu cầu giữ nguyên.

Cơ chế hiện tại giải quyết việc đó bằng cách sửa cả tập mục tiêu của chân.
Bàn chân nhận toàn bộ độ dịch. Các điểm ở phía trên nhận một phần nhỏ hơn:
mắt cá có thể nhận 80%, gối nhận 35%, đùi nhận 10%. Như vậy, các mục tiêu
ở phần thấp của chân cùng hướng tới vị trí chân mới, còn các mục tiêu gần
thân người thay đổi ít hơn. Robot có cơ hội thay đổi tư thế chân để đi đến
điểm đặt chân mới mà vẫn giữ nhiều đặc trưng của motion nguồn.

Điều cần phân biệt là: **độ dịch giảm dần được áp dụng cho các điểm mục tiêu
trước khi giải IK**. Code không tháo robot thành các bộ phận rồi dịch bàn
chân 12 cm, dịch cẳng chân 4 cm và ghép chúng lại. Robot vẫn là một chuỗi
động học có chiều dài xương cố định. IK phải tìm một cấu hình góc khớp hợp
lệ để toàn bộ chuỗi chân phù hợp nhất với các mục tiêu vừa sửa.

Vì vậy, nói chính xác hơn, đây là “phân bố phần bù vào các landmark của
chân, sau đó retarget bằng IK”, không phải một phép dịch trực tiếp hình học
của các link robot.

## 2. Độ dịch gốc được lấy từ đâu?

Tại frame $t$, từ các marker đế chân của Omni sơ bộ, lấy tâm bàn chân:

$$
\overline p_{t,s}^{O}=\frac{1}{|\mathcal F_s|}
\sum_{i\in\mathcal F_s}p_i(q_t^O).
\tag{1}
$$

Ở đây $s$ chỉ chân trái hoặc phải, $\mathcal F_s$ là tập marker của bàn chân,
$q_t^O$ là pose Omni ban đầu. Nếu tâm bàn chân mục tiêu tại frame hiện tại
là $\overline g_{t,s}$, phần bù cần thêm vào motion được tính bằng:

$$
\Delta p_{t,s}=\overline g_{t,s}-\overline p_{t,s}^{O}.
\tag{2}
$$

Cần chú ý rằng $\overline g_{t,s}$ không nhất thiết luôn là vị trí touchdown
cuối cùng. Trong lúc chân đang vung, nó là điểm mục tiêu **ở thời điểm hiện
tại** trên quỹ đạo nối tới vị trí touchdown. Nhờ vậy, code có thể đưa chân
đến vị trí mới dần dần trước khi chạm đất, thay vì để chân đặt ở vị trí Omni
cũ rồi mới kéo sang vị trí mới.

Ví dụ, vị trí Omni tại một frame là $(0.50,0.10,0.04)$ m, còn vị trí mục tiêu
ở frame đó là $(0.62,0.14,0.06)$ m. Khi ấy:

$$
\Delta p=(0.12,\ 0.04,\ 0.02)\ \mathrm m.
\tag{3}
$$

Điều đó có nghĩa là thêm 12 cm theo X, 4 cm theo Y và 2 cm theo Z **so với
motion Omni ở cùng frame**. Ví dụ Z dương minh họa một điểm trên đoạn vung
hoặc nối phần bù; không có nghĩa bàn chân mục tiêu tại touchdown phải nằm
cao hơn mặt đất 2 cm.

## 3. Chia phần bù lên các điểm chân như thế nào?

Với mỗi landmark nguồn $x_{t,j}$ thuộc chân $s$, code tạo mục tiêu mới:

$$
\widetilde x_{t,j}=x_{t,j}+\beta_j\Delta p_{t,s}.
\tag{4}
$$

$\beta_j$ là hệ số phân bố **biên độ dịch mục tiêu**. Đây không phải trọng
số loss. Ví dụ $\beta_j=0.35$ có nghĩa điểm đó nhận 35% độ dịch bàn chân,
không có nghĩa loss của điểm đó chỉ quan trọng bằng 35% loss bàn chân.

Các hệ số mặc định trong code:

| Nhóm landmark theo tên | Hệ số $\beta_j$ |
|---|---:|
| Tên chứa `toe` hoặc `foot` | 1.00 |
| Tên chứa `ankle`, thuộc chân được đánh dấu `moving` | 0.80 |
| Tên chứa `ankle`, thuộc chân còn lại | 1.00 |
| Tên chứa `knee`, hoặc tên là `LeftLeg` / `RightLeg` | 0.35 |
| Tên chứa `hip`, `thigh` hoặc `upleg` và thuộc một bên chân | 0.10 |
| Các điểm khác | 0.00 |

Các hệ số này được gán theo **tên và vai trò landmark**, không được tính tự
động từ khoảng cách Euclid tới bàn chân mới. Vì vậy “giảm dần từ dưới lên”
ở đây là một thiết kế theo nhóm điểm, không phải một hàm liên tục của chiều
dài chân. Chỉ những điểm có trong mapping của interaction mesh mới thực sự
nhận phần bù; code không tự sinh thêm điểm dọc xương cẳng chân hay đùi.

Với LAFAN, tên `LeftFoot` và `LeftToeBase` đều nhận hệ số 1.00,
`LeftLeg` nhận 0.35 và `LeftUpLeg` nhận 0.10, nếu các điểm đó có trong
mapping. Không nên mặc định rằng điểm được gọi theo giải phẫu là “mắt cá”
sẽ nhận 0.80: nếu tên LAFAN của nó là `LeftFoot`, nhánh code đang dùng sẽ
cho hệ số 1.00. Hệ số 0.80 dành cho landmark có tên chứa `ankle`.

Trong lượt thực thi cuối, tham số `moving` hiện được chọn là chân đầu tiên
có cờ mục tiêu mềm `soft=True`. Nếu cả hai chân đều có mục tiêu mềm, đây là
quy tắc chọn theo thứ tự mảng, không phải một phép tự nhận dạng chân vung.
Quy tắc đó chủ yếu ảnh hưởng nhánh hệ số mắt cá 0.80/1.00.

## 4. Ví dụ số: bàn chân dịch 12 cm, gối và đùi dịch bao nhiêu?

Dùng phần bù trong (3). Nếu một điểm bàn chân nhận hệ số 1.00, mục tiêu của
nó dịch thêm $(120,40,20)$ mm. Nếu một landmark mắt cá nhận hệ số 0.80,
mục tiêu mắt cá dịch thêm $(96,32,16)$ mm. Gối nhận 0.35 nên dịch thêm
$(42,14,7)$ mm. Đùi nhận 0.10 nên dịch thêm $(12,4,2)$ mm.

| Điểm mục tiêu | $\beta$ | Thêm X | Thêm Y | Thêm Z |
|---|---:|---:|---:|---:|
| Bàn chân / mũi chân | 1.00 | 120 mm | 40 mm | 20 mm |
| Mắt cá có tên `ankle`, thuộc `moving` | 0.80 | 96 mm | 32 mm | 16 mm |
| Gối | 0.35 | 42 mm | 14 mm | 7 mm |
| Hông/đùi thuộc bên chân | 0.10 | 12 mm | 4 mm | 2 mm |
| Thân, tay hoặc điểm không được chọn | 0.00 | 0 mm | 0 mm | 0 mm |

Nếu tọa độ nguồn của đầu gối là $(0.43,0.10,0.42)$ m, sau khi nhận phần bù:

$$
\widetilde x_{knee}=(0.43,0.10,0.42)+0.35(0.12,0.04,0.02)
=(0.472,0.114,0.427)\ \mathrm m.
\tag{5}
$$

Nếu điểm đùi ở $(0.36,0.10,0.78)$ m thì mục tiêu mới là:

$$
\widetilde x_{thigh}=(0.36,0.10,0.78)+0.10(0.12,0.04,0.02)
=(0.372,0.104,0.782)\ \mathrm m.
\tag{6}
$$

Bảng này mô tả điều được **yêu cầu** trước IK. Nó chưa khẳng định đầu gối
robot thực sự sẽ đi đúng 42 mm theo X. Nếu tư thế, chiều dài chân hoặc
collision không cho phép, IK có thể chỉ làm gần mục tiêu này. Khi đó bàn
chân, đầu gối và các điểm khác cùng được cân đối trong bài toán tối ưu.

## 5. Vì sao không dịch tất cả điểm cùng 12 cm?

Nếu mọi điểm từ bàn chân đến đùi đều nhận hệ số 1.00, ta đang yêu cầu gần
như cả chân tịnh tiến cùng một lượng. Điều này có thể kéo cả vùng hông hoặc
thân đi theo, mặc dù nhu cầu ban đầu chỉ là thay đổi vị trí đặt chân. Khi
chân còn lại đang neo, yêu cầu tịnh tiến toàn bộ có thể khó thỏa mãn hoặc
làm motion khác nguồn nhiều hơn.

Ở chiều ngược lại, nếu bàn chân nhận 1.00 nhưng mọi điểm phía trên đều
nhận 0, solver phải kéo bàn chân đi xa trong khi cố giữ nguyên mọi mục tiêu
ở trên. Tình huống này có thể tạo biến dạng mục tiêu rất mạnh ở đoạn thấp
của chân, hoặc buộc các khớp gần bàn chân phải thay đổi quá nhiều.

Việc dùng các mức 1.00 → 0.80 → 0.35 → 0.10 là cách phân bố yêu cầu dịch
lên cả chuỗi chân. Nó cho đầu gối và đùi một hướng thay đổi phù hợp với
mục tiêu bàn chân, nhưng giảm dần mức tác động khi tiến gần thân người.
Đây là một heuristic đặt mục tiêu. Các hệ số hiện tại chưa phải nghiệm của
một bài toán tối ưu để chứng minh rằng chúng là phân bố tốt nhất.

## 6. Giảm dần theo chiều cao khác với làm mượt theo thời gian

Có hai cơ chế khác nhau cùng hoạt động.

Cơ chế thứ nhất là **phân bố trong không gian**: tại cùng một frame, bàn
chân nhận nhiều độ dịch, gối nhận ít hơn, đùi nhận ít hơn nữa. Đó là vai trò
của $\beta_j$ trong (4).

Cơ chế thứ hai là **phân bố theo thời gian**: ở các frame đầu đoạn tiếp cận,
phần bù chân còn nhỏ; đến gần touchdown mới tăng dần tới giá trị cuối. Đó
là vai trò của quỹ đạo phần bù bậc 5. Không nên cộng ngay 12 cm ở frame đầu
rồi chỉ trông chờ các hệ số gối/đùi làm chuyển động mượt.

Trong trường hợp minh họa có vận tốc và gia tốc phần bù bằng 0 ở hai đầu,
đặt $u\in[0,1]$ là tiến độ thời gian:

$$
S(u)=10u^3-15u^4+6u^5,
\qquad \Delta p(u)=S(u)\Delta p_{end}.
\tag{7}
$$

Khi chỉ xét độ dịch cuối 120 mm theo X, ta có:

| Tiến độ đoạn nối | $S(u)$ | Mục tiêu chân: thêm X | Mục tiêu gối: thêm X | Mục tiêu đùi: thêm X |
|---|---:|---:|---:|---:|
| 0% | 0.000000 | 0.0000 mm | 0.0000 mm | 0.0000 mm |
| 10% | 0.008560 | 1.0272 mm | 0.3595 mm | 0.1027 mm |
| 25% | 0.103516 | 12.4219 mm | 4.3477 mm | 1.2422 mm |
| 50% | 0.500000 | 60.0000 mm | 21.0000 mm | 6.0000 mm |
| 75% | 0.896484 | 107.5781 mm | 37.6523 mm | 10.7578 mm |
| 90% | 0.991440 | 118.9728 mm | 41.6405 mm | 11.8973 mm |
| 100% | 1.000000 | 120.0000 mm | 42.0000 mm | 12.0000 mm |

Ở giữa đoạn nối, robot chưa được yêu cầu dịch bàn chân đủ 12 cm: yêu cầu
lúc đó mới là 6 cm. Đồng thời, mục tiêu gối mới thêm 2.1 cm và đùi mới thêm
0.6 cm. Vì vậy thay đổi không dồn vào một frame hoặc một khớp duy nhất.

Code thực tế dùng đa thức tổng quát:

$$
\Delta p(u)=\sum_{k=0}^{5}a_k u^k.
\tag{8}
$$

Các hệ số được chọn từ vị trí, vận tốc và gia tốc ở hai đầu. Do bàn chân
Omni ban đầu có thể đang chuyển động, không phải đoạn nối nào cũng đúng
bằng $S(u)$ trong (7). Ví dụ để bàn chân mục tiêu dừng theo XY ở touchdown,
vận tốc phần bù cuối cần triệt tiêu vận tốc Omni cuối, thay vì luôn bằng 0.
Bảng trên là một trường hợp dễ hiểu của cơ chế bậc 5, không phải công thức
cứng được áp cho mọi đoạn trong code.

Ngoài quỹ đạo này, lượt thực thi còn giới hạn độ thay đổi phần bù yêu cầu
mặc định ở mức 0.75 m/s. Tại 30 FPS, phần bù yêu cầu không đổi quá 25 mm
mỗi frame theo chuẩn vector XYZ. Nếu mức cần thay đổi lớn hơn, mục tiêu
hiện tại được kéo gần lại thay vì nhảy thẳng đến giá trị mới.

## 7. Các mục tiêu mới đi vào Omni như thế nào?

Sau khi tính các vector $\beta_j\Delta p$, code lấy một bản sao các đỉnh
nguồn của interaction mesh và cộng vector tương ứng vào các điểm chân.
Các điểm môi trường giữ nguyên. Từ tập điểm đã sửa, code dựng lại mesh,
adjacency và tọa độ Laplacian mục tiêu.

Điều này có nghĩa là các quan hệ hình học giữa bàn chân, gối, đùi và môi
trường đã được cập nhật **trước khi** solver tìm góc khớp. Omni không còn
được yêu cầu giữ nguyên quan hệ hình học của bàn chân ở chỗ cũ trong khi
một bộ IK khác kéo chân đi nơi khác.

Mục tiêu Laplacian mới có thể viết là:

$$
\ell^{target}=\operatorname{Lap}(\widetilde X,\mathcal A(\widetilde X)).
\tag{9}
$$

$\mathcal A$ là adjacency được dựng từ hình học đã sửa. Vì cấu trúc mesh
có thể thay đổi, đây không chỉ là cộng một vector vào loss cũ. Code thực sự
tạo mục tiêu từ bộ điểm mới. Motion người gốc vẫn được giữ lại, không bị
cộng phần bù tích lũy qua nhiều vòng rồi trôi dần khỏi dữ liệu ban đầu.

Trong lượt thực thi cuối, thứ tự xử lý là: **lấy phần bù frame hiện tại →
sửa mục tiêu nguồn của chân → dựng mục tiêu interaction mesh → giải IK cho
frame đó**. Pipeline tổng thể trước đó vẫn có lượt Omni sơ bộ và bước
planner thử ứng viên; mô tả trên nói về cách thực thi quỹ đạo chân cuối.

## 8. IK biến các mục tiêu đó thành góc khớp ra sao?

Ở mỗi iterate, solver biết cấu hình robot hiện tại $q^{(n)}$, vị trí marker
thực tính bằng FK và Jacobian của chúng. Với một bước thay đổi góc nhỏ
$\Delta q$, vị trí marker được xấp xỉ:

$$
p_i(q^{(n)}+\Delta q)\approx p_i(q^{(n)})+J_i^{(n)}\Delta q.
\tag{10}
$$

Sau đó tìm một vector $\Delta q$ dùng chung cho các mục tiêu và ràng buộc.
Các hạng chính liên quan trực tiếp đến cơ chế này gồm:

$$
E_{mesh}=\left\|W^{1/2}\left(
\ell(q^{(n)})+J_\ell^{(n)}\Delta q-\ell^{target}
\right)\right\|_2^2,
\tag{11}
$$

$$
E_{foot}=w_f\sum_{i\in\mathcal F_{soft}}
\left\|p_i(q^{(n)})+J_i^{(n)}\Delta q-g_{t,i}\right\|_2^2.
\tag{12}
$$

Độ dịch giảm dần tác động vào $E_{mesh}$ thông qua các điểm nguồn đã sửa;
$E_{foot}$ giúp các marker bàn chân bám mục tiêu XYZ trực tiếp. Trong script
hiện tại, $w_f=300$. Đầu gối và đùi không có các hạng bám vị trí độc lập
với trọng số 0.35 và 0.10; hai con số đó chỉ dùng khi xây mục tiêu nguồn.

Ví dụ với một marker bàn chân, nếu sai số còn 10 mm thì đóng góp của hạng
bám chân là $300(0.01)^2=0.03$. Nếu giảm sai số còn 2 mm, đóng góp giảm
xuống $300(0.002)^2=0.0012$. Các giá trị này minh họa thang số của một hạng
loss, chưa phải toàn bộ objective của frame.

Solver còn cân đối với loss Omni, độ mượt, phạt mềm phần bù và các giới hạn
vật lý. Khi muốn đưa bàn chân tới mục tiêu, solver có thể đổi đồng thời góc
hông, gối, mắt cá và các bậc tự do khác được mở. Không có thứ tự bắt buộc
“giải bàn chân xong mới giải đầu gối”. Trong mỗi lượt giải, các biến khớp
được tìm cùng nhau.

## 9. Ví dụ IK hai đoạn chân: mục tiêu và chuyển động thực khác nhau

Để nhìn rõ sự khác nhau, xét một mô hình minh họa đơn giản trong mặt phẳng
XZ. Cố định hông tại gốc, đùi dài 0.4 m và cẳng chân dài 0.4 m. Ban đầu góc
đùi là $\theta_1=30^\circ$ và góc tương đối của gối là
$\theta_2=-60^\circ$. Vị trí đầu gối và bàn chân là:

$$
p_K=\begin{bmatrix}0.4\cos\theta_1\\0.4\sin\theta_1\end{bmatrix},
\quad
p_F=p_K+\begin{bmatrix}0.4\cos(\theta_1+\theta_2)\\
0.4\sin(\theta_1+\theta_2)\end{bmatrix}.
\tag{13}
$$

Tại tư thế này, $p_K\approx(0.34641,0.20)$ m và
$p_F\approx(0.69282,0)$ m. Giả sử muốn bàn chân thêm 10 mm theo X và 5 mm
theo Z. Theo cơ chế phân bố, mục tiêu gối sẽ thêm 3.5 mm theo X và 1.75 mm
theo Z.

Jacobian của bàn chân tại tư thế ban đầu là:

$$
J_F=\begin{bmatrix}0&0.2\\0.69282&0.34641\end{bmatrix}
\quad\mathrm{m/rad}.
\tag{14}
$$

Nếu trong ví dụ đơn giản này ta chỉ giải để bàn chân bám đúng bước dịch
tuyến tính, ta thu được:

$$
J_F\Delta\theta=
\begin{bmatrix}0.010\\0.005\end{bmatrix},
\qquad
\Delta\theta\approx
\begin{bmatrix}-0.017783\\0.050000\end{bmatrix}\ \mathrm{rad}
=
\begin{bmatrix}-1.0189\\2.8648\end{bmatrix}^{\circ}.
\tag{15}
$$

Tính lại FK phi tuyến sau bước này, bàn chân dịch khoảng $(9.764,5.071)$ mm,
khá gần yêu cầu $(10,5)$ mm. Nhưng đầu gối thực dịch khoảng
$(3.502,-6.192)$ mm, khác mục tiêu gối $(3.5,1.75)$ mm.

Điều này không phải do hệ số 0.35 tính sai. Với hông bị cố định, chỉ có hai
góc và chiều dài hai đoạn không đổi, yêu cầu bàn chân cụ thể đã gần như xác
định cách đầu gối phải di chuyển. Không thể tùy ý đặt cả bàn chân lẫn gối
ở mọi tọa độ mong muốn cùng lúc.

Trong code thật, bài toán có nhiều bậc tự do hơn và có cả loss interaction
mesh nên sẽ cân đối khác với bài toán chỉ bám bàn chân của ví dụ này. Tuy
vậy, nguyên tắc vẫn giữ nguyên: **35% là vị trí gối mong muốn trước IK;
chuyển động gối thực được quyết định bởi nghiệm động học và các ràng buộc**.
IK không làm xương co giãn để buộc mọi điểm phải dịch đúng tỷ lệ đó.

## 10. Chân trụ được xử lý thế nào?

Chân trụ không nhận đơn giản một tỷ lệ nhỏ của độ dịch chân đang vung. Nó
có phần bù riêng, tính từ vị trí neo đã chấp nhận và vị trí Omni tại frame
hiện tại. Mục đích là sửa tham chiếu để chân trụ tiếp tục đứng ở vị trí đã
đặt, dù motion Omni ban đầu có thể kéo nó về một vị trí khác.

Ví dụ tâm chân trụ đang neo tại $(0.50,-0.10)$ m, nhưng tâm chân trụ của
Omni ở frame hiện tại là $(0.53,-0.11)$ m. Phần bù XY riêng của chân này là:

$$
\Delta p_{stance}^{xy}=(-0.03,0.01)\ \mathrm m.
\tag{16}
$$

Mục tiêu bàn chân nguồn được dịch $(-30,10)$ mm để phù hợp với neo. Gối
nguồn phía đó nhận $(-10.5,3.5)$ mm, còn đùi nhận $(-3,1)$ mm. Với landmark
mắt cá thuộc chân không được đánh dấu `moving`, code dùng hệ số 1.00 để
bàn chân và mắt cá cùng tịnh tiến tham chiếu.

Điều này **không có nghĩa bàn chân trụ thực dịch lùi 30 mm**. Vị trí neo là
ràng buộc riêng trên tâm XY của bàn chân robot:

$$
\|\pi_{xy}(\overline p_{stance}(q_t))-a_{stance}^{xy}\|_\infty
\leq0.001\ \mathrm m.
\tag{17}
$$

Phần bù nguồn giúp mục tiêu không kéo chân về vị trí Omni cũ; ràng buộc neo
giữ bàn chân thực ở vị trí đã đặt trong dung sai cho phép. Các điểm phía
trên vẫn có thể thay đổi khi giải IK. Bản hiện tại không khóa mọi marker XY
của bàn chân hoặc khóa cứng góc quay, nên chân có thể quay tại chỗ quanh
tâm neo nếu các ràng buộc khác cho phép. Neo còn giữ một điểm witness gần
mặt đất.

## 11. Vì sao chuyển động thường mượt hơn và vẫn có thể thất bại?

Cơ chế này hỗ trợ độ mượt theo ba cách. Thứ nhất, nó sửa các mục tiêu chân
một cách có phân bố, tránh chỉ kéo riêng bàn chân. Thứ hai, phần bù được
đưa vào dần qua quỹ đạo bậc 5, tránh đổi mục tiêu trong một frame. Thứ ba,
IK phạt thay đổi nhanh của phần bù khớp giữa các frame.

Với $\epsilon_t=q_{t,leg}-q^O_{t,leg}$ là phần bù cấu hình các khớp chân,
hạng mượt hiện có là:

$$
E_{smooth,leg}=w_v\|\epsilon_t-\epsilon_{t-1}\|_2^2+
 w_a\|\epsilon_t-2\epsilon_{t-1}+\epsilon_{t-2}\|_2^2.
\tag{18}
$$

Ví dụ ở một khớp, phần bù hai frame trước là 0.010 rad rồi 0.012 rad. Nếu
frame mới chọn 0.014 rad thì sai phân bậc hai bằng 0: tốc độ phần bù được
giữ đều. Nếu nhảy lên 0.040 rad thì sai phân bậc nhất là 0.028 rad và bậc
hai là 0.026 rad, tạo phạt lớn hơn. Hạng này tác động lên khớp chân; các
hạng mềm cho root và khớp khác trong executor vẫn được giữ riêng.

Dù vậy, hệ số giảm dần không bảo đảm tìm được nghiệm. Vị trí bàn chân mới
có thể ngoài tầm với, hai chân có thể cần đi xuyên nhau, hoặc bước cập nhật
cần thiết vượt trust region và giới hạn vận tốc. Mục tiêu nguồn đã sửa cũng
có thể không đồng thời khớp được mọi chiều dài link của robot.

Vì thế, sau mỗi nghiệm, code vẫn kiểm tra những điều kiện đang được bật
như góc khớp, tự va chạm, neo chân và tốc độ. Bản `omni_height` hiện giữ bất
đẳng thức chống xuyên đất của Omni trong SOCP nhưng đã bỏ bước loại nghiệm
riêng theo residual chống xuyên môi trường sau FK. Không được hiểu phần
bù giảm dần là một cơ chế tự bảo đảm mọi điều kiện vật lý hoặc cân bằng động.

## 12. Đọc flow ngắn gọn sau khi đã hiểu cơ chế

1. Từ planned foot và quỹ đạo tiếp cận, lấy mục tiêu bàn chân tại frame hiện tại.
2. So với bàn chân Omni cùng frame để tính phần bù XYZ của từng chân.
3. Nhân phần bù đó với các hệ số theo landmark chân.
4. Cộng vào bản sao các điểm nguồn, dựng lại interaction mesh mục tiêu.
5. Giải IK chung cho cấu hình robot, đồng thời bám chân, giữ neo và đáp ứng các ràng buộc.
6. Dùng FK kiểm tra pose được tính; nếu chấp nhận, lưu pose và phần bù thực cho frame kế tiếp.

Các hàm trực tiếp liên quan:

| Nội dung | File / hàm |
|---|---|
| Hệ số phần bù XY | `src/balance_com_hull_double_support.py::graded_leg_offsets` |
| Thêm phần bù Z | `src/balance_contact_transition.py::graded_xyz_offsets` |
| Quỹ đạo tiếp cận bậc 5 | `src/balance_smooth_leg_trajectory.py::plan_leg_paths` |
| Nối/trả phần bù, giữ neo và xử lý từng frame | `src/balance_contact_transition.py::refine_contact_transitions` |
| Sửa source và dựng lại mesh | `src/interaction_mesh_retargeter.py::SourceBalanceContext.target_point_offsets` |
| Mượt phần bù khớp chân | `src/balance_smooth_leg_trajectory.py::LegCorrectionTarget` |
| Solver IK | `src/interaction_mesh_retargeter.py::solve_single_iteration` |

Để hiểu phần này bằng một câu: ta làm cho **bộ mục tiêu nguồn của cả chân
cùng hướng tới bước chân mới với biên độ giảm dần lên phía trên**, sau đó
để IK tìm cấu hình robot khả thi phù hợp nhất với bộ mục tiêu đó.
