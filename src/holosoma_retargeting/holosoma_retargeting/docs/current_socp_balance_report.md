# Flow thuật toán hiện tại: SOCP tìm chân → dịch source → Omni IK

Nhánh chạy: `robot_retarget_socp_leg10.py`. Các giá trị dưới đây theo bản test sprint `1000_best_feasible`; không phải joint IK–SOCP.

## 1. Chuẩn bị motion người và lịch tiếp xúc

Ánh xạ motion người sang robot, chuẩn bị interaction mesh và xác định chân trụ/chân vung, thời điểm touchdown $T$. Tương lai chỉ dùng làm tham chiếu dự đoán, không giải IK trước.

Vị trí chân mới là vị trí tham chiếu từ người cộng độ dịch XY:

$$
p^{\mathrm{new}}=p^0+s,\qquad s=(s_x,s_y).
$$

## 2. Kiểm tra pha tiếp xúc và cửa sổ tìm chân

- Không có chân tiếp xúc: chạy Omni gốc, bỏ balance.
- Vừa tiếp đất sau pha bay: chốt neo chân thực tế rồi tiếp tục ở frame sau.
- Chỉ tìm chân khi chân kế tiếp đang vung và còn tối đa 10 frame tới touchdown:

$$
1\le T-t\le10.
$$

Ngoài cửa sổ này, không tìm bước mới; vẫn thực thi plan đã có.

## 3. Tính XCoM và kiểm tra ngưỡng

Dùng CoM robot đã commit gần nhất, thường là frame $k=t-1$. Tính vận tốc từ lịch sử robot:

$$
v_k=\frac{3c_k-4c_{k-1}+c_{k-2}}{2\Delta t},\qquad
\xi_k=c_{xy,k}+\frac{v_{xy,k}}{\sqrt{g/(c_{z,k}-z_g)}}.
$$

Frame đầu dùng $v_0=0$; frame 1 dùng sai phân một phía.

Tạo hull $P_t$ từ **chân đang tiếp xúc**, co biên 5 mm. Nới miền XCoM ra ngoài hull 10 cm:

$$
d_t=\max\left(0,\operatorname{dist}(\xi_k,P_t)-0.10\right).
$$

Chỉ mở vòng tìm chân nếu $d_t>0.01\,\mathrm m$. Nếu không, giữ plan hiện có và chuyển tới bước 6.

## 4. Dùng VHIP dự đoán DCM tại touchdown

Lấy proxy CoM từ motion người, dùng trọng số khối lượng robot:

$$
c^H_t=\sum_i w_i x^H_{i,t},\qquad \sum_iw_i=1.
$$

Khớp lookahead với vị trí và vận tốc robot hiện tại:

$$
\hat c(\tau)=c_k+c^H(k\Delta t+\tau)-c^H_k
+\tau e^{-\tau/0.2}(v_k-v^H_k).
$$

Từ quỹ đạo này, tính tham số VHIP và ZMP suy ra:

$$
\lambda=\frac{g+\ddot{\hat c}_z}{\hat c_z-z_g},\qquad
u=\hat c_{xy}-\frac{\ddot{\hat c}_{xy}}{\lambda}.
$$

Tích phân ngược tần số rồi tích phân tiến DCM để thu được $\hat\xi_T$:

$$
\dot\omega=\omega^2-\lambda,\quad \omega(T)=\sqrt{\lambda(T)},
$$

$$
\xi(k)=c_{xy,k}+\frac{v_{xy,k}}{\omega(k)},\qquad
\dot\xi=\frac{\lambda}{\omega}(\xi-u).
$$

Yêu cầu độ cao dương và $g+\ddot{\hat c}_z>0$. Nếu khoảng dự đoán đi qua pha bay, bỏ tìm chân bằng VHIP ở frame đó.

## 5. SOCP tìm độ dịch chân $s$

Với $P_{\mathrm{next}}(s)$ là footprint an toàn của **chân sắp đặt**, tính khoảng cách DCM dự đoán ngoài miền nới 10 cm:

$$
d(s)=\max\left(0,\operatorname{dist}(\hat\xi_T,P_{\mathrm{next}}(s))-0.10\right).
$$

Tìm vị trí giảm sai lệch, đồng thời tránh dịch chân quá nhiều:

$$
s^*=\arg\min_s\left[w_b d(s)^2+w_p\|s\|_2^2\right].
$$

Ở mỗi vòng $n$, tuyến tính hóa vector sai lệch $r$, với $\|r(s)\|=d(s)$, rồi giải SOCP:

$$
r(s_n+\delta s)\approx r(s_n)+J_n\delta s,
$$

$$
\min_{\delta s}\;
 w_b\|r(s_n)+J_n\delta s\|_2^2
 +w_p\|s_n+\delta s\|_2^2.
$$

Jacobian tính bằng sai phân hữu hạn. Các ràng buộc chính:

$$
\|s\|_2\le0.20\,\mathrm m,\qquad
\|p^0+s-c^{\mathrm{seed}}_{xy}(T)\|_2\le0.65\,\mathrm m,
$$

$$
\|f_j(s)-f_{j-1}(s)\|_2\le3\Delta t,\qquad
\|\delta s\|_2\le R_n.
$$

$f_j(s)$ là vị trí marker chân theo quỹ đạo ứng viên. Tâm kiểm tra tầm với lấy từ CoM seed/preview tại touchdown, chưa phải CoM của tư thế tương lai đã giải IK.

Đánh giá lại ứng viên bằng hàm phi tuyến; không cải thiện thì thu nhỏ bước. Tối đa **10 vòng**, giữ ứng viên khả thi tốt nhất. Không có ứng viên thì giữ plan cũ. **Bước này chưa giải IK cho ứng viên chân.**

## 6. Cộng độ dịch vào source trước Omni IK

Trong 10 frame cuối, tăng dần độ dịch của plan:

$$
\alpha_t=\operatorname{clip}\left(\frac{t-(T-10)+1}{10},0,1\right),
$$

$$
x'_{i,t}=x^H_{i,t}+\beta_i\alpha_t[s_x,s_y,0]^\top.
$$

Trọng số điểm chân vung: toe $1$, ankle/foot $0.8$, knee $0.35$, hip $0$. Các điểm trong chân trụ được dịch ít; tâm bàn chân trụ vẫn bị giữ tại neo.

Dựng lại interaction mesh từ source đã dịch rồi giải **một bài toán Omni IK của frame hiện tại**, gồm nhiều vòng vi phân:

$$
\min_{\delta q}\;
E_{\mathrm{mesh}}(q_n+\delta q;x')
+E_{\mathrm{reg}}+E_{\mathrm{smooth}}+E_{\mathrm{nominal}}
+w_f E_{\mathrm{foot},xy}.
$$

Bản test dùng $w_f=300$. Giữ các ràng buộc gốc của Omni về khớp, hình học và bước IK; bổ sung neo tâm chân trụ và độ cao đế chân. Chân mới bám XY mềm, không bắt buộc tới chính xác planned. Chân trụ được quay trong cửa sổ marker, nhưng không bỏ neo tâm.

## 7. Giữ nghiệm IK khả thi tốt nhất và commit

Sau mỗi vòng IK, tính FK và kiểm tra tâm/độ cao chân trụ cùng độ cao chân touchdown:

$$
q_{\mathrm{best}}
=\arg\min_{q_n\in\mathcal A_t}E^{\mathrm{solver}}_n,
$$

trong đó $\mathcal A_t$ gồm các nghiệm hữu hạn, solver chấp nhận và đạt kiểm tra neo với sai số tối đa khoảng **1,1 mm**. Cost dùng để xếp hạng là objective solver của từng vòng tuyến tính hóa.

Vòng sau lỗi hoặc hết ngân sách thì giữ $q_{\mathrm{best}}$ của **frame hiện tại**. Không có nghiệm đạt thì fallback hiện tại vẫn là:

$$
q_t=q_{t-1}.
$$

Đây là nguyên nhân các đoạn đứng hình còn tồn tại. Khi touchdown thành công, chốt neo bằng chân FK thực tế, giữ offset trong pha trụ và chuyển frame tiếp theo.

## 8. Giới hạn cần nhớ

- Capture loss trước IK giảm chưa bảo đảm XCoM sau IK giảm; hai stage hiện còn tách nhau.
- ZMP được dùng trong VHIP và chẩn đoán, chưa có ràng buộc cứng riêng bảo đảm ZMP sau IK nằm trong hull.
- Hull dùng cho gate là chân tiếp xúc; loss tìm chân dùng footprint kế tiếp. Đồ thị hiện so với hull **hai chân chiếu XY**, kể cả chân vung.
- Test sprint 1.000 frame còn **70 frame đứng hình**. Tỷ lệ XCoM ngoài hull giảm từ **48,8% xuống 36,0%**, nhưng khoảng cách trung bình tăng từ **15,55 lên 16,70 cm**.
- Buffer hiện là **10 cm**. Nới buffer lên 30 cm sẽ làm gate ít kích hoạt hơn; mở **miền tìm kiếm chân** lên 30 cm là một thay đổi khác, chưa áp dụng.
