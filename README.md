# segcert-lab — Chứng nhận mức tăng hiệu năng phân đoạn khi đổi trọng số benchmark

Mô phỏng chính xác bài báo **Trong Cuong Tran, Binh Minh Tran,
"Certifying Segmentation Performance Gains Under Benchmark Reweighting"**
(arXiv:2612.28719, nộp 17/12/2026).

Hai mô hình, `K` lớp, `n` đơn vị (ảnh/recording) với số pixel giao/hợp
`t_jk, u_jk` theo từng đơn vị. Với trọng số dương dùng chung `w`:

```
R_jk(w) = (t_jk·w)/(u_jk·w),   F(w) = (100/K)·Σ_k (R_0k(w) − R_1k(w))
D = F(1),                      B_Λ = min_{w∈[1,Λ]^n} F(w)
```

`Λ` là *cap*: một đơn vị được nặng tối đa gấp `Λ` lần đơn vị khác.
Câu hỏi của bài báo: mức dẫn `D` còn giữ được bao nhiêu điểm phần trăm
dưới **mọi** cách đổi thành phần benchmark trong cap — và chứng minh
được điều đó bằng một cận dưới kiểm chứng được, thay vì chỉ tìm một
phản ví dụ. Trên Cityscapes/MUSES/Foggy Driving, cap gấp đôi cho phép
40/135 cặp xếp hạng đảo ngược; giữ nguyên tỉ lệ nhóm vẫn còn 39 lần
đảo, trong khi chỉ đổi trọng số nhóm chỉ có 6 (số liệu tác giả công
bố, chưa tự tái lập ở đây — lab này dùng panel tổng hợp có seed).

## Cài đặt những gì

Chính xác tuyệt đối bằng `Fraction` (thư viện chuẩn thuần):

- `F(w)`, gradient tại trọng số đều, điểm đơn vị `p_i = D + n·g_i`,
  điểm/threshold bậc nhất *Linear* (công thức (5)), khoảng tỉ lệ của
  một tập con dưới cap.
- **Proposition 2**: hai so sánh hai ảnh có cùng ma trận gộp, cùng
  gradient mọi lớp/mô hình, nhưng threshold đảo hạng khác nhau —
  tái lập tuyệt đối bảng của bài báo (xem dưới).
- **Cận bậc hai paired** (Mục 4.2): khai triển đúng (10) trừ hai thay
  đổi tỉ số trong từng lớp trước khi chặn, trần hệ số tích, thang hàng
  hữu tỉ `c = (3/2)^e` (mọi hàng bình phương `W` đều hữu tỉ), đường
  chéo Gershgorin `E` với `E − WᵀW ⪰ 0`, minorant tách biến của
  Lemma 1 dạng (6) — cho cả hàng *paired* lẫn hàng *separate* (chặn
  từng mô hình riêng, mất triệt tiêu).
- **Theorem 1**: profile dùng lại một fit cho mọi cap
  `Q_A(ρ) = c₀ − c₁ρ − c₂ρ²`, so sánh căn giữa (centring) với neo tại
  mặt dưới, khoảng hữu tỉ cho hệ số chứng nhận được bằng chia đôi dấu
  (không làm tròn căn).
- **Theorem 2**: trần retuning `T(s) = min H_s` tính chính xác bằng
  liệt kê active-set (3ⁿ hệ tuyến tính hữu tỉ, `H_s` lồi), đẳng thức
  `min_z P_{y*}(z) = min H_s` tại `y* = argmin H_s`, công thức khe hở
  `max_z ∇H_s(y)·(y−z)` cho translation bất kỳ.
- Hạn chế nhóm: trọng số chỉ theo nhóm (gộp đếm chính xác), đỉnh của
  đa diện giữ nguyên tỉ lệ nhóm (liệt kê + giải hữu tỉ, sàng lọc float).

Ghi rõ là số học (numeric): bao đóng `B_Λ` bằng branch-and-bound mà
cận nút là cận paired refit tại tâm hộp trong float — đầu trên luôn là
`F` tại một vectơ trọng số khả thi tính chính xác; percentile bootstrap
là Monte Carlo float.

## Phát hiện chính (benchmark 15 bảng, ~52 giây; 31 test, ~3 giây)

- **Proposition 2 khớp tuyệt đối**: `h=18`: `D=400/279`,
  `Λ_lin=41/21`, `Λ*_+=11/6`, `Λ*_-=19/9` (dấu tại cap 2 đã khác
  nhau: `F_+(1,2)=−0,212`, `F_-(1,2)=+0,087`); `h=14`: `D=400/99`,
  `Λ_lin=21`, `Λ*_+=6`, `Λ*_-=∞`. Gradient không quyết định nổi tính
  hữu hạn của threshold.
- **Paired thắng separate 30/30 cặp** (n=10, K=3, cap 2): chênh lệch
  cận trung bình **+0,311 điểm**, min +0,052. Mô hình giống hệt nhau:
  cận paired ≈ 0 đúng như lý thuyết triệt tiêu (bậc 1e-15).
- **Độ lỏng của chứng nhận**: `B₂ − cert` trung bình **0,869 điểm**
  (max 1,407) — một quadratic duy nhất + đường chéo Gershgorin còn xa
  giá trị thật; tối ưu translation `y` (leo tọa độ chính xác) lấy lại
  trung bình **+0,372 điểm** so với `y=0`.
- **Quyết định ba trạng thái** ở cap 2, skill sát nhau (0,705/0,695):
  16 protected / 22 reversed / **2 open** trên 40 cặp; cả 2 ca open
  đều thật ra protected theo bao đóng B&B — open là lỏng của chứng
  minh, không phải đảo hạng ẩn. Nâng yêu cầu lên τ=1/4 điểm: 13/24/3.
- **Linear lạc quan có hệ thống**: `Λ_lin` cao hơn trung điểm khoảng
  threshold thật trung bình **+1,9%** (min +0,1%, max +6,2%, 12 cặp)
  — màn lọc bậc nhất luôn đánh giá quá cao độ bền trong mẫu này.
- **Profile dùng lại**: với anchor `m·1` và `y=0`, `c₀ = D` **đúng
  tuyệt đối** (thuần nhất), không mất ~nửa độ sụt tại Λ=1 như fit của
  bài báo (0,41–0,53); nhưng hệ số chứng nhận được từ profile chỉ
  bằng trung bình **82%** hệ số refit từng cap. Centring so với neo
  mặt dưới tại Λ=1,5: trung bình +0,001, dao động −0,158…+0,138 —
  đúng như bài báo không khẳng định centring luôn thắng.
- **Trần retuning nằm đúng chỗ**: tại Λ=1,5 từ fit A=2, trung bình
  profile 5,175 ≤ trần Theorem 2 **5,370** ≤ B 5,504; trần còn cao
  hơn refit với `y=0` (5,243) vì refit chưa tối ưu `y`.
- **Nhóm**: panel 6 mô hình, 15 cặp — đảo hạng ở cap 2: không hạn chế
  3, chỉ trọng số nhóm 1, giữ nguyên tỉ lệ nhóm 2. Giữ tỉ lệ nhóm
  giữ lại phần lớn khả năng đảo, định tính như 39/40 so với 6 của
  bài báo.
- **Winner bền hơn thứ tự đầy đủ**: threshold Linear của winner so
  với cả trường 2,213 trong khi cặp kề nhau mong manh nhất là 1,020.
- Độ sụt `D − B₂` tính theo độ lệch chuẩn bootstrap `‖g‖₂` tăng theo
  cỡ panel: 0,72 / 1,01 / 1,36 tại n=6/12/24 — cap cố định dịch
  chuyển mức dẫn nhiều SD hơn trên panel lớn, như Mục 6.1 phân tích.
- Trong mẫu B&B (n=8), cực tiểu trên đỉnh đạt `B₂` trong cả 12 ca
  (khe hở < 2·10⁻⁴) và tìm kiếm dấu gradient của Mục 4.4 chạm đỉnh
  tối ưu — nhưng đây không phải định lý: `F` là tổng các tỉ số tuyến
  tính, cực tiểu trong miền vẫn có thể thấp hơn mọi đỉnh.

## Chạy

```bash
python3 -m unittest discover -s tests -v   # 31 test
python3 benchmarks/bench_segcert.py        # 15 bảng
```

## English summary

Exact-arithmetic simulation of Tran & Tran, *Certifying Segmentation
Performance Gains Under Benchmark Reweighting* (arXiv:2612.28719).
Pooled mIoU lead `F(w)` under a weight-ratio cap, the Linear screen,
Proposition 2's identical-gradient construction (reproduced exactly:
`Λ* = 11/6 vs 19/9` at `h=18`, `6 vs ∞` at `h=14`), the paired
quadratic certificate of Lemma 1 with rational square rows and a
Gershgorin diagonal, Theorem 1's reusable profile, and Theorem 2's
retuning ceiling by exact active-set enumeration. Paired beats
separate bounds on 30/30 synthetic pairs (+0.311 points on average);
the certificate slack against branch-and-bound enclosures of `B₂`
averages 0.869 points, of which translation optimisation recovers
0.372; the Linear threshold overestimates the true reversal factor by
~1.9% on average; fixed group shares retain most reversals while
group-only weights retain few. Standard library only; 31 tests,
15 benchmark tables.
