# Sai lệch so với bản đăng ký trước ds007216

Bản đăng ký `predictions_ds007216.md` đã khoá (`predictions_ds007216.lock`) và không sửa. Các sai lệch được ghi ở đây theo thứ tự thời gian.

## S1 (12/12/2026): tinh chỉnh bộ tối ưu của fit gộp

**Phát hiện.** Lần chạy `fit` → `boot` đầu tiên trượt cổng D2.
- Vế RMSE/SE đạt: 3/4 tham số chính nằm trong [0,5; 2], chỉ alpha = 4,27 nằm ngoài.
- Vế profile đơn mốt trượt: cả ba profile k_inh, k_int, k_d đều răng cưa.

Nhiều điểm trên profile có log-likelihood cao hơn chính MLE của fit gộp:
- MLE: −12124,5.
- Profile k_d có điểm −12115,5; profile k_inh có điểm −12116,0.

Một điểm profile chỉ tối ưu trên ít tham số hơn, nên không thể vượt MLE thật. Vậy bộ tối ưu đã dừng ở cực đại địa phương. Profile răng cưa và D2 trượt là hệ quả của việc này, chưa phải tính chất của mô hình hay dữ liệu.

**Thay đổi.** Thêm `refine_rounds = 3` cho ds007216 (`model/realdata.run_fit`).
- Nếu một điểm profile vượt MLE hơn 0,5 đơn vị log-lik, fit lại cả 10 tham số, khởi đầu từ điểm đó và từ MLE cũ, rồi giữ kết quả tốt hơn và tính lại profile.
- Lặp tối đa 3 lần.
- Nhật ký các vòng nằm ở `fit_results.json["refine"]`.

Dữ liệu, đặc trưng, tiêu chí giữ phiên, ngưỡng của các cổng và các giả thuyết đều giữ nguyên. Hai bộ ds001787 và OSF 3uszv không bị ảnh hưởng (mặc định `refine_rounds = 0`).

**Báo cáo.**
- Kết quả D2 của lần đầu (trượt) vẫn được báo cáo, kèm lý do ở trên.
- Kết quả sau tinh chỉnh được báo cáo như phân tích chính, có ghi rõ là sai lệch.
- Nếu sau 3 vòng profile vẫn vượt MLE, hoặc D2 vẫn trượt, thì áp dụng K4: báo cáo như kết quả âm.
- Bản ghi D2 của lần đầu được lưu lại ở `outputs/gates/D2_run1.json`.

## S1, bổ sung (13/12/2026): nguyên nhân thật và kết quả lần chạy lại

**Nguyên nhân thật không nằm ở bộ tối ưu mà ở bước rời rạc hoá.**
- Ba lượt của một buổi được nối bằng khoảng trống 60 phút.
- Với khoảng này, cách tính hiệp phương sai nhiễu của Van Loan (`bqi/dmn_ode.discretize`) bị tràn số khi tốc độ × bước lên vài trăm (tốc độ trên khoảng 5 phút⁻¹).
- Khi tràn, log-likelihood của cả vùng đó bị trả về −inf, nên bộ tối ưu không đi vào vùng này và dừng gần điểm xuất phát.
- Kiểm tra lại: ở ước lượng cuối, mã cũ cho log-lik = −inf (Q cỡ 1e157); ở ước lượng của lần đầu thì mã cũ vẫn tính bình thường.

**Sửa.** Với bước dài, `discretize_many` tính Q = P∞ − F P∞ Fᵀ (đồng nhất thức dừng, đúng chính xác cho hệ ổn định). Điều kiện chuyển: tốc độ lớn × bước > 300, hoặc tốc độ lớn × bước > 50 và tốc độ nhỏ × bước > 0,5. `nll` bắt thêm `OverflowError`. Có thêm test cho bước dài và cho tràn số.
- ds001787 và OSF 3uszv không đổi: tốc độ × bước lớn nhất chỉ 0,22–0,26; log-lik chênh ≤ 2e-12.

**Vòng `refine_rounds = 3` vẫn giữ làm lưới an toàn nhưng không kích hoạt ở lần chạy cuối (lợi 1e-5).**

**Kết quả lần chạy lại.**
- `fit` → `boot` → `check` chạy lại từ đầu.
- Log-lik tăng 78 đơn vị; 1/k_inh 0,38 phút (lần đầu 4,4 phút), 1/k_d 0,21 phút (lần đầu 19 phút).
- D2 PASS lúc 15:15 UTC ngày 12/12; D3 PASS lúc 03:08 UTC ngày 13/12.
- Lần đầu lưu ở `fit_results_run1.json`, `boot_results_run1.json`, `outputs/gates/D2_run1.json`.

## S2: một lượt không đọc được

`sub-018 ses-002 run-001`: header khai báo 892 620 mẫu, file chỉ có 343 376. MNE không đọc được. Bỏ lượt này cùng rating của nó; buổi đó còn hai lượt.

## S3: đối chứng R2 trên dữ liệu mô phỏng

Bản khoá tính thông tin quan sát trên dữ liệu mô phỏng từ θ̂. Hessian của dữ liệu mô phỏng tại θ̂ không xác định dương, nên đối chứng được tính tại MLE riêng của dữ liệu mô phỏng (tỉ số 0,95–1,03).

## S4: profile phẳng

Profile của k_d và k_int không giảm đủ 1,92 đơn vị ở phía trên (k_d giảm nhiều nhất 1,42), nên không có khoảng profile. R3 báo ước lượng điểm kèm SE Fisher và SE bootstrap.

## S5: phân tích khám phá

Các phân tích khám phá ghi trong bản đăng ký không được báo cáo.
