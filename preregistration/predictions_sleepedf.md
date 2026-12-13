# Đăng ký trước: thứ tự của đại diện tích hợp qua các trạng thái ý thức (Sleep-EDF, kiểm Bảng 4 của BQI)

**Bản nháp để khoá.** Soạn 30/11/2026 sau cổng S0 và S1, **trước khi tải bất kỳ file PSG nào**.
Khoá bằng `python main.py sleepedf preregister --yes` (SHA-256 + thời điểm vào `preregistration/predictions_sleepedf.lock`);
`python main.py sleepedf fetch --kind eeg` và `python main.py sleepedf preprocess` từ chối chạy khi chưa có lock hoặc file này đã bị sửa.

**Bộ dữ liệu.** Sleep-EDF Database Expanded v1.0.0, nghiên cứu Sleep Cassette (PhysioNet, ODC-By 1.0; Kemp và cs. 2000): người khoẻ mạnh
25–101 tuổi ghi tại nhà, hai đêm mỗi người; ở đây lấy **đêm đầu có đủ PSG và hypnogram của mỗi người** (78 người). EEG Fpz-Cz và
Pz-Oz, 100 Hz; hypnogram chấm tay theo Rechtschaffen & Kales, epoch 30 s (W, R, 1, 2, 3, 4, M, ?); giai đoạn 3 và 4 gộp thành N3.

**Lý do.** BQI dùng PCI làm đại diện thực nghiệm cho Φ (pt. (49)) và báo cáo thứ tự tỉnh 0,567 > REM 0,498 > NREM N3 0,213 (Bảng 4,
D. Q. Vu). Các bài trên ds001787, OSF 3uszv và ds007216 dùng **LZc của EEG tự phát, khử phổ** (lzc_si) làm y_Φ. Bộ này kiểm, trên dữ liệu
có nhãn trạng thái độc lập (người chấm giấc ngủ), xem đại diện đó có giữ thứ tự của Bảng 4 không, và thứ tự còn lại bao nhiêu khi phổ
đã được kiểm soát (BQI tự nêu PCI đo độ phức tạp chứ không phải tích hợp, Mục 11.3).

**Đã xem trước khi khoá:** danh mục file và SHA256SUMS; hypnogram đêm đầu của 78 người (số epoch mỗi giai đoạn, cổng S0/S1);
`SC-subjects.xls` đã tải nhưng **chưa mở**. **Chưa xem:** mọi mẫu EEG.

## 1. Dữ liệu và cổng đã qua

| Mục | Kết quả (S0, S1 ngày 30/11/2026) |
|---|---|
| Đêm phân tích | 78 (đêm đầu của mỗi người có đủ hai file; tên PSG đuôi E0, F0 hoặc G0) |
| Cửa sổ phân tích | từ 30 phút trước epoch ngủ đầu tiên đến 30 phút sau epoch ngủ cuối cùng |
| Tỉ lệ epoch có nhãn trong cửa sổ | trung vị 100 %, thấp nhất 97,8 % (S0 PASS) |
| Số epoch trung vị mỗi giai đoạn | W 273,5; N1 113,5; N2 466; N3 51,5; R 162 |
| Người đủ ≥ 10 epoch ở cả W, R, N3 (S1) | **60**; 18 người bị loại vì ít N3 (chủ yếu người cao tuổi), không ai bị loại vì REM |
| MDE cho so sánh cặp (lực 80 %, α = 0,05 hai phía) | d_z = 0,36 |

## 2. Giả thuyết và phép thử (khoá)

| Mã | Dự đoán | Phép thử | Ủng hộ khi |
|---|---|---|---|
| S-H1 | LZc thô (đa kênh, chuẩn hoá entropy) theo thứ tự W > R > N3 như PCI ở Bảng 4 của BQI | Trung vị theo người của mỗi giai đoạn; kiểm định xu hướng Page (N3 < R < W) trên 60 người; Wilcoxon một phía W > R và R > N3, hiệu chỉnh Holm cho ba so sánh (thêm W > N3) | Page p < 0,05 **và** cả hai so sánh kề nhau Holm p < 0,05 |
| S-H2 | Thứ tự còn khi phổ đã được kiểm soát: lzc_si (z-score so với 20 surrogate pha ngẫu nhiên đa kênh) W > R > N3 | như S-H1 | như S-H1. Nếu S-H1 đạt mà S-H2 không: thứ tự của LZc thô chủ yếu do phổ (sóng chậm của N3), và y_Φ khử phổ không mang thông tin trạng thái ngoài phổ |

**Mô tả, báo kèm, không có ngưỡng:** tỉ số trung bình nhóm R/W và N3/W của LZc thô so với tỉ số PCI của BQI (0,878 và 0,376); N1 và N2;
từng kênh riêng (Fpz-Cz, Pz-Oz); cỡ hiệu ứng d_z và tỉ lệ người theo đúng chiều cho từng cặp.

## 3. Kế hoạch phân tích (khoá)

1. **Đọc**: `mne.io.read_raw_edf`, chỉ hai kênh EEG Fpz-Cz và Pz-Oz, 100 Hz; lọc FIR 0,5–40 Hz.
2. **Epoch**: đúng các epoch 30 s đã chấm trong cửa sổ phân tích; bỏ epoch M và ?; bỏ epoch có đỉnh-đỉnh > 500 µV ở bất kỳ kênh nào.
3. **Đặc trưng mỗi epoch** (`eeg/sleepedf_features.py`): `lzc` = LZc đa kênh của hai kênh (đường bao nhị phân hoá như các bộ khác,
   `eeg.metrics.lzc`, chuẩn hoá entropy); `lzc_si` = z-score của nó so với 20 surrogate pha ngẫu nhiên đa kênh (giữ phổ và phổ chéo);
   `lzc_fpz`, `lzc_pz` = LZc từng kênh.
4. **Tổng hợp**: trung vị theo người của mỗi đặc trưng ở mỗi giai đoạn; người vào phân tích khi có ≥ 10 epoch sạch ở cả W, R và N3.
5. **Kiểm định**: như mục 2 (`model/sleepedf_analysis.py`, scipy `page_trend_test`, `wilcoxon(alternative="greater")`, Holm).

## 4. Những gì không được làm sau khi khoá

Không đổi cửa sổ phân tích, quy tắc 500 µV, ngưỡng 10 epoch, đêm được chọn, số surrogate, chiều của giả thuyết; không dùng đêm thứ hai
hay nghiên cứu Sleep Telemetry cho phép thử khẳng định; không chọn kênh sau khi xem kết quả.
