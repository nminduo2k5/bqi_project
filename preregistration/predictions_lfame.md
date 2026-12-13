# Đăng ký trước: phần EEG của M1 trên L-FAME (thiền tập trung, trước và sau 6 tuần tập)

**Bản nháp để khoá.** Soạn 30/11/2026 sau cổng L0 và L1, **trước khi tải bất kỳ mẫu EEG nào** (file `.eeg`).
Khoá bằng `python main.py lfame preregister --yes` (ghi SHA-256 + thời điểm vào `preregistration/predictions_lfame.lock`);
`python main.py lfame fetch --kind eeg` và `python main.py lfame preprocess` từ chối chạy khi chưa có lock hoặc file này đã bị sửa.
Mọi thay đổi sau khi khoá phải báo cáo là "sửa đổi sau đăng ký".

**Bộ dữ liệu.** L-FAME (Li và cs. 2026, arXiv 2605.22893; Hugging Face `L-FAME-Dataset-Benchmark/L-FAME`, **CC BY-NC 4.0**, chỉ dùng
cho nghiên cứu phi thương mại): 74 sinh viên chưa từng thiền, phân ngẫu nhiên vào ba kiểu thiền tập trung (Breath Focus 16,
Hare Krishna 31, SA-TA-NA-MA 27), ghi EEG trước và (44 người) trong vòng một tuần sau 6 tuần tập ở nhà mỗi ngày (5 → 15 phút/ngày).
EEG 64 kênh EASYCAP, mBrainTrain Smarting Pro X, 250 Hz, tham chiếu FCz. Phòng thí nghiệm, thiết bị, quần thể và quy trình **độc lập**
với ds001787, OSF 3uszv và ds007216. **Không có lần hỏi tự chấm trong phiên**, nên chỉ phần EEG của M1 được ước lượng.

**Đã xem trước khi khoá (khai báo trung thực):**
- Thẻ dữ liệu và bài báo (thiết kế, thời lượng khối, mã mốc, bảng hỏi PSS / FFMQ-SF / MAIA-2).
- Danh mục file (Hugging Face tree API) và, của mọi phiên, các file nhỏ: `.vhdr`, `.vmrk`, `events.tsv`, `eeg.json`, `channels.tsv`;
  `participants.tsv` (nhóm, tuổi, giới, tay thuận; đã in ba dòng đầu); `questionnaire_summary.xlsx` đã tải nhưng **chưa mở**.
- Từ `.vmrk`: thời điểm bắt đầu năm khối của 118 phiên (cổng L0). Không có mẫu EEG nào được đọc.

**Chưa xem:** mọi mẫu EEG, mọi đặc trưng, mọi điểm bảng hỏi.

## 1. Dữ liệu và cổng đã qua

| Mục | Kết quả (L0, L1 ngày 30/11/2026) |
|---|---|
| Phiên | 118 (74 trước tập, 44 sau tập; 44 người có cả hai) |
| Khối mỗi phiên | restOE 120 s (mở mắt), restCE01 240 s (nhắm mắt), Medita 480 s (thiền có phát âm), restCE02 240 s, slMedita 480 s (thiền im lặng, nhắm mắt) |
| Đủ mốc ba khối dùng (L0) | 118/118 theo quy tắc ≥ 90 % độ dài khối nằm trong bản ghi (sub-36 sau tập: slMedita còn 442/480 s, cắt ở cuối file) |
| Hạng Fisher phần EEG (L1) | 7/7 tại cả ba giá trị k_inh dưới đây |
| CRB tương đối của k_inh, thiền im lặng trước tập (74 khối × 48 epoch) | 0,136 (k_inh danh nghĩa 0,20/phút, 5 phút); 0,170 (1/k_inh = 0,76 phút như ds001787); 0,138 (7,1 phút như OSF 3uszv) |
| CRB tương đối của k_inh, nghỉ nhắm mắt trước tập (148 khối × 24 epoch) | 0,129 / 0,178 / 0,128 |
| MDE hiệu log k_inh thiền − nghỉ (lực 80 %, α = 0,05) | **0,52** (hệ số 1,7) tại giá trị danh nghĩa; 0,69 và 0,53 tại hai giá trị kia |
| MDE hiệu log k_inh sau − trước tập (44 người, thiền im lặng) | **0,70** (hệ số 2,0); 0,87 và 0,71 |

Tham số danh nghĩa: giống ds001787 (`REALDATA.nominal_dev`) trừ α, β, r_Q (không có trong mô hình này): k_inh 0,20; κ 0,081;
k_d 0,034 /phút; σ_A 0,10; σ_Φ 0,05; r_A = r_Φ 0,10.

## 2. Giả thuyết và phép thử (khoá)

| Mã | Dự đoán | Phép thử | Ủng hộ khi |
|---|---|---|---|
| L-H1 | Tốc độ ức chế DMN tăng khi thiền (BQI pt. (51): λ = λ₀ + Δλ khi thiền, Δλ > 0) | Phiên trước tập: hiệu log k_inh(slMedita) − log k_inh(restCE01 + restCE02) giữa hai fit theo khối (SE Fisher mỗi fit); tỉ số hợp lý 1 bậc tự do cho k_inh riêng từng khối, các tham số khác chung | Hiệu > 0, CI 95 % loại 0 và LR p < 0,05. Nếu CI chứa 0: báo kèm MDE 0,52. Nếu hiệu < 0 với CI loại 0: báo là ngược chiều BQI |
| L-H2 | Tập thiền làm tăng k_inh (dự đoán T5 của BQI, theo thời gian) | 44 người hoàn thành, khối slMedita: hiệu log k_inh(sau) − log k_inh(trước), như L-H1 | Hiệu > 0, CI loại 0 và LR p < 0,05; nếu CI chứa 0: báo kèm MDE 0,70 |
| L-H3 | κ > 0 (dự đoán T2 của BQI: DMN rút xuống nuôi tích hợp) | Fit gộp slMedita trước tập: CI 95 % Fisher của κ | Cận dưới > 0 |
| L-H4 | Phân tích thiết kế đúng trên dữ liệu thật | slMedita trước tập: sai số tương đối của k_inh so với CRB dự đoán; RMSE bootstrap 200 lần / SE Fisher | SE Fisher ≤ 0,20 và RMSE/SE ∈ [0,5; 2] cho ≥ 2/3 tham số k_inh, κ, k_d (cổng L2); nếu SNR fit được khác danh nghĩa: báo CRB tính lại tại θ̂ |
| R1 | Hằng số thời gian 1/k_inh trên bộ thứ tư | Ước lượng điểm và khoảng profile 95 %, slMedita trước tập | Câu hỏi ước lượng: báo khoảng này chồng lên khoảng nào trong hai khoảng [0,49; 1,17] phút (ds001787) và [5,7; 9,1] phút (OSF 3uszv), hay không chồng lên khoảng nào |

**Khám phá, báo riêng, không dùng để kết luận:** khác biệt giữa ba kiểu thiền; restCE01 so với restCE02 (nghỉ trước và sau phần thiền
có phát âm); thay đổi điểm PSS / FFMQ-SF / MAIA-2 và tương quan với thay đổi k_inh; khối Medita (phát âm) và restOE (mở mắt).

## 3. Kế hoạch phân tích (khoá)

1. **Đọc dữ liệu** (`eeg/lfame_features.py`): BrainVision, 64 kênh EEG, montage `standard_1005`, giữ 250 Hz (LZc khử phổ so với
   surrogate cùng phổ nên không cần hạ mẫu về 256 Hz).
2. **Tiền xử lý**: đúng mã của ds001787 (`eeg/realdata_features.preprocess_raw`), notch **60 Hz** (lưới điện Mỹ): lọc 1–40 Hz, kênh xấu z > 4
   nội suy, tham chiếu trung bình, ICA Picard mở rộng trên bản 1–100 Hz của **cả bản ghi**, ICLabel ≥ 0,8 (mắt, cơ), tối đa 30 thành phần.
3. **Khối và lưới epoch**: khối cắt từ bản ghi đã làm sạch ở mốc `.vmrk` với độ dài danh nghĩa (cắt ở cuối file nếu ngắn hơn; khối dùng
   khi ≥ 90 % độ dài có trong bản ghi); lưới đều 10 s từ đầu mỗi khối (24 epoch nghỉ, 48 epoch thiền). **Quy tắc biên độ chính = thích nghi
   theo khối** (đỉnh-đỉnh trên kênh đặc trưng > max(150 µV, trung vị + 5 MAD)); quy tắc cố định 150 µV là phân tích nhạy.
4. **Đặc trưng chính**: y_A = log công suất alpha 8–12 Hz vùng sau (các kênh trong Pz, POz, P3, P4, PO3, PO4, O1, O2, Oz có mặt); y_Φ = LZc
   khử phổ trên 19 kênh 10-20, 20 surrogate đa kênh. Phương án thay thế như ds001787.
5. **Chuẩn hoá và giữ khối**: trừ trung bình theo khối cho y_A, y_Φ; chia cho một SD gộp trong-khối mỗi đặc trưng; bỏ khối có > 40 % epoch thiếu.
6. **Mô hình**: M1 dạng độ lệch **không có kênh rating** (`model/lfame_pipeline.EEGOnlyDMN`): 7 tham số k_inh, κ, k_d, σ_A, σ_Φ, r_A, r_Φ;
   mỗi khối là một đơn vị, bộ lọc Kalman chính xác. 6 điểm xuất phát (danh nghĩa, mô-men, jitter), seed 42; profile 9 điểm ±0,8 log cho k_inh và κ.
7. **Ba tập phân tích**: (a) slMedita trước tập (L-H3, L-H4, R1); (b) slMedita + restCE01 + restCE02 trước tập, nhóm = khối (L-H1);
   (c) slMedita của 44 người hoàn thành, nhóm = trước/sau (L-H2).
8. **Bootstrap tham số** 200 lần trên đúng thiết kế khối thật của tập (a) (cổng L2).
9. **Tiêu chí dừng**: K2 tự tương quan trễ 1 của y_A < 0,3 (trung vị) → dừng fit, báo SNR đo được; K3 > 50 % khối bị loại → dừng.

## 4. Khác biệt so với ds001787 và OSF 3uszv (ghi trước khi khoá)

- Không có rating: α, β, r_Q, LOSO và các mô hình rỗng N1–N3 không áp dụng; câu hỏi là động lực của EEG, không phải đọc ra QoC.
- Khối ngắn (4 và 8 phút) thay vì phiên 40–60 phút: hằng số thời gian dài hơn vài phút khó xác định trong một khối; CRB ở trên đã tính
  theo đúng độ dài khối.
- Người chưa từng thiền, so sánh trong-người (thiền so với nghỉ, sau so với trước) thay vì giữa nhóm lâu năm và mới.
- 64 kênh, 250 Hz, notch 60 Hz.

## 5. Những gì không được làm sau khi khoá

Không đổi đặc trưng chính, quy tắc biên độ chính, quy tắc 90 % độ dài khối, tiêu chí giữ khối, ba tập phân tích, chiều của L-H1 và L-H2,
số điểm xuất phát, số lần bootstrap; không dùng khối Medita hay restOE cho phép thử khẳng định; không dùng điểm bảng hỏi để chọn người.
