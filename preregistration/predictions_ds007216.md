# Đăng ký trước: fit M1 (dạng độ lệch) trên bộ dữ liệu thứ ba, ds007216 (EEG–fMRI có experience sampling)

**Bản nháp để khoá.** Soạn 30/11/2026 sau cổng D0 và D1, **trước khi tải bất kỳ mẫu EEG nào** (file `.fdt`).
Khoá bằng `python main.py ds007216 preregister --yes` (SHA-256 + thời điểm vào `preregistration/predictions_ds007216.lock`);
`python main.py ds007216 fetch --kind eeg` và `python main.py ds007216 preprocess` từ chối chạy khi chưa có lock hoặc file này đã bị sửa.
Mọi thay đổi sau khi khoá phải báo cáo là "sửa đổi sau đăng ký".

**Bộ dữ liệu.** OpenNeuro ds007216 / NEMAR on007216 v1.0.0 (nhóm Kucyi, Drexel University; CC0): 24 người lớn khoẻ mạnh 18–35 tuổi,
47 buổi quét EEG–fMRI đồng thời (23 người hai buổi, một người một buổi). Mỗi buổi ba lượt "ExperienceSampling" khoảng 10,5 phút:
mỗi lượt sáu lần nghỉ nhìn dấu cộng 45–60 s, sau mỗi lần nghỉ 13 câu hỏi tự chấm 1–9 (tối đa 12 s mỗi câu). EEG 31 kênh 10-20
(BrainAmp MR, 5 kHz) cùng 4 vòng dây carbon và ECG; dùng **bản đã khử nhiễu do nhóm tác giả chia sẻ**: khử nhiễu gradient MR (BERGEN)
rồi hồi quy theo vòng dây carbon (`_Bergen_CWreg`, 250 Hz). Phòng thí nghiệm, thiết bị, quần thể (không thiền) và quy trình **độc lập**
với ds001787 và OSF 3uszv. Dữ liệu fMRI không dùng trong bài này.

**Đã xem trước khi khoá (khai báo trung thực):**
- README, `dataset_description.json`, danh mục file (manifest), `participants.tsv` (đã in toàn bộ: tuổi, giới, các thang DSM-5,
  PHQ-9, RRS, GAD-7, MWD-S, WHODAS, STAI, giờ ngủ).
- Của mọi lượt: `func/*_events.tsv` (13 câu trả lời của mọi lần hỏi, cổng D0), `eeg/*_events.tsv` (mốc xung TR, mốc câu hỏi),
  `eeg.json`, `channels.tsv`.
- Phần header `.set` của **một** lượt đã khử nhiễu (sub-001 ses-001 lượt 1): 250 Hz, 603,4 s, 36 kênh, mốc giữ nguyên trục thời gian của
  EEG thô (mốc câu hỏi đầu 67,552 s so với 67,548 s). File `.set` không chứa mẫu EEG (mẫu nằm trong `.fdt`, chưa tải).

**Chưa xem:** mọi mẫu EEG, mọi đặc trưng, mọi tương quan EEG–rating, mọi dữ liệu fMRI.

## 1. Dữ liệu và cổng đã qua

| Mục | Kết quả (D0, D1 ngày 30/11/2026) |
|---|---|
| Buổi / lượt / lần hỏi | 47 buổi (ses-001: 24, ses-002: 23), 140 lượt (46 buổi đủ 3 lượt, sub-003 ses-001 có 2), 840 lần hỏi |
| Mã mốc câu hỏi trong EEG | đổi theo đợt ghi (`S  1`, `S 39`, `S167`), mỗi mốc theo sau bởi `S255`; 78 mốc câu hỏi + 6 mốc bắt đầu nghỉ mỗi lượt (một số lượt đầu chỉ có 78) |
| Căn thời gian (D0) | thời gian EEG = thời gian quét + mốc xung TR đầu; 97,2 % mốc câu hỏi khớp trong 0,1 s (lệch trung vị 12 ms). 134 lượt căn theo xung TR; 2 lượt căn theo độ dịch tối ưu (sub-002 ses-001 lượt 1: lệch 0,5 s, 77/78 khớp; sub-023 ses-002 lượt 1: không có mốc TR, 78/78 khớp); **4 lượt không căn được và bị bỏ** (sub-007 ses-001 lượt 1–2, sub-023 ses-002 lượt 2–3) |
| Rating hợp lệ (D0) | 819/840 (97,5 %); 1 giá trị ngoài thang; không có phím "đầu trống" (0) |
| Rating r = 10 − att | phân bố 1…9: 155, 175, 146, 54, 59, 37, 76, 56, 61 (thiên về "suy nghĩ"); trung bình 3,88; SD trong buổi trung vị 2,42 |
| Thiết kế quan sát (D1) | 816 lần hỏi trên các lượt căn được; 1499 phút-người; buổi trung vị 32,7 phút EEG; epoch thiếu do cửa sổ câu hỏi trung vị 55 % (44–63 %); khoảng cách giữa hai lần hỏi trung vị 101 s; cửa sổ câu hỏi trung vị 46 s |
| Hạng Fisher trên lịch thật (D1) | 10/10 (trị riêng tương đối nhỏ nhất 0,12); 11/11 khi thêm r_AΦ |
| CRB dự đoán tại tham số danh nghĩa, gộp 47 buổi | k_inh 10,0 %, κ 12,6 %, k_d 12,9 %, α 2,3 %, β 4,5 %, σ_A 4,1 %, σ_Φ 4,8 %, r_A 1,5 %, r_Φ 1,3 %, r_Q 3,1 % |
| CRB theo buổi quét | ses-001: k_inh 13,9 %, k_d 18,0 %, α 3,2 %, β 6,3 %; ses-002: 14,3 %, 18,5 %, 3,2 %, 6,4 % |
| MDE hiệu log k_inh ses-002 − ses-001 (lực 80 %, α = 0,05) | **0,56** đơn vị log (hệ số 1,75) |

Tham số danh nghĩa: giống hệt ds001787 (`REALDATA.nominal_dev`). Thang rating 1–9 (độ lệch −8…8) khác hai bộ trước, nên α, β, r_Q
được báo thêm dưới dạng chia cho SD trong buổi của rating.

## 2. Giả thuyết và phép thử (khoá)

D-H1…D-H4 lặp lại E-H1…E-H4 của ds001787; D-H5 thay so sánh nhóm (bộ này không có nhóm thiền) bằng **kiểm tra độ ổn định giữa hai buổi
quét của cùng người**; R1–R3 là kiểm tra lặp lại kết quả của ds001787 và OSF 3uszv, viết ra trước khi xem EEG của bộ này.

| Mã | Dự đoán | Phép thử | Ủng hộ khi |
|---|---|---|---|
| D-H1 | Sai số tương đối của k_inh gộp ≤ 20 % nếu SNR đạt mức danh nghĩa | SE Fisher tại MLE; RMSE bootstrap 200 lần trên đúng thiết kế thật | SE ≤ 0,20 và RMSE/SE ∈ [0,5; 2]; nếu SNR fit được thấp hơn danh nghĩa: báo thêm CRB tính lại tại SNR đó |
| D-H2 | M1 dự đoán rating ngoài mẫu tốt hơn mô hình rỗng | LOSO (bỏ một buổi), log predictive density Gauss tại lần hỏi; (a) chỉ EEG so với N2; (b) EEG + rating quá khứ so với N1 và N3 | ΔLPD > 0 với CI 95 % bootstrap theo buổi (2000 lần) loại 0, ở cả (a) và (b). *Không đạt trên ds001787 và OSF 3uszv*; dự đoán giữ nguyên theo lý thuyết |
| D-H3 | α > 0: Φ cao hơn đi cùng chú ý vào cơ thể / thế giới hơn là chìm trong suy nghĩ | CI 95 % của α (SE Fisher) | CI nằm trên 0 |
| D-H4 | Dấu của β, hai phía | CI 95 % của β | Báo dấu |
| D-H5 | k_inh ổn định giữa hai buổi quét của cùng người (đặc tính, không phải trạng thái) | Hiệu log k_inh(ses-002) − log k_inh(ses-001) giữa hai fit theo buổi (SE Fisher mỗi fit); LR 1 bậc tự do | **Ổn định** khi CI 95 % nằm trọn trong [−0,56; 0,56] (biên = MDE); **không ổn định** khi CI loại 0; ngoài hai trường hợp: không kết luận |
| R1 | 1/k_inh trên bộ thứ ba | Khoảng profile 95 % của 1/k_inh | Báo khoảng này chồng lên khoảng nào trong [0,49; 1,17] phút (ds001787) và [5,7; 9,1] phút (OSF 3uszv), hay không chồng lên khoảng nào |
| R2 | Dấu hiệu sai đặc tả lặp lại | Tỉ số SE thông tin quan sát / SE Fisher cho k_inh, σ_A, r_A trên dữ liệu thật và trên dữ liệu mô phỏng từ θ̂ | Lặp lại khi tỉ số > 1,5 trên dữ liệu thật và ≈ 1 trên mô phỏng (ds001787: 2,1–2,5; OSF 3uszv: 1,1–1,4) |
| R3 | 1/k_d | Ước lượng điểm và CI profile | Câu hỏi ước lượng (ds001787: 5,0 phút; OSF 3uszv: 0,63 phút) |

**Khám phá, báo riêng, không dùng để kết luận:** các câu hỏi khác thay cho att trong định nghĩa rating (eng: dễ rời suy nghĩ; delib:
chủ ý; arou; aff); độ chắc chắn (conf) như trọng số; tương quan k_inh theo người với PHQ-9, RRS, MWD-S; lượt GradCPT; hiệu chuẩn y_A
theo tín hiệu BOLD của DMN (cần đăng ký trước riêng).

## 3. Kế hoạch phân tích (khoá)

1. **Đọc dữ liệu** (`eeg/ds007216_features.py`): bản `_Bergen_CWreg` (EEGLAB) của các lượt ExperienceSampling; giữ 31 kênh EEG (bỏ ECG,
   CWL1–4), montage `standard_1020`, **hạ mẫu 250 → 256 Hz** (cùng tần số tính LZc với các bộ khác). Mốc câu hỏi của bản đã khử nhiễu được
   ghép với mốc của EEG thô; trung vị hiệu số dịch thời điểm câu hỏi.
2. **Tiền xử lý**: đúng mã của ds001787 (`eeg/realdata_features.preprocess_raw`), **notch 60 Hz**: lọc 1–40 Hz, kênh xấu z > 4 nội suy, tham chiếu
   trung bình, ICA Picard mở rộng trên bản 1–100 Hz, ICLabel ≥ 0,8 (mắt, cơ), tối đa min(30, 31 − kênh xấu − 1) thành phần; mỗi lượt riêng.
3. **Lưới epoch**: lưới đều 10 s từ đầu mỗi lượt; epoch **đánh dấu thiếu** khi chồng lên cửa sổ câu hỏi [bắt đầu câu att, kết thúc câu
   cuối + 3 s] hoặc theo quy tắc biên độ. **Quy tắc biên độ chính = thích nghi theo phiên** (như OSF 3uszv; EEG trong máy MR còn nhiễu dư);
   quy tắc cố định 150 µV là phân tích nhạy. Ba lượt của một buổi **nối với khoảng cách 60 phút** (trạng thái quên lượt trước; khoảng thật
   giữa các lượt không có trong dữ liệu). Rating là quan sát tại **đúng thời điểm bắt đầu câu att**.
4. **Rating** r = 10 − att (9 = hoàn toàn "thể chất": chú ý vào thế giới / cơ thể; 1 = hoàn toàn "tinh thần": chìm trong suy nghĩ); att = 0
   (phím đầu trống) hoặc ngoài 1–9 → không có rating. Lượt không căn được thời gian (D0) bị bỏ cả EEG lẫn rating.
   **Chuẩn hoá**: trừ trung bình theo buổi cho y_A, y_Φ, r; chia y_A, y_Φ cho một SD gộp trong-buổi mỗi đặc trưng.
5. **Đặc trưng chính**: y_A = log công suất alpha 8–12 Hz vùng sau trên các kênh có mặt **Pz, POz, P3, P4, O1, O2, Oz**; y_Φ = LZc khử phổ trên
   19 kênh 10-20 (đủ cả 19), 20 surrogate đa kênh. Ba phương án thay thế: alpha tuần hoàn, log theta 4–7 Hz trán giữa trên **Fz, Cz**,
   −exponent 1–40 Hz.
6. **Giữ buổi**: bỏ buổi có > **75 %** epoch thiếu (riêng cửa sổ câu hỏi đã che trung vị 55 %) hoặc < 8 lần hỏi có rating (dự kiến bỏ sub-007
   ses-001 và sub-023 ses-002, mỗi buổi chỉ còn một lượt).
7. **Mô hình và fit**: M1 dạng độ lệch, 10 tham số, cùng thang và cùng điểm xuất phát như ds001787 (6 điểm, seed 42); fit gộp; theo buổi quét
   (D-H5); theo người + meta-analysis REML trên log k_inh. Báo α/SD_r và β/SD_r.
8. **Ba con số sai số** cho k_inh, k_d, α, β: CRB dự đoán (bảng trên), SE Fisher tại MLE, RMSE bootstrap 200 lần; thêm SE thông tin quan sát và
   CRB tại SNR fit được. Profile likelihood 9 điểm ±0,8 log cho k_inh, κ, k_d.
9. **Kiểm tra mô hình**: Ljung–Box trễ 1–30 trên innovation y_A, y_Φ (trung vị p > 0,01 → D3); LOSO như D-H2.
10. **Bảy phân tích nhạy** (báo tất cả): ba đặc trưng thay thế, z-score theo buổi, chỉ buổi ≤ 60 % epoch thiếu, chỉ hai lượt đầu mỗi buổi,
    quy tắc biên độ cố định 150 µV. Kết luận chính chỉ phát biểu nếu dấu α, β và khoảng 1/k_inh giữ nguyên ở ≥ 6/7.
11. **Cổng**: D2 = RMSE bootstrap / SE Fisher ∈ [0,5; 2] cho ≥ 3/4 tham số chính và profile đơn mốt; D3 = phần dư trắng + LOSO + ≥ 5 phân tích nhạy.
12. **Tiêu chí dừng**: K2 tự tương quan trễ 1 của y_A < 0,3 (trung vị) → dừng fit, báo SNR đo được; K3 > 50 % buổi bị loại → dừng;
    K4 không qua D2 → báo cáo như kết quả âm.

## 4. Khác biệt so với ds001787 và OSF 3uszv (ghi trước khi khoá)

- EEG ghi trong máy MR 3T; dùng bản đã khử nhiễu gradient và nhiễu tim của nhóm tác giả, không khử lại. Nhiễu dư có thể làm SNR thấp hơn.
- Không thiền: nghỉ nhìn dấu cộng; rating hỏi chú ý đang ở suy nghĩ hay ở cơ thể / thế giới, không hỏi độ sâu thiền.
- EEG chỉ quan sát được trong các đoạn nghỉ 45–60 s giữa các chuỗi câu hỏi (trung vị 55 % epoch thiếu so với 22–38 % ở hai bộ trước).
- Ba lượt mỗi buổi nối bằng khoảng 60 phút; hai buổi mỗi người cho phép kiểm tra độ ổn định (D-H5) thay cho so sánh nhóm thiền.
- 31 kênh, notch 60 Hz, thang rating 1–9.

## 5. Những gì không được làm sau khi khoá

Không đổi định nghĩa rating, quy tắc căn thời gian, đặc trưng chính, cửa sổ che, quy tắc biên độ chính, tiêu chí giữ buổi, khoảng nối 60 phút,
số điểm xuất phát, số lần bootstrap, mô hình rỗng, danh sách phân tích nhạy, biên ±0,56 của D-H5; không dùng lượt GradCPT hay dữ liệu fMRI cho
phép thử khẳng định; không báo A0, Φ* hay mức tuyệt đối nào.
