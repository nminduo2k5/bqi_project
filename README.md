# BQI — Python Implementation of "The Brain as a Query Interface"

This project is a runnable Python implementation of the algorithms,
mathematical models, and quantitative results described in the paper
**"The Brain as a Query Interface"** (Vu, Phenikaa University), covering:

- Bayesian Predictive Coding (Sec. 3.1) and the BQI Convergence Theorem
- Attention-based SNIS search (Sec. 3.3, Definition 3.4)
- **Algorithm 1** — BQI three-phase belief update (Sec. 4.5)
- **Algorithm 2** — COM: Consciousness Optimisation Model (Sec. 8.2)
- Integrated Information Theory / Φ computation (Sec. 5.1)
- Perturbational Complexity Index via Lempel-Ziv complexity (Sec. 5.2)
- DMN / Φ / Quality-of-Consciousness ODE system (Sec. 7.2)
- Random-effects meta-analysis of 16 meditation/DMN studies (Sec. 7.3)
- Classic vs. modern (dense) Hopfield network capacity (Sec. 9.2)
- Graph-theoretic brain network model + Kuramoto synchrony (Sec. 4.4, 9.4)
- Open quantum system entropy dynamics / Orch-OR collapse time (Sec. 6)

Every module is a literal translation of the paper's equations/pseudocode
into runnable code, together with **new synthetic datasets** (not copied
from the paper) generated from first principles so the algorithms can be
exercised and tested end-to-end.

> **Note on scope.** The source paper is a theoretical/speculative synthesis
> across neuroscience, IIT, quantum theory, and deep learning. Several of its
> published tables are themselves illustrative meta-analytic summaries rather
> than primary datasets. This project reproduces the *algorithms* faithfully
> and generates *independent* synthetic data whose qualitative behaviour
> (state orderings, direction of effects, convergence guarantees) matches the
> paper's claims — it is not a claim that the numeric magnitudes are
> empirically validated.

---

## 🎯 Bài Q1 — Pipeline mô hình (đọc phần này trước)

Repo có **hai phần**. Phần tái hiện bài BQI (các mục bên dưới) chỉ là minh hoạ thuật toán.
**Phần nghiên cứu mới** nằm trong `model/`, được viết để nộp tạp chí Q1, và **không dùng bất kỳ
bảng số liệu nào của bài gốc**: mọi kết quả là thí nghiệm *in silico* sinh từ mô hình, có seed, tái tạo 100%.

### Thầy đọc gì trước (cập nhật 09/11/2026)

| Thứ cần xem | Đường dẫn |
|---|---|
| Bản thảo đầy đủ, PDF | [`template_latex/paper_reference.pdf`](template_latex/paper_reference.pdf) (tiếng Anh, 50 trang) · [`template_latex/paper_reference_vi.pdf`](template_latex/paper_reference_vi.pdf) (tiếng Việt, 49 trang) |
| Tóm tắt 1 trang: phần mô hình (mục 2–4.6) | [`outputs/paper/model/TOM_TAT_GUI_THAY.md`](outputs/paper/model/TOM_TAT_GUI_THAY.md) |
| Tóm tắt 1 trang: dữ liệu thật ds001787 (mục 4.7) | [`outputs/paper/realdata_ds001787/TOM_TAT_GUI_THAY.md`](outputs/paper/realdata_ds001787/TOM_TAT_GUI_THAY.md) |
| Tóm tắt 1 trang: bộ thứ hai OSF 3uszv (mục 4.8) và đề xuất tách bài | [`outputs/paper/osf3uszv/TOM_TAT_GUI_THAY.md`](outputs/paper/osf3uszv/TOM_TAT_GUI_THAY.md) |
| **Bài 2** (bản nháp IEEE Access, 18 trang): kiểm định đăng ký trước trên hai bộ EEG | [`ACCESS_latex_template_20260513/access.pdf`](ACCESS_latex_template_20260513/access.pdf) (tiếng Anh, nguồn `access.tex`) · [`access_vi.pdf`](ACCESS_latex_template_20260513/access_vi.pdf) (tiếng Việt, nguồn `access_vi.tex`) |

Trạng thái: mô phỏng (cổng M0–M2), ds001787 (E0–E3) và OSF 3uszv (F0–F3) đều xong và đã viết vào bài; 114 test qua. Ba bộ bổ sung (ds007216, L-FAME, Sleep-EDF; 30/11/2026): mã và 15 test mới xong, cổng trước khi khoá PASS, chờ duyệt đăng ký trước rồi mới tải EEG. Chưa làm: preprint của mô hình gốc (cần DOI để trích dẫn), tổng hợp FPGA.

### Câu hỏi

Bài BQI đề xuất hệ ODE DMN–Φ–QoC (eq. 52–54) cho động lực của thiền. Pipeline hỏi ba câu kiểm chứng được bằng toán và mô phỏng:

| # | Câu hỏi | Gói kết quả | Cổng |
|---|---|---|---|
| 1 | Mô hình có **nhất quán** không? | `theory` — mệnh đề P1–P5; mô hình gốc có QoC\* ≡ 0, đề xuất M1 có mức dừng ≠ 0 | **M0** |
| 2 | Tham số có **đo được** từ thiết kế experience-sampling thông dụng không? | `identifiability` (Rothenberg trên Fisher chính xác) + `design` (bản đồ CRB, phục hồi MLE) | **M1** |
| 3 | **Điều khiển vòng kín** (neurofeedback) làm được gì khi tham số chỉ biết gần đúng? | `control` (LQG vs bang-bang, độ bền) | **M2** |
| + | Kết luận có đứng vững trên dải tham số rộng không? | `sensitivity` (Sobol, QMC, bootstrap) | — |

### Trạng thái (09/10/2026): phần máy đã xong

```
python main.py gates
M0  PASS   Mệnh đề P1–P5: mô hình gốc M0 có lỗi toán học, M1 nhất quán
M1  PASS   CRB khớp sai số phục hồi MLE ở 24/24 ô (trung vị RMSE/CRB = 0.98)
M2  PASS   LQG thắng bang-bang và không điều khiển; chi phí dừng khớp dạng đóng (3 %)
```
100 test pass (`python -m pytest tests -q`; `mne` đã cài nên 2 test EEG không còn bị bỏ qua).

### Kết quả nằm ở đâu

| Thứ cần xem | Đường dẫn |
|---|---|
| **Tóm tắt 1 trang cho người đọc** | [`outputs/paper/model/TOM_TAT_GUI_THAY.md`](outputs/paper/model/TOM_TAT_GUI_THAY.md) |
| **8 hình + 3 bảng cho bài** (PNG 300 dpi + PDF, CSV + LaTeX) | [`outputs/paper/model/`](outputs/paper/model/) — `fig1`…`fig8`, `table1`…`table3`, `manifest.json` |
| Số liệu thô của từng gói (JSON/CSV) + bản chụp cấu hình | [`outputs/results/model/`](outputs/results/model/) — `config_snapshot.json` ghi mọi thông số đã dùng |
| Kết quả các cổng kiểm tra (timestamp + chi tiết số) | [`outputs/gates/M0.json`](outputs/gates/), `M1.json`, `M2.json` |
| Pipeline đầy đủ: phương pháp, thông số, cổng, khung bài báo | [`Q1_pipeline_model.md`](Q1_pipeline_model.md) |
| Mọi thông số của mọi thực nghiệm (một nguồn duy nhất) | [`model/config.py`](model/config.py) |
| Khám phá tương tác | Dashboard → trang **Bài Q1 › Pipeline mô hình** (`python main.py dashboard`) |

### Kết quả chính

| Hình | Thông điệp |
|---|---|
| F1, F2, T1 | Mô hình gốc: QoC là bộ lọc thông cao của dΦ/dt, dA/dt → QoC\* ≡ 0; nghiệm dừng in trong bài (eq. 55–57) không thoả ODE. M1 sửa lại: mức dừng 1.11, phân phối Gauss khớp dạng đóng |
| T2, F3 | Cần cả hai kênh EEG (A và Φ) mới ước lượng đủ 12 tham số; chỉ có rating thì hạng 6/10 |
| F4 | Cận Cramér–Rao dự đoán sai số thật trong hệ số 2 ở 24/24 thiết kế → được phép dùng CRB thay mô phỏng |
| **F5, T3** (hình chính) | **k_inh** (tốc độ ức chế DMN) là tham số khó đo nhất: cần **24 người × 20 phút** để sai số ≤ 20 %; A0, α, β đạt ngay với 6 người × 20 phút |
| F6, F7 | LQG rẻ hơn bang-bang 14× và không điều khiển 38×; thiết kế thí nghiệm đủ tốt → neurofeedback mất < 3 % hiệu quả, thiết kế nhỏ mất tới 38–98 % |
| F8 | Khả năng đo k_inh do mức nền A0 (S_T 0.58) và độ ồn của A (0.36) quyết định, không do chính k_inh (0.13) |

### Tái tạo toàn bộ

```bash
pip install -r requirements.txt
set OMP_NUM_THREADS=1              # Windows; Linux/macOS: export ...
set MKL_NUM_THREADS=1              # (3 tiến trình × 4 luồng MKL trên 4 nhân làm chậm 5–6 lần)
python main.py model all --seed 42 --n-base 256 --profiles     # ~8 giờ trên máy 4 nhân
python main.py gates
```
Từng bước: `python main.py model theory | identifiability | design | control | sensitivity | figures`
(`--fast` để thử nhanh; `design` là bước lâu nhất, ~7 giờ; kết quả giống hệt khi chạy trên máy khác với cùng seed).

### Bản thảo

Bản thảo đầy đủ (tiếng Anh + tiếng Việt) ở [`template_latex/`](template_latex/): `paper_reference.tex`, `paper_reference_vi.tex`, hướng dẫn biên dịch `HUONG_DAN_BIEN_DICH.md`.

**Bài 2 — "From Equations to Electrodes: A Preregistered Test of the Brain-as-a-Query-Interface Model of Meditation on Two Open EEG Datasets"** (template IEEE Access, [`ACCESS_latex_template_20260513/`](ACCESS_latex_template_20260513/)): `access.tex` là file khung, chỉ `\input` các file con: `preamble.tex`, `frontmatter.tex`, `sections/` theo khung bài nghiên cứu chuẩn (`1_introduction` có câu hỏi nghiên cứu RQ1–RQ4, `2_literature_review` kết thúc bằng khoảng trống nghiên cứu, `3_theoretical_framework` là nền tảng lý thuyết lấy từ bài BQI gốc của thầy Vũ Quang Dũng (`paper/bqi_paper.pdf`: các phương trình của BQI giữ nguyên số hiệu, dẫn xuất mô hình M1 từ hệ (52)–(54), bảng ánh xạ tham số BQI → M1, năm dự đoán T1–T5), `4_methodology`, `5_results` sắp theo RQ, `6_discussion` gồm hạn chế, `7_conclusion` gồm hướng tiếp theo, `8_appendices`), `biography.tex`, tài liệu tham khảo trong `references.bib` (BibTeX, `IEEEtran.bst`, đã đối chiếu Crossref, DOI trong ghi chú); kết quả `access.pdf` (18 trang, 4 hình, 10 bảng, 51 tài liệu; file mẫu gốc của template giữ ở `access_sample_original.tex`). Nội dung lấy từ mục 4.7, 4.8 và Phụ lục H của bài 1, viết lại thành bài phương pháp độc lập, thêm hình chính "sai số dự đoán so với đạt được" và mô phỏng "fit OU trả về thang thời gian trội của đặc trưng" (`python experiments/eeg_paper_figs.py` → `outputs/paper/eeg/`). Biên dịch: trong thư mục đó chạy `pdflatex access`, `bibtex access`, rồi `pdflatex access` hai lần. Bản tiếng Việt `access_vi.tex` cùng cấu trúc (`frontmatter_vi.tex`, `sections_vi/`, `biography_vi.tex`; dùng chung `preamble.tex`, hình và `references.bib`), dùng class `ieeeaccessvi.cls` (bản sao của `ieeeaccess.cls` đổi mã chữ T1 → T5 của vntex, nhãn HÌNH/BẢNG/PHỤ LỤC/TÓM TẮT, `\MakeUppercase` thay `\uppercase`) và bốn file `t5*.fd` ánh xạ font; biên dịch `pdflatex access_vi`, `bibtex access_vi`, `pdflatex access_vi` hai lần. Không dùng `\PARstart` trong bản Việt. Còn TODO: tên tác giả/e-mail, DOI preprint của bài 1 và bài BQI, tiểu sử. Còn lại: email cơ quan, DOI preprint của bài BQI, đưa mã + `outputs/` lên GitHub/Zenodo khi nộp.

### Dữ liệu thật: fit M1 trên ds001787 ([`Q1_pipeline.md`](Q1_pipeline.md) v2.3) — xong 25/10/2026, E0–E3 PASS

Mục 4.7 "Application to an experience-sampling EEG dataset" và Phụ lục H của bài: M1 dạng độ lệch (10 tham số) fit lên bộ EEG thiền ds001787 (24 người, 40 phiên, 983 probe tự chấm, 6,1 GB, CC0), theo bản đăng ký trước đã khoá SHA-256 lúc 19/10/2026 13:48 UTC, trước khi tải file EEG đầu tiên. Chạy theo thứ tự cổng:

```bash
python main.py realdata ratings        # E0 ✅ PASS: 950/983 probe giải mã từ file hành vi; "phím 0 không có trigger" xác nhận 0/741
python main.py realdata design-crb     # E1 ✅ PASS: hạng 10/10; CRB(k_inh) dự đoán 9,1 % gộp
python main.py realdata preregister --yes   # đã khoá 19/10/2026
python main.py realdata fetch          # 6,1 GB từ S3 OpenNeuro, kiểm MD5; từ chối khi chưa khoá
set OMP_NUM_THREADS=1 && set MKL_NUM_THREADS=1
python main.py realdata preprocess     # ICA (Picard + ICLabel), lưới epoch 10 s, 5 đặc trưng (~9 giờ máy 2 nhân)
python main.py realdata fit            # fit gộp, theo nhóm (E-H5), theo người; profile
python main.py realdata boot           # E2 ✅ PASS: RMSE/SE k_inh 0,98, k_d 1,01, α 1,69, β 1,00
python main.py realdata check          # E3 ✅ PASS: Ljung–Box trung vị p 0,27/0,40; LOSO; 6 phân tích nhạy
python main.py realdata paper          # Hình 9–10, bảng, summary.json → outputs/paper/realdata_ds001787/
```

Các bước dài in tiến độ và lưu checkpoint trong `outputs/results/realdata/checkpoints/`, ngắt giữa chừng thì chạy lại cùng lệnh. Kết quả chính (22/40 phiên giữ lại): 1/k_inh = 0,76 phút (CI profile 0,49–1,17); SE Fisher của k_inh 9,9 % nhưng SE theo profile 22 %, dấu hiệu kênh alpha bị sai đặc tả; EEG không cải thiện dự đoán điểm tự chấm ngoài mẫu (E-H2 không đạt); E-H5 không đạt. Tóm tắt cho thầy: [`outputs/paper/realdata_ds001787/TOM_TAT_GUI_THAY.md`](outputs/paper/realdata_ds001787/TOM_TAT_GUI_THAY.md). Số liệu thô: `outputs/results/realdata/` (`fit_results.json`, `boot_results.json`, `check_results.json`); mọi con số trích trong bài: `outputs/paper/realdata_ds001787/summary.json`. Metadata OpenNeuro clone vào `ds001787/` (không vào git), dữ liệu tải vào `data/ds001787/`.

### Bộ dữ liệu thứ hai: OSF 3uszv ([`Q1_pipeline.md`](Q1_pipeline.md) §16, v2.4) — F0–F3 PASS, kết quả cuối 09/11/2026 đã viết vào bài (mục 4.8, Phụ lục H.2)

Kết quả (số cuối 09/11/2026, sau khi xử lý lại 17 phiên novice bằng ICLabel): 48/58 phiên giữ; 1/k_inh = 7,1 phút (5,7–9,1) so với 0,76 trên ds001787, 1/k_d = 0,63 so với 5,0 phút — hai hằng số thời gian đổi chỗ; sai số Fisher của k_inh 8,5 % (dự đoán 6,7 %, profile 11,8 %); EEG lại không cải thiện dự đoán điểm tự chấm; α = 0,79 với CI chứa 0 (F-H3 không đạt); không khác biệt nhóm về k_inh (+0,14 log, CI −0,20…0,47). Bảng so sánh hai bộ: `python main.py osf3uszv compare` → `outputs/paper/comparison/`. Tóm tắt cho thầy: [`outputs/paper/osf3uszv/TOM_TAT_GUI_THAY.md`](outputs/paper/osf3uszv/TOM_TAT_GUI_THAY.md). Số liệu thô: `outputs/results/osf3uszv/`.

Theo yêu cầu thêm dữ liệu của thầy: bộ EEG thiền của Rodriguez-Larios et al. 2021 (*NeuroImage*; OSF 3uszv, CC0), 29 người thiền lâu năm + 29 người mới, mỗi người ~57 phút thiền hơi thở với 40 lần hỏi (2258 probe, 55 giờ EEG, 21 kênh Nexus-32 512 Hz) — phòng thí nghiệm độc lập với ds001787 và đủ lực cho so sánh nhóm (MDE 0,37 log). Cùng mô hình, cùng mã (`model/realdata.py` tham số hoá), cổng F0–F3 và đăng ký trước riêng ([`preregistration/predictions_osf3uszv.md`](preregistration/predictions_osf3uszv.md), khoá 03/11/2026 09:21 UTC; file đã tải trước khi khoá nhưng chỉ cột trigger được đọc — khai báo trong file).

```bash
python main.py osf3uszv fetch --conditions task med rest   # 174 file, 15,35 GB từ OSF, kiểm MD5, tải tiếp được (đã xong)
python main.py osf3uszv ratings        # F0 ✅ 2233/2258 probe hợp lệ (98,9 %); rating = ±độ chắc chắn, −7…7
python main.py osf3uszv design-crb     # F1 ✅ hạng 10/10; CRB(k_inh) 6,7 % gộp, 9,4 % mỗi nhóm
python main.py osf3uszv preregister --yes   # đã khoá
python main.py osf3uszv preprocess     # 58 phiên (đọc 1/4 dòng lặp → 512 Hz, hạ 256 Hz, ICA + ICLabel, đặc trưng)
python main.py osf3uszv fit | boot | check | paper   # F2, F3 → outputs/results/osf3uszv, outputs/paper/osf3uszv
python main.py osf3uszv compare        # hai bộ cạnh nhau, kiểm tra lặp lại R1–R3 → outputs/paper/comparison/
```

### Ba bộ dữ liệu bổ sung ([`Q1_pipeline.md`](Q1_pipeline.md) §17, v2.5) — các cổng trước khi khoá PASS, chưa khoá, chưa tải EEG (30/11/2026)

Thầy yêu cầu thêm thực nghiệm. PhysioNet không có bộ EEG thiền có tự chấm, nên dùng một bộ ngủ của PhysioNet để kiểm đại diện Φ và hai bộ khác cho M1:

| Bộ | Kiểm điều gì | Cổng đã qua | Đăng ký trước | EEG |
|---|---|---|---|---|
| ds007216 (Kucyi, EEG–fMRI + experience sampling, CC0) | M1 đủ 10 tham số trên bộ thứ ba; k_inh ổn định giữa hai buổi quét | D0 ✅ 97,2 % mốc khớp; D1 ✅ CRB(k_inh) 10 % | [`predictions_ds007216.md`](preregistration/predictions_ds007216.md) | 3,56 GB |
| L-FAME (thiền tập trung trước/sau 6 tuần, CC BY-NC) | phần EEG của M1: k_inh khi thiền > khi nghỉ (BQI pt. 51), sau tập > trước tập (T5) | L0 ✅ 118/118 phiên; L1 ✅ CRB(k_inh) 13,6 % | [`predictions_lfame.md`](preregistration/predictions_lfame.md) | 13,7 GB |
| Sleep-EDF Expanded (PhysioNet) | LZc tỉnh > REM > N3 như PCI ở Bảng 4 BQI, thô và khử phổ | S0 ✅ 78 đêm; S1 ✅ 60 người đủ W/R/N3 | [`predictions_sleepedf.md`](preregistration/predictions_sleepedf.md) | ≈ 3,6 GB |

```bash
python main.py ds007216 fetch | ratings | design-crb     # metadata, D0, D1 (đã chạy)
python main.py ds007216 preregister --yes               # sau khi duyệt bản đăng ký trước
python main.py ds007216 fetch --kind eeg && python main.py ds007216 preprocess
python main.py ds007216 fit | boot | check              # D2, D3 → outputs/results/ds007216
python main.py lfame fetch | blocks | design-crb        # L0, L1 (đã chạy); rồi preregister, fetch --kind eeg, preprocess, fit, boot
python main.py sleepedf fetch | hypnograms              # S0, S1 (đã chạy); rồi preregister, fetch --kind eeg, preprocess, analyze
```

### Hướng tiếp theo: "neural design" — mạch neural dấu chấm tĩnh + VHDL ([`hw/README.md`](hw/README.md))

Vòng kín Kalman + LQG của Gói 4 được viết lại thành mạch neural 3 lớp, 6 nơ-ron tuyến tính (làm tròn + bão hoà), chạy một lần mỗi epoch 10 s, mô hình hoá bằng VHDL để chạy neurofeedback thời gian thực trên FPGA.

```bash
python main.py model hardware            # quét số bit (Q4.6 … Q4.18), chọn định dạng, sinh hw/vhdl/gen/{lqg_params_pkg.vhd, vectors.txt}
python -m pytest tests/test_hardware.py  # bản Python bit-exact: 5 test
powershell -ExecutionPolicy Bypass -File hw\run_ghdl.ps1         # mô phỏng VHDL, so từng bit với Python (cần GHDL)
powershell -ExecutionPolicy Bypass -File hw\run_ghdl.ps1 -Wave   # như trên + xuất dạng sóng hw\vhdl\work\*.vcd, *.ghw
```

Kết quả 15/10/2026: định dạng **Q4.8 (13 bit)** đủ, chi phí vòng kín chỉ cao hơn dấu chấm động 0,8 %; dưới 8 bit phân số suy giảm nhanh (6 bit: +40 %). Mã VHDL (`hw/vhdl/`) đã mô phỏng bằng GHDL 6.0.0: **270/270 epoch khớp từng bit với Python**. Cài GHDL, xem dạng sóng bằng Surfer, và việc còn lại (kiểm nhánh bão hoà, tổng hợp FPGA, thay phương trình DMN bằng mạng neural học từ dữ liệu): xem [`hw/README.md`](hw/README.md).

---

## Project structure

```
bqi_project/
├── main.py                        CLI trung tâm: generate-data / run-experiments / test / all / dashboard / model / gates
├── Q1_pipeline_model.md           ★ Pipeline bài Q1: phương pháp, thông số, cổng, khung bài
├── model/                         ★ Bài Q1 — 5 gói kết quả + cổng M0–M2
│   ├── config.py                  Một nguồn duy nhất cho mọi thông số thực nghiệm
│   ├── fisher.py                  Fisher kỳ vọng chính xác, CRB, phổ Rothenberg
│   ├── theory.py                  Gói 1: P1–P5, cổng M0
│   ├── identifiability.py         Gói 2: xác định tham số (Bảng 2)
│   ├── design.py                  Gói 3: bản đồ thiết kế, phục hồi MLE, cổng M1
│   ├── control.py                 Gói 4: LQG vs bang-bang, độ bền, cổng M2
│   ├── sensitivity.py             Gói 5: Sobol (QMC, log, bootstrap)
│   ├── hardware.py                ★ Neural design: mạch neural dấu chấm tĩnh bit-exact, sinh VHDL
│   └── realdata.py                ★ Dữ liệu thật ds001787: E1, fit/boot/check (E2, E3), LOSO, meta-analysis
├── hw/                            ★ Neural design — xem hw/README.md
│   ├── vhdl/                      neuron_pkg, dmn_lqg_core, testbench; gen/ = hằng số + vectơ sinh tự động
│   └── run_ghdl.ps1 / .sh         Mô phỏng GHDL (tuỳ chọn -Wave: xuất dạng sóng)
├── template_latex/                ★ Bản thảo: paper_reference.tex (EN), paper_reference_vi.tex (VI), HUONG_DAN_BIEN_DICH.md
├── bqi/                          Core algorithm package (tái hiện bài BQI)
│   ├── predictive_coding.py      Sec 3.1 — Bayesian Predictive Coding
│   ├── attention.py               Sec 3.3 — SNIS attention (Definition 3.4)
│   ├── bqi_algorithm.py           Sec 4.5 — Algorithm 1 (BQI belief update)
│   ├── com_algorithm.py           Sec 8.2 — Algorithm 2 (COM)
│   ├── iit_phi.py                 Sec 5.1 — Integrated Information Φ
│   ├── pci.py                     Sec 5.2 — Perturbational Complexity Index
│   ├── dmn_ode.py                 Sec 7.2 — DMN/Φ/QoC ODE system
│   ├── meta_analysis.py           Sec 7.3 — Random-effects meta-analysis
│   ├── hopfield.py                Sec 9.2 — Classic/modern Hopfield capacity
│   ├── spectral_graph.py          Sec 4.4/9.4 — Graph theory + Kuramoto
│   └── quantum_decoherence.py     Sec 6 — Open quantum system / Orch-OR
├── datasets/
│   ├── generate_datasets.py       Generates all synthetic datasets (CSV)
│   └── generated/                 Output CSVs (created on first run)
├── experiments/
│   ├── run_all.py                 Runs every algorithm, saves figures + JSON summary (phần BQI)
│   ├── run_model_paper.py         ★ Xuất 8 hình + 3 bảng của bài Q1 → outputs/paper/model
│   └── run_realdata.py            ★ Hình 9–10, bảng, summary.json của phần dữ liệu thật → outputs/paper/realdata_ds001787
├── eeg/                           EEG: loaders/ds001787.py (E0, thiết kế thật), fetch.py, realdata_features.py,
│                                  model_fit.py (Kalman bước thay đổi), gates.py (E0–E3); phần v1.0 (axis, metrics) giữ nguyên
├── preregistration/               predictions_realdata.md (ds001787, đã khoá 19/10/2026); predictions.md (v1.0, hoãn)
├── ds001787/, data/ds001787/      metadata OpenNeuro (clone) và dữ liệu tải về — cả hai ngoài git
├── data/osf3uszv/                 bộ thứ hai (OSF 3uszv): raw/*.txt.cpgz, docs/, derivatives/ — ngoài git; mã ở eeg/loaders/osf3uszv.py,
│                                  eeg/osf_features.py, eeg/fetch_osf.py, model/osf_pipeline.py
├── tests/                         pytest (114 test; test_model.py bài Q1, test_hardware.py mạch, test_realdata.py ds001787, test_osf3uszv.py và test_compare_realdata.py OSF)
├── dashboard/                     Giao diện trực quan Streamlit (python main.py dashboard)
│   ├── app.py                     Điểm vào: điều hướng giữa các trang
│   ├── core.py                    Dùng chung: đăng ký module, màu, chạy CLI/pytest, scorecard
│   └── views/                     overview · lab · data · experiments · tests · model (★ Bài Q1)
├── outputs/
│   ├── paper/model/               ★ KẾT QUẢ BÀI Q1: fig1–fig8, table1–table3, TOM_TAT_GUI_THAY.md
│   ├── results/model/             ★ số liệu thô 5 gói + config_snapshot.json
│   ├── gates/                     ★ M0.json, M1.json, M2.json (PASS/FAIL + timestamp + chi tiết)
│   ├── figures/                   PNG figures reproducing the paper's plots (phần BQI)
│   └── results/                   summary.json with all numeric results (phần BQI)
├── requirements.txt
└── README.md
```

## Quickstart (dùng `main.py` — khuyến nghị)

`main.py` là điểm khởi chạy trung tâm, gộp cả 3 việc: sinh dữ liệu, chạy
thực nghiệm, và chạy test — tất cả điều khiển qua tham số dòng lệnh.

```bash
pip install -r requirements.txt

# Xem hướng dẫn / các lựa chọn hiện có
python main.py info

# Chạy TOÀN BỘ pipeline: sinh dữ liệu -> chạy thực nghiệm -> chạy test
python main.py all --seed 42

# Chỉ sinh dữ liệu tổng hợp (tất cả dataset), với seed tuỳ chỉnh
python main.py generate-data --seed 123

# Chỉ sinh một số dataset cụ thể + tuỳ chỉnh kích thước mẫu
python main.py generate-data --only pci,ode --n-subjects-per-state 60 --n-ode-subjects 1000

# Chạy toàn bộ 10 thực nghiệm/thuật toán, lưu hình PNG + summary.json
python main.py run-experiments --seed 7

# Chỉ chạy một vài thực nghiệm cụ thể
python main.py run-experiments --only bqi,com,hopfield --print-summary

# Chạy bộ test (pytest) — toàn bộ, hoặc lọc theo file/từ khoá
python main.py test
python main.py test --path tests/test_hopfield.py -k "modern" -v

# Xem danh sách dataset đã sinh ra, và xem nhanh nội dung + thống kê 1 dataset
python main.py list-data
python main.py inspect-data --name pci_synthetic_subjects.csv --group-by state

# Mở dashboard trực quan trên trình duyệt (http://localhost:8501)
python main.py dashboard

# Bài Q1 — pipeline mô hình (Q1_pipeline_model.md): 5 gói kết quả, cổng M0–M2
#   M0 (theory)  : mô hình gốc sai nghiệm dừng, M1 nhất quán         -> outputs/gates/M0.json
#   M1 (design)  : CRB có dự đoán được sai số MLE thật (24 ô, nhiều giờ) -> outputs/gates/M1.json
#   M2 (control) : LQG thắng bang-bang / không điều khiển             -> outputs/gates/M2.json
python main.py model theory | identifiability | design | control | sensitivity | figures | all \
       [--seed 42] [--fast] [--n-base 256] [--n-reps 5] [--n-starts 2] [--profiles]
python main.py gates          # trạng thái M0–M2; kết quả số: outputs/results/model; hình: outputs/paper/model
```

### Bảng tham số chính

| Subcommand | Tham số | Ý nghĩa |
|---|---|---|
| `generate-data` | `--seed` | Seed ngẫu nhiên toàn cục (mặc định 42) |
| | `--only` | Danh sách dataset cách nhau bởi dấu phẩy: `pci,ode,meta,kuramoto,quantum,reference_tables` |
| | `--out-dir` | Thư mục ghi CSV (mặc định `datasets/generated`) |
| | `--n-subjects-per-state`, `--n-ode-subjects`, `--n-bootstrap`, `--n-kuramoto-trials`, `--n-quantum-trials` | Kích thước từng dataset |
| `run-experiments` | `--seed` | Seed ngẫu nhiên toàn cục |
| | `--only` | Danh sách thực nghiệm: `bpc,bqi,com,phi,pci,ode,meta,hopfield,spectral,quantum` |
| | `--fig-dir`, `--res-dir` | Thư mục lưu hình / summary.json |
| | `--no-figures` | Chỉ ghi JSON, không lưu PNG (chạy nhanh hơn) |
| `test` | `--path` | File/thư mục test cụ thể (mặc định `tests/`) |
| | `-k/--keyword` | Lọc test theo từ khoá (giống `pytest -k`) |
| | `-x/--stop-on-fail` | Dừng ngay khi có test đầu tiên fail |
| `inspect-data` | `--name` (bắt buộc) | Tên file CSV trong thư mục dữ liệu |
| | `--group-by` | Cột để nhóm khi tính trung bình (vd `state`) |
| `all` | (gộp tham số của `generate-data` + `run-experiments`) | `--skip-tests` để bỏ qua bước test |
| `dashboard` | `--port` | Cổng HTTP của dashboard (mặc định 8501) |
| | `--headless` | Không tự mở trình duyệt (vd khi chạy trên server) |

### Cách chạy thủ công (không qua `main.py`)

Các script gốc vẫn chạy độc lập được nếu muốn:

```bash
python datasets/generate_datasets.py --seed 42 --only pci,ode
python experiments/run_all.py --seed 42 --only bqi,com
pytest tests/ -v
```

## Dashboard (Streamlit)

Giao diện web để chạy toàn bộ pipeline và xem kết quả mà không cần gõ lệnh.
Dashboard gọi lại đúng CLI `main.py` / `pytest` ở trên, nên kết quả giống hệt khi chạy bằng dòng lệnh.

### Cài đặt

`requirements.txt` đã gồm `streamlit>=1.50` và `plotly`. Nếu môi trường đã có Streamlit cũ hơn
(vd Anaconda đi kèm 1.45), cần nâng cấp vì dashboard dùng API mới:

```bash
pip install -U "streamlit>=1.50" plotly
pip install pytest-cov        # tuỳ chọn: bật đo coverage ở trang Kiểm thử
```

### Khởi động

```bash
python main.py dashboard                      # mở http://localhost:8501
python main.py dashboard --port 8600          # đổi cổng
python main.py dashboard --headless           # không tự mở trình duyệt

# hoặc gọi Streamlit trực tiếp (chạy trong thư mục dashboard/ để nhận .streamlit/config.toml)
cd dashboard && streamlit run app.py
```

`python main.py dashboard` tự mở trình duyệt. Khi gọi `streamlit run` trực tiếp, `config.toml` đặt
`headless = true` nên trình duyệt không tự mở — hãy truy cập http://localhost:8501.

Dừng dashboard bằng `Ctrl+C` trong terminal.

### Các trang

| Trang | Chức năng |
|---|---|
| **Tổng quan** | Số liệu dự án, sơ đồ kiến trúc, scorecard đối chiếu các khẳng định của bài báo (tính trực tiếp từ `bqi/`), bảng module |
| **Phòng thí nghiệm** | Chỉnh tham số và chạy trực tiếp từng thuật toán trong 11 module, biểu đồ tương tác |
| **Datasets** | Sinh lại dữ liệu (= `generate-data`), xem log trực tiếp; biểu đồ, bảng, thống kê và tải về từng file CSV |
| **Thực nghiệm** | Chạy toàn bộ hoặc một phần thực nghiệm (= `run-experiments`), xem kết quả chính, so sánh PCI với bài báo, thư viện hình, `summary.json` |
| **Kiểm thử** | Chạy pytest theo file / từ khoá, xem test lỗi kèm chi tiết, test chậm nhất, coverage, lịch sử các lần chạy |
| **Bài Q1 · Pipeline mô hình** | Giải thích pipeline Q1 so với BQI gốc, trạng thái cổng M0–M2, chạy từng bước `model …`, kết quả 5 gói (nghiệm dừng & Bode, Rothenberg + CRB, bản đồ thiết kế, LQG vs bang-bang tương tác, Sobol) |

Ghi chú:

- Khi chạy **một phần** thực nghiệm từ dashboard, kết quả mới được gộp vào `outputs/results/summary.json`
  (CLI `run-experiments --only` thì ghi đè cả file).
- Lịch sử chạy test được lưu ở `outputs/results/test_history.json` (giữ 200 lần gần nhất).
- Trên Windows, nếu terminal báo `UnicodeEncodeError` khi in tiếng Việt, đặt biến môi trường
  `PYTHONIOENCODING=utf-8` trước khi chạy.


## Module-by-module summary

| Module | Paper section | What it implements |
|---|---|---|
| `predictive_coding.py` | 3.1 | Single-level & hierarchical variational free energy, gradient flow, exponential-convergence bound |
| `attention.py` | 3.3 | Scaled dot-product SNIS attention Σ(Q,K,V), multi-head attention |
| `bqi_algorithm.py` | 4.5 | **Algorithm 1**: Phase 1 (prediction errors) → Phase 2 (free-energy minimisation) → Phase 3 (SNIS query & decode) |
| `com_algorithm.py` | 8.2 | **Algorithm 2**: Phase 1 (DMN suppression via closed-loop BCI) → Phase 2 (Φ↑ via free-energy descent) → Phase 3 (SNIS query expansion → QoC) |
| `iit_phi.py` | 5.1 | Brute-force φ(M,P) over all bipartitions via a causal-cut TPM + Earth Mover's Distance; NP-hardness partition counter |
| `pci.py` | 5.2 | LZ76 Lempel-Ziv complexity, PCI = K(s)/L(s), synthetic TMS-EEG generator calibrated per consciousness state |
| `dmn_ode.py` | 7.2 | 3-state ODE system (scipy `solve_ivp`), closed-form steady states, control-vs-meditator simulation |
| `meta_analysis.py` | 7.3 | DerSimonian-Laird random-effects pooling, I² heterogeneity, the 16 published studies as reference data, bootstrap resampling |
| `hopfield.py` | 9.2 | Classic Hebbian Hopfield (linear capacity ~0.14n), modern softmax Hopfield (~e^{n/2}), Transformer-attention equivalence |
| `spectral_graph.py` | 4.4, 9.4 | Watts-Strogatz brain graph, Fiedler value, small-world index σ, global efficiency, Kuramoto synchrony simulation |
| `quantum_decoherence.py` | 6 | Von Neumann entropy S(ρ) under Lindblad dephasing, Orch-OR collapse timescale τ = ℏ/E_G |

## Datasets generated

Running `datasets/generate_datasets.py` produces, in `datasets/generated/`:

- `pci_synthetic_subjects.csv` — per-subject PCI values (9 states × 40 subjects) from simulated TMS-EEG + real LZ-complexity computation
- `ode_params_synthetic_subjects.csv` — 500 synthetic subjects' ODE parameter estimates sampled around the published CIs
- `dmn_meta_analysis_bootstrap.csv` — 5000 bootstrap-resampled pooled effect sizes
- `kuramoto_synthetic_trials.csv` — Kuramoto order-parameter trials across 6 states × 3 frequency bands
- `quantum_decoherence_synthetic.csv` — entropy trajectories across Hilbert-space dimensions × decoherence rates
- `reasoning_taxonomy_reference.csv`, `psychiatric_disorders_reference.csv` — structured reference tables
- `*_paper_reference.csv` — the paper's own published table values, for side-by-side comparison

## Validating against the paper

`experiments/run_all.py` prints/saves, for each algorithm, a sanity check
against the paper's qualitative claims, e.g.:

- Hierarchical BPC prediction-error energy → 0 (belief converges)
- BQI Algorithm 1's free energy F decreases monotonically to a minimum
- COM Algorithm 2: DMN activity ↓, Φ ↑, QoC → target
- Simulated PCI: Coma < Propofol > NREM < wakefulness ≈ meditation ≈ NDE (ordering, not magnitude)
- Meta-analysis: pooled Cohen's d ≈ 1.5–1.7 (paper reports 1.70), I² in the 30–45% range (paper reports 31%)
- Modern Hopfield / Transformer attention retrieval error stays ~0 far beyond classic Hopfield's collapse point
- Meditation-transformed graph has higher global efficiency than baseline
- Entropy S(ρ) rises monotonically toward ln(dim) under decoherence, faster for larger γ

## Caveats

- `iit_phi.py` is exponential in system size (`2^n` partitions) and is only
  intended for small demonstration systems (n ≤ ~8), exactly as the paper's
  own NP-hardness proposition predicts.
- All "biological" parameter values (precisions, coupling strengths, decay
  rates) are either taken directly from the paper's tables or chosen to
  produce paper-consistent qualitative behaviour; they are not fit to real
  neuroimaging data.
