# Hướng dẫn biên dịch bài 2 (IEEE Access)

Thư mục `ACCESS_latex_template_20260513/` chứa hai bản của cùng một bài, *From Equations to Electrodes: A Preregistered Test of the Brain-as-a-Query-Interface Model of Meditation on Three Open EEG Datasets*:

| File chính | Ngôn ngữ | Kết quả | Ghi chú |
|---|---|---|---|
| `access.tex` | Tiếng Anh | `access.pdf`, 19 trang | Bản để nộp, class `ieeeaccess.cls` |
| `access_vi.tex` | Tiếng Việt | `access_vi.pdf`, 19 trang | Cùng số liệu, hình, bảng, tài liệu; class `ieeeaccessvi.cls`; **không nộp** |

Thư mục này tự chứa đủ mọi thứ (hình nằm trong `figures/`), nên có thể nén cả thư mục để đưa lên Overleaf hay gửi đi.

## 1. Cấu trúc

```
access.tex            file khung tiếng Anh: chỉ \input các file con
access_vi.tex         file khung tiếng Việt
preamble.tex          gói, macro (\kinh, \kd, \sA, ...), \graphicspath{{figures/}}; dùng chung cho hai bản
frontmatter.tex       tiêu đề, tác giả, e-mail, tóm tắt, từ khoá        (_vi: bản tiếng Việt)
sections/             1_introduction ... 7_conclusion, 8_appendices       (sections_vi/: bản tiếng Việt)
biography.tex         tiểu sử tác giả                                      (_vi: bản tiếng Việt)
references.bib        tài liệu tham khảo, dùng chung; kiểu IEEEtran.bst
figures/              8 file PDF của 5 hình (bản sao từ ../outputs/paper/*/)
ieeeaccess.cls        class của IEEE Access (đã đổi \hbox to 0pc thành \rlap để log không báo tràn lề; bố cục không đổi)
ieeeaccessvi.cls      bản sao cho tiếng Việt: mã chữ T5 (vntex), nhãn HÌNH/BẢNG/PHỤ LỤC
t1*.fd, t5*.fd, *.pfb, *.tfm, *.map   font của template (Times, Formata, Giovanni) và ánh xạ sang T5
access_sample_original.tex   file mẫu gốc của template, chỉ để tham khảo
```

Thứ tự trong PDF: tóm tắt → I–VII → tài liệu tham khảo → tiểu sử tác giả → phụ lục A–C.

## 2. Yêu cầu

- MiKTeX (Windows) hoặc TeX Live 2022 trở lên. Máy hiện tại có MiKTeX tại `C:\Users\HP\AppData\Local\Programs\MiKTeX\miktex\bin\x64\`.
- Dùng **pdflatex** và **bibtex** cho cả hai bản (không cần XeLaTeX).
- Lần đầu, MiKTeX có thể hỏi cài thêm gói (`cite`, `booktabs`, `vntex`, ...). Chọn **Install**, hoặc bật *Always install missing packages on-the-fly* trong MiKTeX Console.

## 3. Biên dịch trên máy

Mở terminal **trong thư mục này** (đường dẫn hình và font là tương đối). Mỗi bản cần bốn lệnh: pdflatex tạo file `.aux`, bibtex tạo danh mục tài liệu `.bbl`, rồi pdflatex hai lần để số trích dẫn, số hình, số bảng ổn định.

**Bản tiếng Anh**
```
pdflatex -interaction=nonstopmode access.tex
bibtex access
pdflatex -interaction=nonstopmode access.tex
pdflatex -interaction=nonstopmode access.tex
```

**Bản tiếng Việt**
```
pdflatex -interaction=nonstopmode access_vi.tex
bibtex access_vi
pdflatex -interaction=nonstopmode access_vi.tex
pdflatex -interaction=nonstopmode access_vi.tex
```

Nếu chỉ sửa chữ (không thêm trích dẫn mới), chạy pdflatex hai lần là đủ. Khi thêm hoặc bỏ một `\cite`, phải chạy lại cả bốn lệnh.

## 4. Biên dịch trên Overleaf

1. Nén cả thư mục `ACCESS_latex_template_20260513/` thành `.zip` (bỏ các file `.aux`, `.log`, `.out`, `.blg` nếu muốn).
2. Overleaf → *New Project* → *Upload Project* → chọn file zip.
3. *Menu* → *Compiler*: **pdfLaTeX**; *Main document*: `access.tex` (hoặc `access_vi.tex` cho bản tiếng Việt).
4. Bấm *Recompile*. Overleaf tự chạy bibtex.

## 5. Kiểm tra sau khi biên dịch

Bản biên dịch sạch hiện tại cho kết quả sau, nên đối chiếu sau mỗi lần sửa:

```
grep -c "^!" access.log                                   # 0  (không lỗi)
grep -c "Overfull" access.log                             # 0  (không tràn lề)
grep -c "Reference.*undefined\|Citation.*undefined" access.log   # 0  (không thiếu tham chiếu)
grep -c "Warning--" access.blg                            # 0  (bibtex không cảnh báo)
```

Log vẫn còn vài dòng `LaTeX Font Warning: Font shape ... undefined`: đó là thay font tự động của template, không ảnh hưởng gì.

## 6. Cập nhật hình

Hình trong `figures/` là **bản sao**. Khi vẽ lại hình ở thư mục gốc dự án, phải chép lại:

| File trong `figures/` | Sinh bằng lệnh (chạy ở thư mục gốc) | Nằm ở |
|---|---|---|
| `fig1_pred_vs_achieved.pdf`, `fig2_ou_timescale.pdf` | `python experiments/eeg_paper_figs.py` | `outputs/paper/eeg/` |
| `fig9_realdata_session.pdf`, `fig10_realdata_profiles.pdf` | `python main.py realdata paper` | `outputs/paper/realdata_ds001787/` |
| `fig11_osf_session.pdf`, `fig12_osf_profiles.pdf` | `python main.py osf3uszv paper` | `outputs/paper/osf3uszv/` |
| `fig13_ds007216_session.pdf`, `fig14_ds007216_profiles.pdf` | `python main.py ds007216 paper` | `outputs/paper/ds007216/` |

Chép lại (Git Bash, ở thư mục gốc dự án):
```
cp outputs/paper/eeg/fig*.pdf outputs/paper/realdata_ds001787/fig*.pdf outputs/paper/osf3uszv/fig*.pdf outputs/paper/ds007216/fig*.pdf ACCESS_latex_template_20260513/figures/
```

Mọi con số trong bài lấy từ `outputs/paper/*/summary.json` và `outputs/paper/comparison/comparison.json`; khi chạy lại pipeline, phải đối chiếu lại các bảng.

## 7. Lưu ý khi sửa nội dung

- Sửa bản tiếng Anh trước, rồi sửa bản tiếng Việt cho khớp: cùng nhãn `\label`, cùng khoá `\cite`, cùng con số (bản Việt dùng dấu phẩy thập phân: 0,76; trong công thức viết `0{,}76`).
- Chữ tiếng Việt trong công thức phải bọc bằng `\text{...}` (ví dụ `\text{phút}^{-1}`), không dùng `\mathrm{...}` vì sẽ mất dấu.
- Trong `\texttt{...}`, hai gạch nối viết là `-{}-` (ví dụ `-{}-yes`), nếu không LaTeX in thành một gạch dài.
- Đường dẫn file dài nên viết bằng `\path{...}` để được ngắt dòng.
- Bản tiếng Việt không dùng `\PARstart`.
- Dòng *Date of publication xxxx 00, 0000* và DOI `10.1109/ACCESS.2026.0000000` để nguyên như mặc định của template; IEEE sẽ điền khi bài được nhận.

## 8. Khi nộp bài

- Nộp bản tiếng Anh: `access.tex`, các file con (`preamble.tex`, `frontmatter.tex`, `sections/`, `biography.tex`), `references.bib` và `access.bbl`, thư mục `figures/` và `tacgia/` (ảnh tác giả), và `access.pdf`.
- Không nộp `access_vi.tex`, `ieeeaccessvi.cls`, `sections_vi/`, các file `*_vi.tex`.
- Trước khi nộp còn phải hoàn thiện tiểu sử tác giả thứ nhất trong `biography.tex` (hiện chỉ có một câu tạm, chưa có ảnh).
