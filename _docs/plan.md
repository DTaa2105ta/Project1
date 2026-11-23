# PLAN.md — HSS-IAD × Dinomaly2: kiểm tra phát hiện lỗi nhỏ trên chi tiết đúc

> Phiên bản: v0.4 (chốt O1, O2, O3, O5, O6, O7; chọn tech stack mục 11; chốt quy tắc chọn cấu hình 7.6) · Ngày: 2026-11-23 · Trạng thái: MVP planning
> Tài liệu này thống nhất **vấn đề, phạm vi, giao thức thực nghiệm, tiêu chí hoàn thành** của MVP.
> Tech stack đã chọn ở mục 11; **architecture chi tiết chưa chốt**. Mọi thay đổi ghi vào mục 14.

Cách đọc nhãn bằng chứng dùng xuyên suốt:

| Nhãn | Nghĩa |
|---|---|
| **[P]** | Nêu trong paper/repo (bằng chứng nghiên cứu, chưa tự kiểm lại) |
| **[M]** | Đo trực tiếp trên dữ liệu của dự án (bằng chứng thực nghiệm của ta) |
| **[H]** | Giả thuyết, chưa kiểm chứng |
| **[A]** | Giả định kỹ thuật/kỹ nghệ, cần xác nhận |

---

## 1. Mục đích dự án

Dự án cá nhân theo hướng **Research-to-Engineering** cho Industrial AI / kiểm tra chất lượng. Ba lớp giá trị:

1. **Hiểu nghiên cứu:** hiểu bài toán của HSS-IAD, cơ chế Dinomaly2, và Dinomaly2 giải quyết được thách thức nào, không giải quyết được thách thức nào.
2. **Năng lực kỹ nghệ:** biến phát hiện thành pipeline chạy được, đo được, so sánh được baseline với cải tiến, có phân tích lỗi.
3. **Kết quả trình bày được:** một demo trực quan, có số liệu, giải thích được vì sao chọn gì, thử gì, điều gì hiệu quả và điều gì không.

**Không phải mục tiêu:** chỉ chạy lại Dinomaly2 để lấy một con số; tạo đóng góp học thuật mới nếu không đủ cơ sở (một đóng góp kỹ nghệ được chứng minh tốt là đủ).

**Nguyên tắc kết quả âm:** kết quả âm (Dinomaly2 yếu trên dữ liệu này, một cải tiến không hiệu quả) là sản phẩm hợp lệ nếu được đo đúng và giải thích rõ.

---

## 2. Phát biểu dự án (Achieve X, measured by Y, through Z)

**Tổng quát.**
- **X:** Phát hiện và định vị đáng tin cậy các lỗi bề mặt **rất nhỏ** trên chi tiết đúc (HSS-IAD, Casting 1–3), và đưa ra quyết định vận hành OK / XEM LẠI / NG có kiểm soát.
- **Y:** Các chỉ số mức ảnh và mức pixel (mục 8), tỉ lệ bỏ sót ở mức báo nhầm cho trước, đều **kèm khoảng tin cậy**, so với baseline do chính ta tái tạo, trên tập dev và holdout theo protocol mục 7.
- **Z:** Đo-lường có kỷ luật quanh Dinomaly2: tái tạo baseline, quét độ phân giải và cách gộp điểm, tối đa 4 vòng cải tiến (kaizen) có giả thuyết đăng ký trước, hiệu chuẩn ngưỡng ba trạng thái, phân tích các ca sai tại hiện trường (genba), và một demo end-to-end.

**Các mục tiêu thành phần.** Target định lượng **chưa đặt**; chỉ đặt sau khi có baseline (mục 9).

| # | Achieve (X) | Measured by (Y) | Through (Z) |
|---|---|---|---|
| O1 | Giảm bỏ sót lỗi nhỏ so với baseline | Chênh lệch ghép cặp (paired) so với baseline trên dev với khoảng tin cậy 95%; chỉ số chính theo mục 8 | Vòng 0 và các vòng kaizen |
| O2 | Quyết định ba trạng thái có kiểm soát | Đường cong tỉ lệ bỏ sót – tỉ lệ XEM LẠI, lặp nhiều lần chia để thấy phân phối | Hiệu chuẩn trên dev |
| O3 | Hiểu vì sao model sai | % ca bỏ sót/báo nhầm có nhãn nguyên nhân (5-Why) và có ảnh đối chiếu | Genba walk trên các ca sai |
| O4 | Tái lập và chạy được | Từ một run-id tái tạo lại số liệu trong dao động giữa các seed; demo truy cập được và dùng thử được | Quy trình có phiên bản hóa |
| O5 | Minh bạch chi phí | GPU-giờ và chi phí mỗi run | Ghi tự động mỗi run |

---

## 3. Phạm vi MVP

### 3.1 Trong phạm vi
- Dữ liệu: **HSS-IAD, Casting 1–3** (thư mục `Casting_class1..3` trong bản tải về; **ánh xạ sang C1–C3 của paper đã được chủ dự án xác nhận là đúng, 2026-11-23, quyết định O5**; xác nhận này là của chủ dự án, chưa được ta tự kiểm lại bằng dữ liệu).
- Phương pháp: **Dinomaly2** (repo `guojiajeremy/Dinomaly2`) làm baseline; các biến thể có giả thuyết rõ.
- Một model dùng chung cho 3 class (multi-class) là mặc định; train riêng từng class là thí nghiệm độc lập (K-D).
- Phân tích lỗi, hiệu chuẩn ngưỡng, demo, tài liệu.

### 3.2 Ngoài phạm vi (chưa mở rộng nếu chưa qua cổng MVP, mục 10)
- Các subclass khác của HSS-IAD (KolektorSDD, KolektorSDD2, STEEL, Magnetic-tile-defect).
- Các dataset khác, dữ liệu 3D, đa góc nhìn.
- Dữ liệu nội bộ DENSO hoặc giả định về quy trình DENSO. Tuyệt đối không.
- Train lại backbone từ đầu; mục đích thương mại.
- Mở rộng scope trước khi chứng minh giá trị hướng hiện tại.

---

## 4. Bằng chứng nền

### 4.1 HSS-IAD **[P]**
- 8.580 ảnh chi tiết kim loại, nhãn mức pixel (STEEL sinh từ bbox), 7 subclass (3 vật thể, 4 texture). Ảnh train chỉ có ảnh tốt; tập test **cố ý có "ảnh tốt khó"** (vảy oxit, vết gia công, dầu, xỉ, lỗ ren). Có kèm ảnh foreground để sinh bất thường tổng hợp.
- Thất bại điển hình theo tác giả: cấu trúc bình thường bị nhầm là lỗi; phương pháp dựng lại ảnh dính "đường tắt đồng nhất" (identity shortcut).
- Dinomaly v1 (không phải v2) trên HSS-IAD: I-AUROC / P-AP / AU-PRO = 77,7 / 22,5 / 54,8 ở multi-class và 79,5 / 25,2 / 59,3 khi train riêng.
- **Không có số Dinomaly2 trên HSS-IAD** theo các tìm kiếm của dự án. Repo dataset không ghi license (xem O6, mục 12).

### 4.2 Dinomaly2 **[P]**
- Phương pháp dựng lại, thuần Transformer: encoder DINOv2-with-registers đóng băng, bottleneck có nhiễu, decoder dùng linear attention, "loose reconstruction" và "loose loss". Context-aware recentering là thành phần mới duy nhất so với v1.
- Cấu hình mặc định: ảnh 392², điểm ảnh = trung bình 1% pixel nóng nhất (0,1% ở Real-IAD), một model multi-class cho mỗi dataset.
- Repo ở trạng thái "preview": README nói một số cấu hình chưa đúng hệt paper, chưa có trọng số công bố, chưa có script inference riêng. Một số issue mở chưa có phản hồi.
- Điểm công bố rất cao trên benchmark bão hòa (MVTec AD, VisA...), yếu hơn ở một số miền khác (MIAD, Uni-Medical...). Bằng chứng từ một phương pháp họ hàng (INP-Former) cho thấy điểm cao trên benchmark dễ không chuyển sang dữ liệu khó.

### 4.3 Dữ liệu Casting của ta **[M]** (từ script phân tích v1; chờ chạy lại bản v2)

| | class1 | class2 | class3 | Gộp |
|---|---|---|---|---|
| Kích thước ảnh | 1024×1024 | 1024×1024 | 1024×1024 | |
| train (tốt) | 440 | 1242 | 341 | 2023 |
| test tốt | 12 | 39 | 18 | 69 |
| test lỗi | 19 | 49 | 23 | 91 |
| Mask ghép được | 19/19 | 49/49 | 23/23 | 91/91 |
| Diện tích lỗi trung vị / ảnh | 0,61% | 0,35% | 0,27% | |
| Số vùng lỗi trung vị / ảnh | 14 | 9 | 6 | |
| Vùng lỗi lớn nhất trung vị, ở 392px (đơn vị: patch 14px) | 0,44 | 0,43 | 0,58 | |
| Ảnh lỗi có vùng lớn nhất < 1 patch, ở 392px | 89% | 78% | 91% | |
| Vùng lớn nhất trung vị, ở 644px | 1,20 | 1,15 | 1,57 | |
| Độ sáng train → test tốt (thang 0–255) | 33,4 → 47,1 | 42,6 → 44,4 | 33,4 → 36,1 | |

Ghi chú:
- Ảnh thật là JPEG; ảnh foreground (`DISthresh`, PNG xám) có 440 / 1242 / 95 ảnh cho 3 class (class3 chỉ có 95 so với 341 ảnh train, chưa rõ lý do).
- Bằng mắt (người dùng xác nhận): lỗi nhìn thấy được và mask khoanh đúng vùng lỗi.
- Ước lượng suy ra (không phải thực nghiệm): ở 1022px (5329 token, gấp 6,8 lần 392px) vùng lớn nhất trung vị khoảng 3,0 / 2,9 / 3,9 patch.
- Lệch sáng class1 (+13,7 mức xám) dựa trên chỉ 12 ảnh test tốt, chưa chắc chắn.
- Kiểm tra ảnh trùng giữa train và test: bản v1 dùng hash thô nên chưa kết luận; chờ bản v2 (sha256 + so thumbnail).
- Số ảnh thật đếm được trên toàn dataset (12.075, không tính mask và foreground) khác README (8.580); chưa giải thích được. (Chủ dự án đã xác nhận ánh xạ class ở O5, nhưng chênh lệch số lượng này và con số 95 của foreground class3 vẫn chưa được giải thích.)

---

## 5. Câu hỏi nghiên cứu

- **RQ1.** Với lỗi nhỏ hơn một patch ở cấu hình mặc định, độ phân giải đầu vào và cách gộp điểm ảnh ảnh hưởng thế nào đến phát hiện và định vị? **[H]**
- **RQ2.** Dinomaly2 có thu hẹp khoảng cách mà HSS-IAD nêu ra cho Dinomaly v1 (đường tắt đồng nhất, ảnh tốt khó) hay không? **[H]**
- **RQ3.** Với rất ít ảnh test, ngưỡng OK / XEM LẠI / NG có thể hiệu chuẩn đáng tin đến mức nào, và khoảng tin cậy thật sự rộng bao nhiêu? **[H]**
- **RQ4.** Cái giá về tốc độ khi tăng độ phân giải là bao nhiêu (đường đánh đổi độ phân giải – độ trễ)? **[H]**

---

## 6. Gap đã xét

Ưu tiên MVP: **A + B**; C, D, E, F là ứng viên cho kaizen.

| Gap | Bằng chứng | Dinomaly2 giải quyết chưa | Độ khó 2–3 tuần |
|---|---|---|---|
| **A.** Lỗi nhỏ, độ phân giải, cách gộp điểm | [M] mạnh | Chưa rõ; hai mặc định đang bất lợi **[H]** | Làm được (vòng 0) |
| **B.** Hiệu chuẩn ngưỡng 3 trạng thái | [M] số ảnh tốt rất ít | Không có cơ chế | Làm được; kết quả sẽ có CI rộng |
| **C.** Báo nhầm do ảnh tốt khó | [P] paper nêu; [M] chưa thấy ca cụ thể | Có thể giúp một phần **[H]** | Cần genba xem tay |
| **D.** Multi-class so với train riêng | [P] chênh nhẹ ở v1 | Tác giả tuyên bố mạnh ở multi-class **[P]** | Rẻ: thêm 3 lần train |
| **E.** Lệch điều kiện chụp (độ sáng) | [M] yếu (12 ảnh) | Không | Làm được nếu kiểm soát tốt |
| **F.** Tile/cắt ô ở độ phân giải gốc | Chưa có | Không | Chỉ nếu A thất bại |

---

## 7. Protocol thực nghiệm (đã chốt, đóng băng)

### 7.1 Vòng 0
- **Độ phân giải:** 392 / 644 / 1022. (392 = mặc định paper, làm mốc so sánh.)
- **Cách gộp điểm ảnh:** Top 1% / Top 0,1% / Max.
- **9 tổ hợp, chỉ 3 lần train**, vì gộp điểm áp dụng sau suy luận.
- Báo cáo **cả 9 tổ hợp**, không chỉ tổ hợp thắng.
- **Cổng khả thi (smoke test):** trước khi train đầy đủ, kiểm tra 1022px chạy được và đo VRAM, tốc độ ở từng độ phân giải. Nếu 1022 không khả thi, ghi lý do và đề xuất mức thay thế vào mục 14; không tự thay đổi âm thầm. **[A]** (thích ứng vị trí và RoPE ở độ phân giải khác 392 chưa kiểm chứng).

### 7.2 Chia dữ liệu
- Chia ảnh **test chính thức** thành **dev 60% / holdout 40%**.
- Ảnh train (chỉ ảnh tốt) dùng để train model; không tham gia chia này.
- Phân tầng theo class **và theo nhãn (tốt/lỗi)**; hạt giống cố định; file chia được lưu và gắn mã băm (hash) vào mọi run.
- Ảnh gần trùng nhau (nếu P0 phát hiện) phải nằm cùng một phía của split (xem 7.6, O2).
- Số lượng xấp xỉ: dev ≈ 55 ảnh lỗi và ≈ 41 ảnh tốt; holdout ≈ 36 ảnh lỗi và ≈ 27 ảnh tốt (gộp 3 class). Ở từng class, holdout chỉ vài ảnh (class1 ≈ 7 lỗi / 5 tốt), nên **chỉ số gộp mới có ý nghĩa thống kê**.

### 7.3 Kỷ luật holdout
- Holdout **chỉ mở một lần**, ở cuối, để đánh giá cuối cùng.
- Không dùng holdout để chọn model, ngưỡng hay siêu tham số. Số lần mở holdout được ghi và đếm.
- Với 36 ca lỗi trong holdout, khi 0 ca sót thì cận trên 95% của tỉ lệ bỏ sót thật vẫn khoảng **8,0%** (tính bằng công thức). Do đó holdout chỉ dùng để **kiểm tra chống học vẹt**, không dùng để khẳng định con số chính xác.

### 7.4 Vòng kaizen (tối đa 4)
Mỗi vòng **phải đăng ký trước khi chạy**:
1. **Giả thuyết** (một câu, kiểm chứng được).
2. **Tiêu chí thành công** (xem 9.1), gồm chỉ số nào trong nhóm chỉ số chính (mục 8) mà giả thuyết nhắm tới.
3. **Phương pháp đánh giá** (chỉ số, dữ liệu, so sánh ghép cặp nào).
4. **Nguy cơ rò rỉ/thiên lệch chọn lọc** và cách giảm.
Sau chạy: ghi kết quả, quyết định giữ hay bỏ và lý do. Không đổi tiêu chí sau khi đã thấy kết quả.

### 7.5 Đánh giá
- **Một bộ đánh giá duy nhất** (cùng mã tính chỉ số) cho mọi model.
- So sánh ghép cặp (cùng ảnh) và bootstrap để lấy khoảng tin cậy.
- Mọi phép so sánh với paper: chỉ chấm trên **toàn bộ test chính thức một lần sau khi mở holdout**, ghi rõ là số tham khảo, không dùng để chọn.

### 7.6 Làm rõ protocol
**Đã chốt:**
- **Chỉ số chính của vòng 0 (O1, chủ dự án chốt 2026-11-23): dùng tất cả**, tức I-AUROC, AU-PRO (@0.05 và @0.30) và FNR tại FPR cố định, là nhóm chỉ số chính đồng hạng (co-primary). Chi tiết ở mục 8.

**Đã chốt thêm (2026-11-23):**
- **O2:** phân tầng theo class × (tốt/lỗi); chấm toàn bộ test chính thức một lần sau khi mở holdout, chỉ để so với paper (7.5). Ảnh gần trùng nhau (kết quả kiểm ở P0) phải nằm **cùng một phía** của split, nếu không sẽ rò rỉ dev sang holdout.
- **O3:** một model chung cho 3 class ở vòng 0; train riêng từng class là thí nghiệm độc lập (gap D), chỉ chạy nếu còn thời gian. Ngưỡng hiệu chuẩn là một ngưỡng chung cho cả 3 class (số ảnh quá ít để hiệu chuẩn riêng); hệ quả là khoảng tin cậy theo từng class sẽ rộng.
- **Quy tắc chọn cấu hình xuất phát từ 9 tổ hợp (hệ quả của việc chốt cả nhóm chỉ số):** vì không còn một chỉ số duy nhất để xếp hạng, xếp hạng 9 tổ hợp theo từng chỉ số co-primary trên dev rồi lấy **trung bình hạng** (có trọng số, mặc định bằng nhau); tổ hợp có trung bình hạng thấp nhất được chọn. Chi tiết:
  - **Điểm bằng nhau lấy hạng trung bình.** AU-PRO tính từ bản đồ nhiệt nên, nếu gộp điểm áp dụng sau suy luận như 7.1 giả định, ba cách gộp ở cùng một độ phân giải có cùng AU-PRO; khi đó cách gộp điểm chỉ do các chỉ số mức ảnh (I-AUROC, FNR@FPR) quyết định, còn độ phân giải do cả bốn chỉ số quyết định. Điều này cần xác minh ở P1 **[A]**. FNR@FPR cũng thô nên hay bằng nhau.
  - **Trọng số mặc định bằng nhau theo từng chỉ số** (hai chỉ số khoanh vùng AU-PRO@0.05 và @0.30 cùng hai chỉ số mức ảnh), nên khoanh vùng chiếm một nửa trọng số. Đây là hệ quả của việc chốt "dùng tất cả" ở O1; có thể đổi qua cấu hình (xem dưới) nhưng phải đổi trước khi train.
  - **Thế nào là "sát nhau":** chênh trung bình hạng **≤ 0,5** (heuristic của ta, chưa có cơ sở thực nghiệm **[A]**). Khi sát nhau, ghi cả hai và chọn tổ hợp rẻ hơn, theo thứ tự độ trễ rồi VRAM.
  - **Báo cáo thêm, không dùng để chọn:** bootstrap lại xếp hạng trên các mẫu dev để cho thấy cấu hình được chọn ổn định đến đâu. Việc này chạy trên CPU từ điểm đã lưu.
- **Cơ chế file cấu hình cho quy tắc chọn:** mọi tham số của quy tắc trên nằm trong file cấu hình (cùng file với `fpr_targets`), không gắn cứng trong code:

  | Tham số cấu hình | Mặc định | Ý nghĩa |
  |---|---|---|
  | `selection.metrics` | I-AUROC, AU-PRO@0.05, AU-PRO@0.30, FNR@FPR | Danh sách chỉ số co-primary dùng để xếp hạng |
  | `selection.weights` | bằng nhau (1 cho mỗi chỉ số) | Trọng số của từng chỉ số trong trung bình hạng |
  | `selection.tie_handling` | `average_rank` | Cách xử lý điểm bằng nhau |
  | `selection.close_gap` | `0.5` | Ngưỡng chênh trung bình hạng để coi là sát nhau |
  | `selection.cost_tiebreak` | độ trễ, VRAM | Thứ tự phá thế hòa theo chi phí |
  | `fpr_targets` | `[0.05]` | Giá trị FPR cho FNR@FPR (O7) |

  Quy tắc đóng băng áp dụng cho **toàn bộ** các tham số này: chốt trước khi train, hash cùng cấu hình trong mỗi run, đổi sau khi đã thấy kết quả phải ghi ở mục 14 và không được dùng để chọn lại cấu hình đã chọn. Mỗi run phải ghi lại giá trị thực tế của chúng.
- **Giá trị FPR cố định (O7, đã chốt 2026-11-23):** **FPR = 5%**. Giá trị này nằm trong **file cấu hình** (danh sách `fpr_targets`, mặc định `[0.05]`), không gắn cứng trong code. Thêm giá trị mới (ví dụ 10%) chỉ là sửa cấu hình. Vì FNR@FPR là chỉ số đồng hạng dùng để xếp hạng ở 7.6, danh sách này **phải đóng băng trước khi train** và được hash cùng cấu hình mỗi run; đổi sau khi đã thấy kết quả phải ghi ở mục 14 và không được dùng để chọn lại cấu hình đã chọn.

---

## 8. Chỉ số

| Chỉ số | Đo gì | Ghi chú | Vai trò (O1) |
|---|---|---|---|
| I-AUROC | Phân biệt ảnh lỗi/tốt (mức ảnh) | 50% là đoán mò | **Chính** |
| AU-PRO | Bản đồ nhiệt khoanh đúng chỗ lỗi (mức vùng) | Báo cả AU-PRO@0.05 và @0.30 **[P-họ hàng]** | **Chính** (hai ngưỡng) |
| FNR tại FPR cố định | Bỏ sót bao nhiêu khi chấp nhận báo nhầm ở mức cho trước | Gần nhà máy nhất; giá trị FPR xem O7 | **Chính** |
| P-AP | Bản đồ nhiệt khoanh đúng chỗ lỗi (mức pixel) | Báo đủ, không dùng để xếp hạng/chọn | Phụ (báo cáo) |
| Recall theo kích thước lỗi | Bỏ sót nhiều ở lỗi cỡ nào | Chia nhóm theo số patch | Phụ (chẩn đoán) |
| Độ trễ, VRAM, chi phí | Giá phải trả của mỗi cấu hình | Đo mỗi run; dùng làm tiêu chí phá thế hòa | Phụ (chi phí) |

**Chỉ số chính cho vòng 0: đã chốt (O1)**: toàn bộ nhóm "Chính" ở trên, đồng hạng. Cách xếp hạng và chọn xem 7.6. Lưu ý thống kê khi dùng nhiều chỉ số chính: xem 9.1.

---

## 9. Tiêu chí thành công

### 9.1 Quy tắc, không phải con số
- Chưa đặt target định lượng cho đến khi **baseline được tái tạo và chấm trên dev**. Target đặt sau thí nghiệm sơ bộ.
- Một cải tiến được coi là **có bằng chứng** khi chênh lệch ghép cặp so với baseline có khoảng tin cậy 95% không chứa 0 trên dev (gộp 3 class), và không làm kết quả tệ đi rõ rệt ở class nào. Chênh lệch nằm trong khoảng tin cậy ghi là "chưa có bằng chứng".
- Chọn giữa các tổ hợp/cải tiến theo quy tắc đã đăng ký trước (7.6 cho vòng 0; đăng ký riêng cho từng vòng kaizen, nêu rõ chỉ số nhắm tới); các chỉ số còn lại báo cáo, không dùng để lách.
- **Nhiều chỉ số chính (hệ quả của O1):** tuyên bố "có bằng chứng" chỉ tính trên (các) chỉ số mà vòng đó đã đăng ký là mục tiêu. Nếu tuyên bố trên nhiều chỉ số cùng lúc, hoặc ghi rõ đã hiệu chỉnh đa so sánh (ví dụ Bonferroni), hoặc ghi rõ chưa hiệu chỉnh. Một chỉ số chính khác tệ đi rõ rệt (CI không chứa 0, theo hướng xấu) phải được nêu cùng kết luận. **[A]**

### 9.2 MVP hoàn thành khi (Definition of Done)
1. Baseline Dinomaly2 được tái tạo và đánh giá, kèm mô tả mọi chỗ khác paper.
2. Kết quả đủ 9 tổ hợp của vòng 0 với khoảng tin cậy.
3. Ít nhất 1 vòng kaizen được đăng ký, chạy, kết luận (tối đa 4).
4. Hiệu chuẩn ngưỡng 3 trạng thái trên dev, kèm khoảng tin cậy.
5. Phân tích lỗi tại hiện trường: các ca bỏ sót và báo nhầm có ảnh đối chiếu và nhãn nguyên nhân.
6. Holdout mở đúng một lần; kết quả báo cáo đúng với cảnh báo thống kê ở 7.3.
7. Demo end-to-end chạy được và dùng thử được (mục 10.4); một người ngoài tái tạo được từ tài liệu.
8. Tài liệu: kiến trúc, phương pháp, đánh đổi, kết quả (kể cả kết quả âm).

---

## 10. Lộ trình theo giai đoạn (2–3 tuần)

Mỗi giai đoạn có cổng ra; chưa gắn công nghệ.

| Giai đoạn | Nội dung | Cổng ra |
|---|---|---|
| **P0. Khởi động và kiểm tra dữ liệu** (đầu tuần 1) | Chạy lại script phân tích bản v2; xác nhận ảnh trùng và foreground (ánh xạ class đã xác nhận ở O5); đóng băng file chia dev/holdout; O1, O2, O3, O7 và quy tắc chọn cấu hình (7.6) đã chốt, **còn đóng băng file cấu hình (gồm `fpr_targets` và `selection.*`) trước khi train** | Split đóng băng + hash; báo cáo dữ liệu xác nhận; cấu hình đóng băng + hash |
| **P1. Baseline và smoke test** (tuần 1) | Tái tạo Dinomaly2 ở 392px; đo VRAM, tốc độ; kiểm tra khả thi 644/1022 | Baseline chạy; số liệu tốc độ; quyết định 1022 hay thay thế |
| **P2. Vòng 0** (cuối tuần 1 – giữa tuần 2) | 3 lần train × 3 cách gộp điểm; chấm dev; báo cáo 9 tổ hợp | Bảng 9 tổ hợp có khoảng tin cậy; chọn cấu hình xuất phát |
| **P3. Kaizen** (tuần 2–3) | Tối đa 4 vòng đăng ký trước, ưu tiên từ gap A/B rồi C, D, E | Mỗi vòng: giữ/bỏ có lý do |
| **P4. Hiệu chuẩn, phân tích lỗi, demo** (tuần 3) | Ngưỡng 3 trạng thái; genba các ca sai; demo; GIF | Mục 9.2 mục 4–7 |
| **P5. Mở holdout và đóng gói** (cuối tuần 3) | Mở holdout một lần; tài liệu; kiểm tra tái tạo | Mục 9.2 hoàn tất |

**Quy tắc cắt khi trễ (theo thứ tự):** bỏ vòng kaizen thứ 4; bỏ GIF dạng time-lapse; bỏ gap D và E; giữ nguyên P0–P2, P4, P5 vì chúng bảo đảm MVP trung thực.

### 10.4 Yêu cầu demo (công nghệ: xem 11.1)
- Hiển thị ảnh thật của dataset kèm bản đồ nhiệt, điểm số và quyết định OK / XEM LẠI / NG; so sánh với mask nhãn.
- Chế độ **suy luận sống**: người xem tải một ảnh lên (hoặc chọn ảnh mẫu) và nhận bản đồ nhiệt + quyết định từ endpoint Modal; ràng buộc ở 11.2.
- Có thanh kéo ngưỡng: quyết định tính lại tức thì từ điểm đã có.
- Có **mô phỏng dây chuyền** bằng code (phát ảnh test theo thứ tự có hạt giống, không cần băng chuyền thật) để minh họa theo tinh thần genba.
- Có minh họa trước/sau của các vòng kaizen trên cùng một số ca khó, và các ca bỏ sót/báo nhầm kèm giải thích.
- Truy cập công khai được, dùng thử được, dữ liệu hiển thị ghi rõ nguồn.

---

## 11. Điều chưa quyết (cố ý để mở)

- **Architecture chi tiết** (cấu trúc module, hợp đồng dữ liệu giữa train, eval, demo): chưa chốt.
- **Backbone** (ViT-S/B/L): chưa chốt; chốt sau smoke test (O4).
- **GPU cho từng độ phân giải:** chốt sau smoke test (P1).

### 11.1 Tech stack đã chọn (2026-11-23)
Mục tiêu dẫn đường của chủ dự án: **dự án phải demo và showoff được**. Vì vậy ưu tiên: link công khai mở được ngay, có thao tác trực tiếp, có số liệu tái lập.

| Lớp | Lựa chọn | Ghi chú |
|---|---|---|
| Ngôn ngữ / DL | Python 3.12 + PyTorch | Theo repo Dinomaly2. Phiên bản torch/CUDA của repo **chưa kiểm**, xác minh ở P1 **[A]** |
| Phụ thuộc | `uv` + lockfile | Một lockfile cho image Modal và demo |
| Train / infer | **Modal** (GPU chọn theo job) | Máy cục bộ không có GPU dùng được |
| Theo dõi thí nghiệm | **MLflow, hybrid (phương án A)** | Ghi vào Modal Volume khi train, đồng bộ về máy (`modal volume get`) để xem bằng `mlflow ui` cục bộ. Phần công khai là **trang kết quả tĩnh trong app Streamlit** (9 tổ hợp, các vòng kaizen, thông tin run), xuất từ MLflow bằng script ra JSON/CSV. **Không** đưa server MLflow lên mạng công khai |
| Dữ liệu / split | Modal Volume + `split.json` trong git kèm sha256 | Dataset không vào git (O6) |
| Dinomaly2 | Git submodule ghim commit + adapter mỏng | Không sửa trực tiếp repo gốc. Chuyển sang fork chỉ khi kaizen cần sửa sâu model |
| Đánh giá | Module tự viết (numpy/scipy/sklearn) + unit test | Một bộ đánh giá duy nhất (7.5). Đối chiếu chéo AU-PRO với mã tham chiếu một lần |
| Cấu hình | YAML + dataclass/pydantic | Log toàn bộ vào MLflow. Các giá trị mà protocol đóng băng (độ phân giải, cách gộp điểm, `fpr_targets`, tham số `selection.*` của quy tắc chọn ở 7.6, tỉ lệ chia, seed) đọc từ file này, không gắn cứng trong code |
| Demo web | **Streamlit, deploy HF Spaces**, hai chế độ: (a) kết quả tính sẵn, (b) **suy luận sống qua endpoint Modal** | Xem 11.2 |
| GIF README | Script sinh khung hình (Pillow/imageio + gifsicle) | Sinh từ cùng kết quả tính sẵn |
| Chất lượng | ruff + pytest + pre-commit; CI GitHub Actions chỉ CPU | Không CI chạy GPU |

### 11.2 Suy luận sống trên Modal: ràng buộc thiết kế
Chủ dự án chọn thêm suy luận sống. Đây là phần tốn kém và dễ hỏng nhất của demo, nên đặt các ràng buộc sau:
- **Chế độ tính sẵn là nền, chế độ sống là phần thêm.** Demo vẫn dùng được đầy đủ khi endpoint tắt, hết credit hoặc đang cold start (hiện thông báo, quay về chế độ tính sẵn). Khi chế độ sống hỏng, demo công khai không được trắng.
- **Trọng số là của ta:** endpoint chạy checkpoint do chính ta train và ghim run-id (không phụ thuộc trọng số công bố của repo).
- **Kiểm soát chi phí:** scale về 0 khi rảnh, giới hạn đồng thời, giới hạn dung lượng và kích thước ảnh tải lên, giới hạn tần suất theo người dùng, trần chi tiêu ghi vào log (O5).
- **Ảnh ngoài phân phối:** model chỉ được hiệu chuẩn trên ảnh chi tiết đúc của dataset. Giao diện phải cảnh báo rằng kết quả trên ảnh khác không có giá trị; ngưỡng OK / XEM LẠI / NG gắn với đúng run-id và độ phân giải đã hiệu chuẩn.
- **Quyền riêng tư:** không lưu ảnh người dùng tải lên; không ghi vào log nội dung ảnh.
- **Độ trễ:** báo cáo độ trễ thật (cold và warm) của endpoint, hợp với RQ4.
- Mục này chịu thêm phụ thuộc: cần có checkpoint cuối trước khi dựng endpoint (sau P2/P3), nên endpoint nằm ở **P4**, không chặn các giai đoạn trước.

---

## 12. Quyết định mở (cần chốt, theo thứ tự ưu tiên)

| ID | Câu hỏi | Quyết định / mặc định | Trạng thái |
|---|---|---|---|
| **O1** | Chỉ số chính của vòng 0: I-AUROC, AU-PRO, hay FNR tại FPR cố định? | **Dùng tất cả** (I-AUROC, AU-PRO@0.05/@0.30, FNR tại FPR cố định), đồng hạng; P-AP, recall theo kích thước, độ trễ/VRAM là chỉ số phụ. Hệ quả: cần quy tắc chọn cấu hình (7.6) và lưu ý đa so sánh (9.1) | **Đã chốt 2026-11-23**; quy tắc chọn ở 7.6 đã chốt, lưu ý đa so sánh ở 9.1 vẫn là **[A]** |
| **O2** | Xác nhận phân tầng theo class × nhãn và chấm toàn test một lần sau holdout để so với paper | Có; ảnh gần trùng nằm cùng một phía của split | **Đã chốt 2026-11-23** |
| **O3** | Xác nhận 1 model chung cho 3 class ở vòng 0 | Có; train riêng từng class là thí nghiệm độc lập; ngưỡng hiệu chuẩn chung cho 3 class | **Đã chốt 2026-11-23** |
| **O4** | Backbone cho vòng 0 | Quyết sau smoke test | Mở |
| **O5** | Xác nhận ánh xạ `Casting_class1..3` với C1–C3 của paper | **Đúng** (chủ dự án xác nhận) | **Đã chốt 2026-11-23** |
| **O6** | Xác nhận license/điều khoản dùng ảnh trong demo công khai | Chủ dự án xác nhận mục đích **phi thương mại** thì được phép dùng; giữ ghi nguồn | **Đã chốt 2026-11-23** (xem ghi chú ở mục 13) |
| **O7** | Giá trị FPR cố định cho chỉ số FNR@FPR | **FPR = 5%**, cấu hình được qua `fpr_targets` (7.6). Với dev ≈ 41 ảnh tốt, FPR 5% ≈ 2 ảnh nên chỉ số thô (bước nhảy ≈ 2,4%) và mức dưới 5% không đo được ổn định | **Đã chốt 2026-11-23** (cấu hình được; đóng băng trước khi train) |

---

## 13. Rủi ro

| Rủi ro | Mức | Giảm thiểu |
|---|---|---|
| Dinomaly2 yếu trên lỗi nhỏ, hoặc repo preview không tái tạo đúng | Cao | Ghi rõ khác biệt; chấp nhận kết quả âm; so với baseline thứ hai nếu cần (xem 14 khi thêm) |
| 1022px không chạy được hoặc quá chậm/tốn VRAM | Trung bình | Smoke test sớm; ghi vào log quyết định |
| Test quá ít, khoảng tin cậy rộng, dễ kết luận thiếu căn cứ | Cao | Chỉ số gộp; khoảng tin cậy bắt buộc; giới hạn 4 vòng; đăng ký trước |
| Chọn cấu hình theo dev làm dev bị "học vẹt" | Trung bình | Báo cả 9 tổ hợp; quy tắc chọn đã đăng ký (7.6); holdout một lần |
| Nhiều chỉ số chính làm tăng cơ hội "thấy" một cải tiến chỉ do may mắn (đa so sánh) | Trung bình | Đăng ký chỉ số mục tiêu cho từng vòng; hiệu chỉnh hoặc ghi rõ không hiệu chỉnh (9.1) |
| Rò rỉ train–test (ảnh trùng) | Chưa rõ | Bản v2 kiểm tra; loại hoặc ghi chú |
| Lệch độ sáng train–test (class1) | Trung bình | Theo dõi tương quan điểm số – độ sáng; kaizen E nếu cần |
| License dataset không rõ | Trung bình (đã giảm) | Chủ dự án xác nhận dùng phi thương mại được phép (O6). Repo vẫn không ghi license và ta chưa tự kiểm điều khoản gốc, nên giữ: phi thương mại, ghi nguồn, liên hệ tác giả; nếu bị phản đối, ẩn bộ sưu tập ảnh khỏi demo công khai |
| Suy rộng quá mức sang nhà máy | Cao | Mục 15 |

---

## 14. Nhật ký quyết định và thay đổi

| Ngày | Thay đổi | Lý do |
|---|---|---|
| 2026-11-23 | Khởi tạo plan v0.1 | Thống nhất brief và protocol |
| 2026-11-23 | Chốt protocol vòng 0, dev/holdout 60/40, tối đa 4 kaizen | Quyết định của chủ dự án |
| 2026-11-23 | **O1:** dùng tất cả chỉ số (I-AUROC, AU-PRO@0.05/@0.30, FNR@FPR) làm chỉ số chính đồng hạng; thêm quy tắc chọn theo trung bình hạng (7.6), lưu ý đa so sánh (9.1), mở O7 (giá trị FPR) | Quyết định của chủ dự án. Quy tắc chọn, đa so sánh và O7 là hệ quả do ta đề xuất, chờ xác nhận |
| 2026-11-23 | **O5:** ánh xạ `Casting_class1..3` ↔ C1–C3 của paper được xác nhận đúng; bỏ nhãn [A] ở 3.1 | Xác nhận của chủ dự án (ta chưa tự kiểm lại) |
| 2026-11-23 | **O6:** xác nhận dùng ảnh trong demo công khai với mục đích phi thương mại là được phép; vẫn ghi nguồn | Xác nhận của chủ dự án; ta chưa đọc được điều khoản gốc của repo dataset |
| 2026-11-23 | Phiên bản v0.2 | Gộp ba quyết định trên |
| 2026-11-23 | **Tech stack (mục 11.1):** Python/PyTorch, uv, Modal, MLflow, Streamlit trên HF Spaces, submodule Dinomaly2 | Ta đề xuất, chủ dự án xác nhận các điểm bên dưới. Mục tiêu dẫn đường: demo và showoff được |
| 2026-11-23 | **Demo có suy luận sống trên Modal** (11.2); chế độ tính sẵn vẫn là nền | Quyết định của chủ dự án. Ràng buộc chi phí, ngoài phân phối, fallback là do ta bổ sung |
| 2026-11-23 | **MLflow hybrid, phương án A:** Modal Volume + đồng bộ cục bộ; phần công khai là trang kết quả tĩnh xuất từ MLflow, không host MLflow công khai | Quyết định của chủ dự án. Lý do: MLflow OSS không có chế độ chỉ-đọc sẵn (theo hiểu biết của ta, chưa kiểm), cách A không thêm hạ tầng. Tài liệu kiến trúc sẽ mô tả mô hình production (máy chủ dùng chung có xác thực) nhưng không dựng |
| 2026-11-23 | **Dinomaly2 qua submodule ghim commit** | Chủ dự án chưa tự quyết nên ta chọn mặc định; đổi sang fork nếu kaizen cần sửa sâu |
| 2026-11-23 | Phiên bản v0.3 | Gộp các quyết định tech stack |
| 2026-11-23 | **O2, O3 chốt "Có"**; thêm quy tắc ảnh gần trùng nằm cùng một phía của split (7.2) và ngưỡng hiệu chuẩn chung cho 3 class | Quyết định của chủ dự án. Hai điều bổ sung là do ta đề xuất |
| 2026-11-23 | **Quy tắc chọn cấu hình (7.6) chốt:** trung bình hạng có trọng số, điểm bằng nhau lấy hạng trung bình, "sát nhau" = chênh ≤ 0,5 hạng rồi chọn rẻ hơn, báo cáo thêm độ ổn định bằng bootstrap. Mọi tham số nằm trong file cấu hình (`selection.*`) và đóng băng cùng `fpr_targets` trước khi train | Quyết định của chủ dự án. Ngưỡng 0,5 và trọng số mặc định bằng nhau là heuristic của ta **[A]**; giả định AU-PRO không đổi theo cách gộp điểm cần xác minh ở P1 |
| 2026-11-23 | Phiên bản v0.4 | Gộp O2, O3 và quy tắc chọn cấu hình |
| 2026-11-23 | **O7:** FNR@FPR báo tại **FPR = 5%**, đặt trong file cấu hình (`fpr_targets`) để đổi về sau; đóng băng trước khi train | Quyết định của chủ dự án (bỏ mức 10% ta từng đề xuất). Quy tắc đóng băng là do ta thêm |

---

## 15. Dataset chứng minh gì và suy rộng sang nhà máy

| Mức | Nội dung |
|---|---|
| **Dataset thực sự chứng minh** | Khả năng của phương pháp trên ảnh chi tiết đúc ở điều kiện chụp của dataset, với nhãn pixel của tác giả |
| **Có thể suy rộng hợp lý** | Phương pháp luận (đo lường có CI, hiệu chuẩn ba trạng thái, phân tích lỗi) và đường đánh đổi độ phân giải – tốc độ |
| **Cần dữ liệu và kiểm chứng tại nhà máy** | Mọi kết luận về tỉ lệ bỏ sót/báo nhầm thực tế, ngưỡng vận hành, vật liệu cụ thể (vật liệu của Casting chưa xác nhận là nhôm), tốc độ chuyền, điều kiện ánh sáng |

Dự án không dùng và không giả định dữ liệu hay quy trình nội bộ DENSO.

---

## 16. Thuật ngữ

- **Anomaly map (bản đồ nhiệt):** ảnh tô nóng ở chỗ model thấy lạ.
- **Patch / token:** model chia ảnh thành lưới ô vuông 14×14 pixel; mỗi ô là một token. Lỗi nhỏ hơn một ô thì model khó thấy riêng nó.
- **FNR (tỉ lệ bỏ sót):** % ảnh lỗi bị cho qua. **FPR (tỉ lệ báo nhầm):** % ảnh tốt bị báo lỗi.
- **Khoảng tin cậy (CI):** biên độ bất định của một số đo; càng ít mẫu càng rộng.
- **Dev / holdout:** đề luyện / đề thi thật. Holdout mở một lần.
- **Kaizen / PDCA:** cải tiến liên tục theo vòng Plan–Do–Check–Act.
- **Genba:** đi xem tận chỗ, ở đây là mở đúng các ảnh model sai để hỏi "vì sao".
- **Rò rỉ dữ liệu (leakage):** ảnh test lọt vào train hoặc quyết định dựa trên chính tập đánh giá cuối.
- **Baseline:** kết quả của phương pháp gốc, làm mốc để so sánh mọi cải tiến.
- **Ghép cặp (paired):** so sánh hai cấu hình trên cùng từng ảnh để loại bớt nhiễu.
- **Chỉ số chính đồng hạng (co-primary):** nhiều chỉ số cùng được coi là chính, không chỉ số nào được dùng riêng để quyết định.

---

## 17. Nguồn

- HSS-IAD paper: https://arxiv.org/html/2504.12689v1 ; dataset: https://github.com/Qiqigeww/HSS-IAD-Dataset
- Dinomaly2 paper: https://arxiv.org/pdf/2510.17611 ; repo: https://github.com/guojiajeremy/Dinomaly2
- Số liệu [M]: script `analyze_hssiad.py` (bản v1), báo cáo `report.md`, `summary.json`; chờ bản v2.
