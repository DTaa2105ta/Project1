# PLAN.md — HSS-IAD × Dinomaly2: kiểm tra phát hiện lỗi nhỏ trên chi tiết đúc

> Phiên bản: v0.9 (chốt O4 = ViT-S/14 có thanh ghi, độ dài huấn luyện vòng 0 = 10000 bước và GPU cho 392px = L4; xác minh phiên bản torch/CUDA ở #15 (v0.9, mục 11, 12 và 14); v0.8: seed huấn luyện tách khỏi cấu hình đóng băng, ngân sách GPU trần $50 và seed baseline = 9 (v0.8, mục 14); v0.7: thêm hợp đồng dữ liệu định nghĩa trước, #47 và #48, mục 11 và 14; v0.6: chốt O1, O2, O3, O5, O6, O7; chọn tech stack mục 11; chốt quy tắc chọn cấu hình 7.6; seed chia dữ liệu = 42, quy tắc tập "sát nhau" và phá thế hòa cuối, định nghĩa "phát hiện được" cho recall theo kích thước; định nghĩa bỏ sót và cách dựng cặp ngưỡng OK/XEM LẠI/NG với ba mục tiêu đặt sau baseline, 9.1) · Ngày: 2026-11-25 · Trạng thái: MVP planning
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
- **Seed chia dữ liệu = 42** (khóa cấu hình `split.seed: 42`). Seed này **chỉ dùng cho việc chia dev/holdout**, không dùng cho việc gì khác. Seed huấn luyện là tham số của từng run (tham số job), được ghi vào metadata của run, và **nằm ngoài** cấu hình đóng băng cũng như `config_hash`, nên hash cấu hình bằng nhau với mọi seed và vẫn đo được dao động giữa các lần chạy (O4). Không thử seed khác và không chia lại sau khi đã thấy kết quả; mọi thay đổi phải ghi ở mục 14.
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
  - **Thế nào là "sát nhau":** chênh trung bình hạng **≤ 0,5** (heuristic của ta, chưa có cơ sở thực nghiệm **[A]**). **Tập sát nhau** (`selection.close_set_rule: within_gap_of_best`) gồm mọi tổ hợp có trung bình hạng có trọng số chênh **không quá `selection.close_gap`** so với tổ hợp **tốt nhất** (neo vào tổ hợp tốt nhất, không bắc cầu). Ghi cả tập này, rồi chọn trong tập tổ hợp rẻ nhất, theo thứ tự độ trễ rồi VRAM.
  - **Phá thế hòa cuối cùng (có tính xác định):** chi phí chỉ phụ thuộc độ phân giải, nên ba cách gộp điểm ở cùng một độ phân giải có chi phí giống hệt nhau và quy tắc chi phí không tách được chúng. Vì vậy thêm bước cuối `selection.final_tiebreak: [mean_rank, aggregation_order]`: (1) trung bình hạng có trọng số thô thấp nhất; (2) thứ tự cách gộp cố định top 1% > top 0,1% > max (thứ tự này là thứ tự các phần tử của danh sách `aggregations` trong file cấu hình).
  - **Báo cáo thêm, không dùng để chọn:** bootstrap lại xếp hạng trên các mẫu dev để cho thấy cấu hình được chọn ổn định đến đâu. Việc này chạy trên CPU từ điểm đã lưu.
- **Cơ chế file cấu hình cho quy tắc chọn:** mọi tham số của quy tắc trên nằm trong file cấu hình (cùng file với `fpr_targets`), không gắn cứng trong code:

  | Tham số cấu hình | Mặc định | Ý nghĩa |
  |---|---|---|
  | `selection.metrics` | I-AUROC, AU-PRO@0.05, AU-PRO@0.30, FNR@FPR | Danh sách chỉ số co-primary dùng để xếp hạng |
  | `selection.weights` | bằng nhau (1 cho mỗi chỉ số) | Trọng số của từng chỉ số trong trung bình hạng |
  | `selection.tie_handling` | `average_rank` | Cách xử lý điểm bằng nhau |
  | `selection.close_gap` | `0.5` | Ngưỡng chênh trung bình hạng để coi là sát nhau |
  | `selection.cost_tiebreak` | độ trễ, VRAM | Thứ tự phá thế hòa theo chi phí |
  | `selection.close_set_rule` | `within_gap_of_best` | Tập "sát nhau" = mọi tổ hợp trong khoảng `close_gap` so với tổ hợp tốt nhất |
  | `selection.final_tiebreak` | `[mean_rank, aggregation_order]` | Phá thế hòa cuối khi chi phí cũng bằng nhau; thứ tự cách gộp lấy theo danh sách `aggregations` |
  | `split.seed` | `42` | Seed chỉ dùng cho việc chia dev/holdout (7.2) |
  | `recall_by_size.pixel_fpr_targets` | `[0.05, 0.01]` | Các mức FPR mức pixel để chọn ngưỡng pixel cho recall theo kích thước; phần tử đầu là chính (mục 8) |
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

**Định nghĩa "phát hiện được" cho recall theo kích thước:** một vùng lỗi (thành phần liên thông của mask) được coi là phát hiện được khi và chỉ khi **điểm bất thường lớn nhất trong vùng ≥ ngưỡng pixel**. Ngưỡng pixel chính là ngưỡng cho **FPR mức pixel = 5%**, tính **chỉ trên các ảnh TỐT của dev**; báo thêm biến thể chặt hơn ở FPR mức pixel = 1%. Các mức này nằm trong cấu hình (`recall_by_size.pixel_fpr_targets: [0.05, 0.01]`, phần tử đầu là chính) và đóng băng trước khi chấm vòng 0. Đây là FPR **mức pixel**, không phải FPR mức ảnh của O7. Recall theo kích thước vẫn chỉ là chỉ số phụ, chẩn đoán, **không dùng để chọn cấu hình**.

**Chỉ số chính cho vòng 0: đã chốt (O1)**: toàn bộ nhóm "Chính" ở trên, đồng hạng. Cách xếp hạng và chọn xem 7.6. Lưu ý thống kê khi dùng nhiều chỉ số chính: xem 9.1.

---

## 9. Tiêu chí thành công

### 9.1 Quy tắc, không phải con số
- Chưa đặt target định lượng cho đến khi **baseline được tái tạo và chấm trên dev**. Target đặt sau thí nghiệm sơ bộ.
- Một cải tiến được coi là **có bằng chứng** khi chênh lệch ghép cặp so với baseline có khoảng tin cậy 95% không chứa 0 trên dev (gộp 3 class), và không làm kết quả tệ đi rõ rệt ở class nào. Chênh lệch nằm trong khoảng tin cậy ghi là "chưa có bằng chứng".
- Chọn giữa các tổ hợp/cải tiến theo quy tắc đã đăng ký trước (7.6 cho vòng 0; đăng ký riêng cho từng vòng kaizen, nêu rõ chỉ số nhắm tới); các chỉ số còn lại báo cáo, không dùng để lách.
- **Hiệu chuẩn ngưỡng OK / XEM LẠI / NG: định nghĩa và mục tiêu.** Quy tắc quyết định: điểm < `t_review` là OK; `t_review` ≤ điểm < `t_ng` là XEM LẠI; điểm ≥ `t_ng` là NG. **Bỏ sót (miss)** = ảnh lỗi bị quyết định là **OK** (điểm < `t_review`); ảnh lỗi rơi vào XEM LẠI **không** phải bỏ sót vì có người xem. Khóa `ng_miss_rate_target` giữ nguyên tên nhưng ràng buộc tỉ lệ bỏ sót này. Ba mục tiêu do chủ dự án đặt **sau khi baseline được chấm trên dev** và ghi ở mục 14 **trước khi chạy hiệu chuẩn** (chưa đặt giá trị số nào bây giờ): `ng_miss_rate_target` (tỉ lệ bỏ sót tối đa), `good_ng_rate_cap` (tỉ lệ tối đa các ảnh **tốt** của dev bị quyết định NG) và `review_rate_cap` (trần tỉ lệ XEM LẠI, tính **chỉ trên ảnh tốt của dev**, vì dev có ≈ 57% ảnh lỗi nên tỉ lệ trên mọi ảnh không áp dụng được cho dây chuyền ít lỗi; tỉ lệ trên mọi ảnh và chỉ trên ảnh lỗi vẫn được báo cáo để tham khảo). Cách dựng cặp ngưỡng: `t_review` = ngưỡng **cao nhất** có tỉ lệ bỏ sót ≤ `ng_miss_rate_target`; `t_ng` = ngưỡng **thấp nhất** có tỉ lệ ảnh tốt bị NG ≤ `good_ng_rate_cap`; nếu hai ngưỡng cắt nhau thì dải XEM LẠI rỗng và `t_ng = t_review`; sau đó mới kiểm tra `review_rate_cap`, nếu vượt thì kết quả là `infeasible` và nêu rõ ràng buộc nào không đạt (không nới mục tiêu âm thầm). Một mục tiêu được coi là đạt khi tỉ lệ đo được ≤ mục tiêu. Mục tiêu mịn hơn độ phân giải của chỉ số là vô nghĩa: bước nhảy FPR ≈ 2,4% (≈ 41 ảnh tốt dev) và bước nhảy FNR ≈ 1,8% (≈ 55 ảnh lỗi dev). Phân phối ngưỡng được vẽ bằng bootstrap phân tầng **bên trong dev** với seed riêng (không dùng `split.seed`, không chia lại, không chạm holdout); ngưỡng của mỗi mẫu được chấm lại trên toàn dev và ghi rõ là lạc quan.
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
| **P0. Khởi động và kiểm tra dữ liệu** (đầu tuần 1) | Chạy lại script phân tích bản v2; xác nhận ảnh trùng và foreground (ánh xạ class đã xác nhận ở O5); đóng băng file chia dev/holdout; O1, O2, O3, O7 và quy tắc chọn cấu hình (7.6) đã chốt, **còn đóng băng file cấu hình (gồm `fpr_targets`, `selection.*` kể cả `close_set_rule` và `final_tiebreak`, `split.seed`, `recall_by_size.pixel_fpr_targets`) trước khi train** | Split đóng băng + hash; báo cáo dữ liệu xác nhận; cấu hình đóng băng + hash |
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

- **Architecture chi tiết** (cấu trúc module): chưa chốt; tài liệu kiến trúc (task 38) gộp lại sau.
- **Hợp đồng dữ liệu** giữa các task (bản đồ bất thường, file điểm, siêu dữ liệu run, file ngưỡng): **đã chốt phải định nghĩa trước**, một lần, trong `_docs/data-contracts.md` (task 48: quy ước chung; task 47: định dạng file và module đọc/ghi). Xem mục 14.
- **Backbone** (ViT-S/B/L): **đã chốt 2026-11-25: ViT-S/14 có thanh ghi** (`dinov2reg_vit_small_14`, O4, mục 12 và 14).
- **GPU cho từng độ phân giải:** 392px = **L4** (chốt 2026-11-25, mục 14); 644px và 1022px: chốt sau #18.

### 11.1 Tech stack đã chọn (2026-11-23)
Mục tiêu dẫn đường của chủ dự án: **dự án phải demo và showoff được**. Vì vậy ưu tiên: link công khai mở được ngay, có thao tác trực tiếp, có số liệu tái lập.

| Lớp | Lựa chọn | Ghi chú |
|---|---|---|
| Ngôn ngữ / DL | Python 3.12 + PyTorch | Theo repo Dinomaly2. Phiên bản torch/CUDA của repo đã được xác minh bằng chạy thật ở #15 **[M]**: torch 2.9.0+cu128, torchvision 0.24.0+cu128, CUDA 12.8 (`docs/modal-guide.md` mục 10; repo ghi trong `requirements.txt:20-21`); image dùng Python 3.12, repo dùng Python 3.10 (`README.md:30`) |
| Phụ thuộc | `uv` + lockfile | Một lockfile cho image Modal và demo |
| Train / infer | **Modal** (GPU chọn theo job) | Máy cục bộ không có GPU dùng được |
| Theo dõi thí nghiệm | **MLflow, hybrid (phương án A)** | Ghi vào Modal Volume khi train, đồng bộ về máy (`modal volume get`) để xem bằng `mlflow ui` cục bộ. Phần công khai là **trang kết quả tĩnh trong app Streamlit** (9 tổ hợp, các vòng kaizen, thông tin run), xuất từ MLflow bằng script ra JSON/CSV. **Không** đưa server MLflow lên mạng công khai |
| Dữ liệu / split | Modal Volume + `split.json` trong git kèm sha256 | Dataset không vào git (O6) |
| Dinomaly2 | Git submodule ghim commit + adapter mỏng | Không sửa trực tiếp repo gốc. Chuyển sang fork chỉ khi kaizen cần sửa sâu model |
| Đánh giá | Module tự viết (numpy/scipy/sklearn) + unit test | Một bộ đánh giá duy nhất (7.5). Đối chiếu chéo AU-PRO với mã tham chiếu một lần |
| Cấu hình | YAML + dataclass/pydantic | Log toàn bộ vào MLflow. Các giá trị mà protocol đóng băng (độ phân giải, cách gộp điểm, `fpr_targets`, tham số `selection.*` của quy tắc chọn ở 7.6 gồm cả `selection.close_set_rule` và `selection.final_tiebreak`, tỉ lệ chia, `split.seed`, `recall_by_size.pixel_fpr_targets`) đọc từ file này, không gắn cứng trong code |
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
| **O4** | Backbone cho vòng 0 | **ViT-S/14 reg** (`dinov2reg_vit_small_14`), trùng mặc định của repo Dinomaly2. Số đo ở 392px trên L4 (#17, [M]): ViT-S/14 reg: 0,395 s/bước, 4,00 GiB VRAM đỉnh; ViT-B/14 reg: 1,109 s/bước, 8,52 GiB. Chưa có số đo chất lượng phát hiện, nên đây là quyết định về chi phí; ViT-B có thể được đăng ký sau như một giả thuyết kaizen | **Đã chốt 2026-11-25** (mục 14) |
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
| 2026-11-23 | **Seed chia dữ liệu = 42** (`split.seed`), chỉ dùng cho việc chia dev/holdout; seed huấn luyện là giá trị cấu hình riêng; không thử seed khác, không chia lại sau khi thấy kết quả (7.2) | Quyết định của chủ dự án (owner decision). Việc tách seed huấn luyện khỏi seed chia là do ta đề xuất, chủ dự án chấp nhận |
| 2026-11-23 | **Quy tắc tập "sát nhau" (7.6):** tập gồm mọi tổ hợp có trung bình hạng chênh ≤ `selection.close_gap` (0,5, vẫn là **[A]**) so với tổ hợp **tốt nhất**, neo vào tổ hợp tốt nhất, không bắc cầu; trong tập chọn tổ hợp rẻ nhất (độ trễ rồi VRAM). Khóa mới `selection.close_set_rule: within_gap_of_best` | Quyết định của chủ dự án (owner decision), chấp nhận đề xuất của ta |
| 2026-11-23 | **Phá thế hòa cuối (7.6):** chi phí chỉ phụ thuộc độ phân giải nên không tách được ba cách gộp điểm cùng độ phân giải; thêm `selection.final_tiebreak: [mean_rank, aggregation_order]` (hạng trung bình thô thấp nhất, rồi thứ tự top 1% > top 0,1% > max theo danh sách `aggregations`) | Quyết định của chủ dự án (owner decision), chấp nhận đề xuất của ta; lỗ hổng do ta phát hiện |
| 2026-11-23 | **Định nghĩa "phát hiện được" cho recall theo kích thước (mục 8):** điểm lớn nhất trong vùng ≥ ngưỡng pixel; ngưỡng ứng với FPR mức pixel 5% (chính) và 1% (chặt hơn), tính trên ảnh tốt của dev; khóa `recall_by_size.pixel_fpr_targets: [0.05, 0.01]`, đóng băng trước khi chấm vòng 0; vẫn là chỉ số phụ, không dùng để chọn | Quyết định của chủ dự án (owner decision), chấp nhận đề xuất của ta |
| 2026-11-23 | **Mục tiêu XEM LẠI / NG (9.1):** không đặt số bây giờ; `ng_miss_rate_target` và `review_rate_cap` do chủ dự án đặt sau khi baseline được chấm trên dev, ghi ở mục 14 trước khi hiệu chuẩn | Quyết định của chủ dự án (owner decision) |
| 2026-11-23 | **GPU cho phân tích dữ liệu (task 5):** chỉ dùng CPU, bỏ "có thể cần GPU" (khớp 11.1: không có GPU cục bộ dùng được) | Quyết định của chủ dự án (owner decision) |
| 2026-11-23 | Phiên bản v0.5 | Gộp các quyết định trên |
| 2026-11-23 | **Định nghĩa "bỏ sót" cho hiệu chuẩn ba trạng thái (9.1):** bỏ sót = ảnh lỗi bị quyết định là **OK** (điểm < `t_review`); ảnh lỗi ở XEM LẠI không phải bỏ sót vì có người xem. Khóa `ng_miss_rate_target` giữ tên, định nghĩa ghi trong docstring và trong issue #27, #45, #46 | Quyết định của chủ dự án (owner decision), chọn cách hiểu B trong hai cách hiểu ta nêu |
| 2026-11-23 | **Thêm đầu vào thứ ba `good_ng_rate_cap`** (tỉ lệ tối đa ảnh tốt của dev bị NG) và quy tắc dựng cặp ngưỡng: `t_review` = ngưỡng cao nhất có tỉ lệ bỏ sót ≤ `ng_miss_rate_target`; `t_ng` = ngưỡng thấp nhất có tỉ lệ ảnh tốt bị NG ≤ `good_ng_rate_cap`; nếu cắt nhau thì dải XEM LẠI rỗng và `t_ng = t_review`; kiểm `review_rate_cap` sau cùng, vượt thì `infeasible` và nêu ràng buộc không đạt. Cả ba mục tiêu ghi ở mục 14 trước khi hiệu chuẩn | Quyết định của chủ dự án (owner decision). Hai mục tiêu ban đầu không xác định được cặp ngưỡng (phát hiện của ta), đầu vào thứ ba là đề xuất của ta, chủ dự án chấp nhận và viết quy tắc dựng cặp |
| 2026-11-23 | **Mẫu số của `review_rate_cap` là ảnh TỐT của dev** (dev có ≈ 57% ảnh lỗi nên tỉ lệ trên mọi ảnh không áp dụng được cho dây chuyền ít lỗi); báo thêm tỉ lệ trên mọi ảnh và trên ảnh lỗi để tham khảo | Quyết định của chủ dự án (owner decision) |
| 2026-11-23 | **Chấp nhận ba giả định hiệu chuẩn:** mục tiêu đạt khi tỉ lệ ≤ mục tiêu, không đạt được thì `infeasible`; "chia lại dev" là bootstrap phân tầng bên trong dev với seed riêng (không dùng `split.seed`); ngưỡng của mẫu được chấm lại trên toàn dev và ghi rõ là lạc quan | Quyết định của chủ dự án (owner decision), chấp nhận giả định của ta |
| 2026-11-23 | **Tách task hiệu chuẩn:** #27 là hàm hiệu chuẩn (engineer); #45 chạy hiệu chuẩn trên điểm dev của cấu hình chọn ở vòng 0, dừng và bình luận nếu cả ba mục tiêu chưa được ghi ở mục 14; #46 chạy lại nếu một vòng kaizen đổi cấu hình. Ngưỡng cho endpoint (#33) và holdout (#37) lấy từ #45 (hoặc #46) | Quy trình: ta đề xuất, chủ dự án chấp nhận |
| 2026-11-23 | Phiên bản v0.6 | Gộp các quyết định hiệu chuẩn ba trạng thái |
| 2026-11-23 | **Hợp đồng dữ liệu định nghĩa trước (mục 11):** phát hiện không task nào định nghĩa định dạng file giữa #21 (ghi điểm, bản đồ) và #22, #28, #29, #30, #33, #45 (đọc). Thêm #48 (chỉ tài liệu: quy ước chung về chiều điểm, nhãn, id ảnh, tên, ý nghĩa `run_id`, khối nguồn gốc) và #47 (định dạng file, mã hóa +∞ của file ngưỡng, bố cục lưu trữ, phiên bản schema, module `contracts.py`, kiểm tra chỉ-dev dùng chung). #48 chặn #9; #47 chặn #21, #22, #27, #28, #30, #31, #33, #37, #45, #46. Mỗi hợp đồng có đúng một task chủ sở hữu (`split.json` #8, cấu hình #3, bảng chỉ số #22, ngưỡng #27). Không đổi giá trị nào của protocol đóng băng | Chủ dự án yêu cầu (owner decision); phạm vi tối thiểu và việc tách #48 khỏi #47 để #9 không phải chờ là đề xuất của ta |
| 2026-11-23 | Phiên bản v0.7 | Gộp quyết định hợp đồng dữ liệu |
| 2026-11-24 | **Seed huấn luyện là tham số của từng run, nằm ngoài cấu hình đóng băng:** schema không có khóa seed huấn luyện (`extra="forbid"`), không nằm trong `config_hash`; mỗi run nhận seed qua tham số job và ghi vào metadata của run (trường `seed`). Lý do: nếu nằm trong cấu hình bị hash thì đổi seed làm đổi hash, và kiểm tra "hash của run bằng hash đóng băng" sẽ thất bại. Thay thế cách diễn đạt "giá trị cấu hình riêng" ở 7.2 và dòng 2026-11-23 | Quyết định của chủ dự án (owner decision), chốt khi làm #3 |
| 2026-11-24 | **Ngân sách GPU và seed baseline:** trần tổng $50 (30 miễn phí + 20 nạp thêm); mỗi issue GPU có trần riêng ghi ở Constraints; quỹ dự phòng $12 chỉ xả khi chủ dự án duyệt và ghi vào sổ chi tiêu; trần của #20 và #23 chỉ có hiệu lực sau khi #17 và #18 báo chi phí đo được, nếu vượt trần thì ghi lý do và đề xuất mức thay thế (không thay âm thầm). Seed huấn luyện baseline = 9 (tham số của run, ngoài cấu hình đóng băng; `split.seed` vẫn là 42) | Quyết định của chủ dự án (owner decision) |
| 2026-11-24 | Phiên bản v0.8 | Gộp quyết định seed huấn luyện, ngân sách GPU và seed baseline |
| 2026-11-25 | **O4 chốt: backbone vòng 0 = ViT-S/14 reg** (`dinov2reg_vit_small_14`). Trùng mặc định của repo (`--backbone`); không trùng ví dụ mặc định ViT-Base ở mục III-A của bài báo (arXiv 2510.17611v2), trong khi mục IV-A nêu ViT-S/B/L đều được dùng. Số đo ở 392px trên L4 (#17, [M]): ViT-S/14 reg: 0,395 s/bước, 4,00 GiB VRAM đỉnh; ViT-B/14 reg: 1,109 s/bước, 8,52 GiB. Không có số đo chất lượng phát hiện | Quyết định của chủ dự án (owner decision), lấy trước khi tính bất kỳ chỉ số dev nào |
| 2026-11-25 | **Độ dài huấn luyện vòng 0 = 10000 bước**, như nhau ở cả ba độ phân giải (#20, #23). Mặc định của repo là 40000 bước (`--total_iters`) [P], nên đây là **một khác biệt so với repo** và phải ghi trong báo cáo của #20 và #23. Ước lượng chi phí [H] (L4, ViT-S/14 reg, thời gian mỗi bước tuyến tính theo số token, chưa đo ở độ phân giải lớn): 392px 1,22 USD ở 10000 bước (4,90 USD ở 40000 bước) so với trần #20 là 3 USD; các độ phân giải còn lại cộng lại 11,62 USD ở 10000 bước (46,50 USD ở 40000 bước) so với trần #23 là 15 USD. Nếu #18 cho thấy các trần bị vượt thì **dừng và xem lại trước khi thấy bất kỳ điểm dev nào** | Quyết định của chủ dự án (owner decision); các con số chi phí là ước lượng [H] của ta |
| 2026-11-25 | **GPU cho 392px = L4.** GPU cho các độ phân giải lớn hơn (644, 1022px) chốt sau #18. Số đo ViT-S/14 reg ở 392px (#17, [M]): L4 0,395 s/bước, 0,000122 USD/bước; T4 0,650 s/bước, 0,000164 USD/bước. | Quyết định của chủ dự án (owner decision) |
| 2026-11-25 | **MLflow dùng file store:** một thư mục trên Modal Volume `project1-mlflow`, bật bằng `MLFLOW_ALLOW_FILE_STORE=true`; phụ thuộc mặc định ghim chính xác `mlflow-skinny==3.18.0` (không dùng bản `mlflow` đầy đủ trong lockfile); giao diện `mlflow ui` chạy qua `uvx --from mlflow==3.18.0`, gắn `127.0.0.1`; sau khi tải về phải chạy `rebase` để sửa đường dẫn artifact (#19) | Quyết định của chủ dự án (owner decision). Lý do [M]: file store đơn giản, không cần server hay database, ghi thẳng được vào Modal Volume và `modal volume get` sao chép như file thường (khớp phương án A ở 11.1). Backend file đang ở chế độ maintenance của MLflow nên phải đặt `MLFLOW_ALLOW_FILE_STORE=true` và ghim phiên bản; chuyển sang database là quyết định sau, chưa làm. Dùng `mlflow-skinny` vì bản `mlflow` đầy đủ làm đổi phiên bản `python-dateutil` đã khóa. File store ghi đường dẫn tuyệt đối nên bản sao cần `rebase`. |
| 2026-11-25 | **Lịch học (learning rate) vòng 0:** như code upstream đã ghim, khởi động 100 bước rồi giữ hằng (`final_ratio=1.0`), giống nhau ở cả ba độ phân giải. Ghi nhận là **một khác biệt so với bài báo** (cosine xuống 2e-4) [P]. Không so sánh các lịch học trên dev ở vòng 0; muốn thử sau này phải qua một vòng kaizen đã đăng ký trước | Quyết định của chủ dự án (owner decision), áp dụng cho #20 và #23 |
| 2026-11-25 | **Gộp #48 vào #47:** tài liệu hợp đồng (`_docs/data-contracts.md`), module `src/project1/contracts/` và test được giao trong một thay đổi của #47; #48 không còn là task riêng, số thứ tự không đổi và #48 không được đóng bằng PR. Thay thế việc tách #48 khỏi #47 ở dòng 2026-11-23 về hợp đồng dữ liệu; #9, #21 và #23 không còn phụ thuộc #48 | Quyết định của chủ dự án (owner decision) |
| 2026-11-25 | **Thử lại 1022px sau kết quả hết bộ nhớ của #18 (#77), theo một chuỗi bậc cố định.** Bậc 1: L40S với `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, công thức huấn luyện không đổi. Cổng: kết quả `ok` qua 300 bước, loss hữu hạn ở mọi bước, đầu ra suy luận hữu hạn, trung vị thời gian mỗi bước < 1,98 s. **PASS:** cùng thiết lập này áp dụng cho huấn luyện và suy luận ở cả ba độ phân giải. **FAIL:** dừng; chủ dự án quyết bậc 2 (attention tiết kiệm bộ nhớ qua xFormers ở cả ba độ phân giải, trước #20) hoặc bậc 3 (đổi hoặc bỏ 1022px, thêm một dòng mục 14 mới). Không đổi batch size riêng cho 1022px. Ghi trước khi chạy gì | Quyết định của chủ dự án (owner decision) |
| 2026-11-25 | **Hậu xử lý bản đồ bất thường và lưới đánh giá pixel (quy tắc cố định, ghi và đẩy lên trước khi đọc bất kỳ file dữ liệu nào, không đổi sau khi thấy kết quả).** Bản đồ: hậu xử lý của upstream (nội suy song tuyến tính về 256×256, rồi Gaussian 5×5 sigma 4) ở cả ba độ phân giải; điểm ảnh tính trên lưới đó. Kiểm tra lưới chỉ trên ảnh lỗi của **dev** (id lấy từ `split.json`): gán nhãn các vùng trên mask gốc bằng `project1.metrics.regions.label_regions`; một vùng bị **mất** ở lưới G nếu `project1.data.resize_mask` của riêng vùng đó ở G không còn pixel dương. Kết luận **[A]**: chỉ số pixel dùng lưới 256 khi và chỉ khi ở G=256 số vùng mất ≤ 1% tổng số vùng của dev (đúng 1% vẫn đạt) **và** không ảnh nào mất hết vùng của nó; ngược lại bản đồ được nội suy song tuyến tính lên 1024 gốc và so với mask gốc. G=392 chỉ để tham khảo. Recall theo kích thước chia nhóm theo đơn vị patch 392px (`patch_size = 14 * G_eval / 392`). Nếu kết luận là 1024: P-AP dùng 200 lần lấy mẫu bootstrap **[A]**; AU-PRO không đổi. Mã: `src/project1/mask_loss.py`, báo cáo `reports/mask_loss/report.md` | Quyết định của chủ dự án (owner decision) cho quy tắc; ngưỡng 1% và 200 lần là **[A]** của ta, chủ dự án chấp nhận khi duyệt |
| 2026-11-25 | **Kết luận lưới đánh giá pixel = 256** (áp quy tắc dòng trên, không đổi). Trên 54 ảnh lỗi của dev (625 vùng, `split.json` sha256 `f3047971…`): mất 1 vùng ở lưới 256 (0,16% ≤ 1%; vùng 38 pixel gốc, ở Casting_class1) và không ảnh nào mất hết vùng của nó; ở 392 cũng mất đúng vùng đó (chỉ để tham khảo). Vậy bản đồ lưu ở lưới 256 sau hậu xử lý, chỉ số pixel (AU-PRO, P-AP, recall theo kích thước) tính trên lưới 256 với mask gốc thu về 256 bằng `project1.data.resize_mask`; recall theo kích thước dùng `patch_size = 14 * 256 / 392` (≈ 9,14 px); số lần bootstrap P-AP giữ theo cấu hình (không dùng 200). Số liệu **[M]** từ `reports/mask_loss/report.md` (tạo lại byte-giống-hệt). Không đổi giá trị đóng băng nào | Kết quả đo **[M]** theo quy tắc của chủ dự án; kết luận 256 theo đúng ngưỡng **[A]** đã duyệt |
| 2026-11-25 | **GPU cho độ phân giải lớn:** 644px và 1022px **huấn luyện trên L40S** ([M] ở 644px, từ `reports/smoke_highres/report.md` của #18: L40S 0,399 s và 0,000252 USD mỗi bước, so với L4 1,400 s và 0,000434 USD mỗi bước). **Độ trễ suy luận và VRAM đỉnh của cả ba độ phân giải đo trên một GPU tham chiếu duy nhất, L4:** batch 1, trung vị sau khi khởi động, đã gồm hậu xử lý, không tính đọc file, cùng thiết lập allocator. Thay phần "GPU cho 644 và 1022px chốt sau #18" của dòng 2026-11-25 (GPU cho 392px) | Quyết định của chủ dự án (owner decision) |
| 2026-11-26 | **Cổng kiểm tra trước #23, ghi trước khi có bất kỳ chỉ số dev nào:** #22 chạy trước #23. #23 chỉ được khởi chạy nếu, với baseline 392px trên dev, cận dưới của khoảng tin cậy 95% của I-AUROC gộp 3 class lớn hơn 0,5 ở ít nhất một cách gộp điểm **và** cận dưới của khoảng tin cậy 95% của AU-PRO@0,30 gộp 3 class lớn hơn 0,15 (mức của một bản đồ ngẫu nhiên) **[A]**. Nếu không, #23 bị chặn và pipeline được kiểm tra để tìm lỗi. Các con số này không làm đổi công thức huấn luyện, cấu hình hay hậu xử lý nào, trừ khi để sửa một lỗi đã được chứng minh và ghi ở mục 14 | Quyết định của chủ dự án (owner decision); mức 0,15 là giả định **[A]** |
| 2026-11-26 | **Demo (#36) là trang HTML tĩnh chạy offline** (`python -m project1.demo`, đầu ra `demo_out/` không commit), **khác với mục 11.1** (Streamlit trên HF Spaces, chế độ tính sẵn và suy luận sống trên Modal). GIF được lưu trữ **bên ngoài repo này**; repo không chứa ảnh hay GIF nào. **#36 vẫn mở:** chưa có nhãn OK/NG (chưa hiệu chuẩn ngưỡng), chưa nén GIF bằng gifsicle, các ví dụ được chọn tay (`--hit`, `--miss`, `--good`) và không phải kết quả phát hiện | Quyết định của chủ dự án (owner decision), duyệt trong lần phát hành release-mvp |
| 2026-11-26 | **Kiểm tra số ở mục 4.1 với arXiv 2504.12689v1** (bản HTML, đọc 2026-11-26). 77,7 / 22,5 / 54,8 là dòng "Average" của Bảng III (multi-class) và 79,5 / 25,2 / 59,3 là dòng "Average" của Bảng IV (class-separated) cho Dinomaly (v1), thứ tự I-AUROC / P-AP / P-AUPRO (%). Đây là **trung bình trên cả 7 subset** (MTD, STEEL, KolektorSDD, KolektorSDD2, Casting_C1–C3), không phải riêng Casting. Giá trị Casting của Dinomaly (v1) **[P]**: multi-class C1 71,5 / 2,6 / 40,2; C2 61,6 / 2,1 / 45,2; C3 67,6 / 0,4 / 14,9; class-separated C1 75,0 / 3,7 / 43,7; C2 58,8 / 2,6 / 46,9; C3 67,2 / 0,6 / 26,8. Dòng ở mục 4.1 không sửa; các số này không dùng để so sánh với kết quả của ta | Kiểm tra nguồn của ta **[P]**, theo yêu cầu của chủ dự án |
| 2026-11-26 | **Tham số thí nghiệm qua biến môi trường `P1_*`** (`src/project1/experiment_env.py`, đọc trong `modal_jobs/train_392.py` lúc import và truyền vào image): `P1_EXPERIMENT` (bắt buộc khi có bất kỳ override nào; là tiền tố run-id và thư mục `reports/experiments/<tên>/results`), `P1_RESOLUTION` (phải thuộc `resolutions` của config đóng băng), `P1_BACKBONE`, `P1_STEPS`, `P1_GPU`, `P1_CAP_USD`, `P1_ALLOW_NO_ESTIMATE`. Không đặt biến nào thì job y hệt #20. Timeout giới hạn ở 24 giờ (giới hạn của Modal). Thêm giá H100 (0,001097 USD/s) và A100-80GB (0,000694 USD/s) vào bảng giá, đọc trang giá Modal ngày 2026-11-26. **Tạm bỏ cap theo issue** cho ba run dưới đây; trần tổng vẫn là số dư thật của tài khoản (~27 USD) | Quyết định của chủ dự án (owner decision), deadline MVP dời đến 6h sáng 2026-11-27 |
| 2026-11-26 | **Đăng ký trước khi chạy (chưa có chỉ số nào của các run này):** (S1) smoke ViT-B 644px trên H100, 300 bước, chỉ để đo thời gian một bước, không chấm điểm. (R0-644) ô 644px của vòng 0 (#23): ViT-S, 10.000 bước, seed 9, recipe như #20; **khác #23 duy nhất ở GPU train là L40S** (trên L4 mất 1,40 s/bước [M], 10.000 bước ≈ 3,9 giờ); suy luận vẫn trên L4 nên độ trễ so được. (K1, kaizen 1) **giả thuyết:** backbone ViT-B thay ViT-S ở 644px giúp tách ảnh tốt khó khỏi ảnh lỗi; cấu hình ViT-B, 644px, 10.000 bước, seed 9, H100, mọi thứ khác như R0-644. **Chỉ số mục tiêu:** I-AUROC và AU-PRO@0,05 gộp 3 class trên dev, so **ghép cặp** với R0-644 trên cùng ảnh. **Thành công:** khoảng tin cậy 95% của chênh lệch ghép cặp loại 0 ở ít nhất một trong hai chỉ số mục tiêu, và không chỉ số co-primary nào có khoảng tin cậy chênh lệch nằm hẳn dưới 0. **Đa so sánh:** hai chỉ số mục tiêu, không hiệu chỉnh, ghi rõ khi báo cáo. **Rủi ro:** chọn backbone theo dev nên dev bị lạc quan; holdout vẫn chỉ mở một lần ở #37. **Dừng:** nếu S1 đo trên 0,8 s/bước thì không chạy K1 trong đêm 2026-11-26. Báo cáo K1 không thay bảng 9 ô của vòng 0 (bảng 9 ô vẫn là ViT-S) | Quyết định của chủ dự án; đăng ký do ta soạn, chủ dự án duyệt bằng việc khởi chạy |
| 2026-11-27 | **1022px không được huấn luyện ở vòng 0.** Đây là quyết định của chủ dự án vì chi phí và thời gian, **không phải vì không khả thi**: #77 (`reports/smoke_1022_retry/report.md`) cho thấy 1022px chạy được trên L40S với `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (cổng PASS, 4/4 điều kiện, [M]). Bảng vòng 0 báo ba ô 1022px (3 cách gộp điểm) là "not run (owner decision 2026-11-27)", không để trống và không thay bằng ô khác. Vì bảng vòng 0 thiếu ba ô, **quy tắc chọn cấu hình ở 7.6 không được áp dụng ở vòng 0**: không chọn tổ hợp nào và không xếp hạng các ô đã chạy. Không đổi giá trị đóng băng nào (`resolutions` vẫn là 392/644/1022) | Quyết định của chủ dự án (owner decision) |
| 2026-11-27 | **Kết quả K1 (kaizen 1, đăng ký 2026-11-26), chỉ trên dev:** so ghép cặp K1 (`k1b644-20261126T141828Z-h100-base`, ViT-B) với R0-644 (`r0s644-20261126T135424Z-l40s-small`, ViT-S) trên cùng 95 ảnh dev (41 tốt, 54 lỗi), 2000 lần bootstrap ghép cặp, seed 0 (`reports/compare/k1b644-20261126T141828Z-h100-base__vs__r0s644-20261126T135424Z-l40s-small.json`, [M]). **Tiêu chí đã đăng ký đạt trên AU-PRO@0,05:** chênh lệch K1 − R0-644 = 0,0641, khoảng tin cậy 95% [0,029705941793845038; 0,10124149312655839], loại 0. **I-AUROC (chỉ số mục tiêu còn lại): khoảng tin cậy của chênh lệch chứa 0 ở cả ba cách gộp điểm** (top 1%: [−0,0352; 0,0935]; top 0,1%: [−0,0696; 0,0845]; max: [−0,0650; 0,1030]). Không chỉ số co-primary nào có khoảng tin cậy chênh lệch nằm hẳn dưới 0 (AU-PRO@0,30: [0,0232; 0,0772]; FNR@FPR 5%: chứa 0 ở cả ba cách gộp). **Không hiệu chỉnh đa so sánh** (hai chỉ số mục tiêu, như đã đăng ký). Backbone được đánh giá trên dev nên kết quả dev **lạc quan**; holdout vẫn chỉ mở một lần ở #37. Một seed huấn luyện (9). **K1 không thay bảng 9 ô của vòng 0** (bảng vòng 0 vẫn là ViT-S) | Kết quả đo [M] theo đăng ký của chủ dự án; dòng do ta soạn |
| 2026-11-28 | **K2b (kaizen 2), pha C — hậu kiểm trên dev (post-hoc), chưa mở holdout.** Đăng ký `_docs/kaizen/k2b.md` (c1ee7e4), Amendment 1 (bc770c6), **Amendment 2 (086e202, quyết định của chủ dự án trước mọi kết quả pha C):** các nhánh huấn luyện **đa lớp (multi-class)** như K1, bỏ huấn luyện theo từng lớp (riêng A0 theo lớp đã dự tính $19,93); **A0 = run K1 `k1b644-20261126T141828Z-h100-base`** với bản đồ S1, sigma 0 đã đóng băng (attempt 3 của pha B), không huấn luyện lại; **trần chi tiêu pha C $15** (chủ dự án còn $17 trên Modal). **Hậu xử lý thay đổi:** chỉ dùng nhóm lớp nông S1, không làm mờ (sigma 0), chọn trên **chính 95 ảnh dev** dùng để chấm (`_docs/kaizen/k2b_frozen.md`). **Huấn luyện thay đổi (nhánh A2m):** crop gốc 518 px không đổi kích thước, gốc crop lấy đều (uniform), suy luận bằng 9 ô chồng lấn bước 259, lấy trung bình; cờ `P1_CROP` (mặc định tắt); A1m (1022 px, SDPA, cờ `P1_ATTN`) **không chạy**: dự tính $17,80 trên H100, hết bộ nhớ (OOM) ở batch 16 trên L40S, nên A2m + A1m + $1,50 = $22,96 vượt trần. **Loại GPU là sai khác duy nhất so với công thức K1:** A2m huấn luyện trên **L40S** (chi phí dự tính thấp hơn H100: $3,66 so với $4,01, đo 100 bước). **Mã băm cấu hình (config hash) của mọi run vẫn là `fe2b1e76...`** vì `configs/round0.yaml` không đổi; các cờ k2b không phải khóa cấu hình nên được ghi vào tham số run, checkpoint và MLflow, và **cấu hình hiệu lực của A2m khác round 0** (độ phân giải 518 ngoài danh sách đóng băng, cho phép bằng `allow_kaizen_resolution`). **Kết quả [M], gộp 3 lớp, 95 ảnh dev:** AU-PRO@0,05 A0 0,3422 [0,2858; 0,4080], A2m 0,4278 [0,3584; 0,5089], **chênh lệch ghép cặp A2m − A0 = +0,0855 [0,0372; 0,1395]**, loại 0; không chỉ số co-primary nào xấu đi có ý nghĩa ở cả ba cách gộp điểm (AU-PRO@0,30 +0,0857 [0,0559; 0,1159]). **Theo quy tắc chọn của k2b.md mục 4: giữ A2m.** Không hiệu chỉnh đa so sánh (như đã đăng ký). Ba seed (9, 10, 11) của A2m: AU-PRO@0,05 trung bình 0,4303, độ lệch chuẩn 0,0257; A0 chỉ có một seed. Phát hiện mức ảnh vẫn yếu (FNR@FPR 5% từ 0,91 đến 1,00). Suy luận A2m chậm hơn: 0,711 s/ảnh so với 0,125 s (L4). Chi tiêu pha C $13,838 (cận trên), còn $1,162 trong trần. Cấu hình đề xuất cho lần mở holdout duy nhất (#37): A2m seed 9. Báo cáo `reports/k2b/phase_c.md` | Quyết định của chủ dự án (Amendment 2) và kết quả đo [M]; dòng do ta soạn |
| 2026-11-28 | **Đóng dự án ở mức MVP (quyết định của chủ dự án).** (a) Bỏ quyết định ba trạng thái OK / REVIEW / NG: không hiệu chuẩn ngưỡng (#27, #31 và phần quyết định của #33, #34, #36 không làm); xoá hợp đồng `thresholds.json` (`core/contracts/thresholds.py`). (b) Bảng kết quả công bố (README, `reports/leaderboard.md`, model card) chỉ báo **I-AUROC** (3 cách gộp), **AU-PRO@0,30** và **recall vùng lỗi < 1 patch ở pixel-FPR 5%**; **AU-PRO@0,05 và FNR@FPR không còn hiển thị.** Mã chỉ số, cấu hình đóng băng (`configs/round0.yaml`, hash `fe2b1e76...`) và các bảng thô (`reports/score_cell/`, `reports/compare/`, `reports/k2b/phase_c_metrics.csv`, MLflow) **không đổi**, vẫn chứa hai chỉ số này. Lưu ý trung thực: K1 và K2b đã đăng ký AU-PRO@0,05 làm chỉ số mục tiêu; kết luận của hai vòng đó (đăng ký, tiêu chí, kết quả) giữ nguyên trong mục 14 và `_docs/kaizen/`, việc đổi bảng hiển thị không chọn lại cấu hình nào. (c) Xoá mã không dùng: quy tắc chọn vòng 0 (`core/selection.py`, chưa từng áp dụng vì 1022px không chạy), giám sát PSI (`pipeline/monitor.py`, không triển khai), `analysis/disthresh_audit.py`. (d) Tổ chức lại: `viz/` (demo, dev_viz), `kaizen2/` (mã K2b), `core/aggregation.py` (cách gộp điểm, bỏ vòng import model↔pipeline); quy tắc tầng được kiểm bằng `tests/unit/test_architecture.py`. Mọi phần đã xoá còn trong lịch sử git trước commit này. | Quyết định của chủ dự án (2026-11-28): thời gian, MVP và ôn phỏng vấn; hai chỉ số bị bỏ được chủ dự án đánh giá là khó giải thích trên tập dev nhỏ |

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
