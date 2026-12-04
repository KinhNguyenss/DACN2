# Kế hoạch triển khai & huấn luyện AI sáng tác nhạc Bài Chòi (ACE-Step LoRA)

Dự án: **Xây dựng hệ thống AI sử dụng mô hình ACE-Step hỗ trợ sáng tác nhạc theo phong cách Bài Chòi** (theo [report_DACN2.docx](file:///d:/Workspace/DACN2/report_DACN2.docx)).

---

## Giai đoạn 1: Hoàn thiện và nghiệm thu dữ liệu đầu vào (`DB14`–`DB17` → `dataset_baichoi`)
- [x] Chuẩn hóa toàn bộ âm thanh gốc sang WAV `44.1 kHz`, `2 kênh (stereo)`, `16-bit PCM`, lọc khoảng lặng chết và chuẩn hóa âm lượng `-16 LUFS` (`47` mẫu, `28,64 phút`).
- [x] Phân đoạn các tệp dài thành các đoạn `20–57,76 giây` tại vùng năng lượng thấp và đóng gói `dataset_baichoi_colab.zip`.
- [ ] Chạy `faster-whisper` (`large-v3`, `language="vi"`) trên Google Colab (Bước 2 trong `train_acestep_baichoi_colab.ipynb`) để căn chỉnh lời khớp từng đoạn `20–55 giây`.
- [ ] Rà soát và hiệu đính thủ công các tệp `data/BC_*_lyrics.txt` (sửa lỗi nhận dạng thanh điệu, địa danh miền Trung, kiểm tra thể lục bát 6–8 và thẻ `[intro]` / `[verse]` / `[chorus]` / `[outro]` / `[instrumental]`).
- [ ] Bổ sung nhãn `melody` (`xuan_nu`, `co_ban`, `xang_xe`, `ho_quang`, `noi_tho`) và `vocal` (`male vocal` / `female vocal`) vào `metadata.csv` và các tệp `data/BC_*_prompt.txt`.
- [ ] *(Khuyến nghị nếu muốn giảm overfitting)* Thu thập thêm mẫu âm thanh Bài Chòi sạch để mở rộng tập dữ liệu vượt mốc `28,64 phút` hiện tại lên mục tiêu nhiều giờ theo Chương 2.

## Giai đoạn 2: Huấn luyện tinh chỉnh LoRA trên Google Colab
- [ ] Upload `dataset_baichoi_colab.zip` lên Google Drive hoặc Colab runtime dùng GPU VRAM `>= 16–24 GB` (T4 / L4 / A100).
- [ ] Giải nén và chạy cell kiểm tra tính toàn vẹn dữ liệu (`44100 Hz`, `2ch`, không thiếu `_prompt.txt` / `_lyrics.txt`).
- [ ] Clone repository chính thức `ace-step/ACE-Step`, cài đặt thư viện phụ thuộc và kiểm tra tham số qua `--help` của `convert2hf_dataset.py` và `trainer.py`.
- [ ] Chuyển đổi dữ liệu sang định dạng HuggingFace Dataset của ACE-Step.
- [ ] Huấn luyện LoRA với `bf16-mixed` (hoặc `16-mixed` trên T4), `learning_rate = 1e-4`, lưu checkpoint định kỳ mỗi `100–200 steps`.
- [ ] Kiểm tra sớm các checkpoint bằng bộ lời mới (chưa có trong `DB14`–`DB17`) để phát hiện sớm quá khớp (overfitting) và chọn checkpoint tốt nhất.
- [ ] Sao lưu tệp trọng số LoRA (`.safetensors`) về Google Drive và thư mục cục bộ.

## Giai đoạn 3: Thực nghiệm và đánh giá hệ thống (Chương 3 báo cáo)
- [ ] Chạy thử nghiệm 5 kịch bản **KB1–KB5** (Bảng 3.5): so sánh prompt chung (KB1), prompt chi tiết (KB2), lời chưa chuẩn hóa (KB3), prompt chi tiết + LoRA Bài Chòi (KB4), và thay đổi tham số suy luận (KB5) trên cùng `seed`.
- [ ] Đánh giá khách quan: đo thời gian sinh, mức sử dụng VRAM và tỷ lệ lỗi từ (**WER**) qua Whisper tiếng Việt trên giọng hát sinh ra.
- [ ] Đánh giá chủ quan (**MOS 1–5**, Bảng 3.6): chấm 4 tiêu chí (*Giống phong cách Bài Chòi, Chất lượng âm thanh, Độ rõ lời ca, Mức độ hài lòng chung*) với người nghe/chuyên gia.

## Giai đoạn 4: Tích hợp vào hệ thống ứng dụng (Gradio + SQLite)
- [ ] Đóng gói lớp dịch vụ gọi `ACE-Step` kèm tùy chọn bật/tắt trọng số LoRA Bài Chòi và hàng đợi xử lý tuần tự trên GPU.
- [ ] Hoàn thiện mô-đun kiểm tra thể thơ lục bát, thư viện prompt theo làn điệu (Bảng 2.6) và lưu lịch sử + đánh giá vào SQLite (`users`, `prompt_templates`, `requests`, `lyrics`, `tracks`, `ratings`).
- [ ] Kiểm thử toàn bộ các chức năng **F01–F08** và xuất tệp WAV/MP3 kèm metadata.

