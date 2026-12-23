# Bàn duyệt phát âm (review tool)

Ứng dụng web chạy trên máy của giáo viên. Người học đọc một câu cho trước; máy tô các âm đáng ngờ; giáo viên nghe lại, xác nhận hoặc sửa. Bản ghi và nhãn chỉ nằm trên máy này.

## Chạy

Từ thư mục gốc của gói, sau khi cài `requirements.txt`:

```bash
.venv/bin/python demo/server.py
```

Mở http://127.0.0.1:8765. Lần đầu máy tải mô hình nhận dạng (khoảng 1,2 GB); các lần sau chạy được khi không có mạng. Không cần GPU. Thêm `?lang=en` để dùng giao diện tiếng Anh.

| Tuỳ chọn | Ý nghĩa |
|---|---|
| `--port 8765` | Cổng |
| `--data DIR` | Nơi lưu bản ghi và nhãn, mặc định `demo/data` |
| `--model PATH` | Bản mô hình đã tải sẵn |
| `--device cpu` | Ép chạy trên CPU |

## Dùng

1. **Thêm bài đọc:** nhập câu, ghi âm hoặc chọn nhiều tệp cùng lúc (tên tệp thành mã người học).
2. **Duyệt:** nghe từ chứa âm được tô rồi chọn *Đúng*, *Nghe như…* hoặc *Bị bỏ*. Có thể bấm vào âm không được tô để ghi lỗi máy bỏ sót.
3. **Lưu:** chọn *đã nghe cả câu* nếu đúng như vậy. Chỉ các câu này cập nhật tỉ lệ lỗi của lớp.
4. **Cả lớp:** xem âm hay sai, từ hay sai, từng người học, và tải nhãn dạng CSV.

## Vì sao thiết kế như vậy

| Kết quả trong bài | Lựa chọn |
|---|---|
| Tỉ lệ lỗi theo âm giải thích phần lớn mức tăng khi fine-tune | Bắt đầu bằng mô hình zero-shot cộng tỉ lệ lỗi của người học L1 khác, không fine-tune |
| Tỉ lệ lỗi của người Việt giúp mọi mô hình | Tỉ lệ được cập nhật theo lớp: `(K·r0 + lỗi) / (K + số âm đã nghe)`, K = 20 |
| Nhãn "âm nghe được" mới làm dữ liệu huấn luyện có ích | Lưu âm giáo viên nghe thấy, không chỉ đúng/sai |
| Chỉ đếm âm được tô làm tỉ lệ bị thổi phồng, F1 còn 0,449 | Chỉ câu đã nghe hết mới cập nhật tỉ lệ |

Đo trên bốn người Việt của L2-ARCTIC, nhãn của chuyên gia đóng vai giáo viên: F1 0,614 khi chưa có nhãn người Việt nào. Trong ba âm được tô mỗi câu, khoảng 70% là lỗi thật, nên khoảng 3 trên 10 âm được tô là báo oan.

## Giới hạn

- Chỉ dùng cho câu đọc theo văn bản, tối đa 30 giây và 60 từ. Từ ngoài từ điển CMU bị từ chối kèm tên từ.
- Chưa thử với giáo viên hay người học thật. Không dùng kết quả để cho điểm.
- Máy không xét âm thêm vào, trọng âm hay ngữ điệu.
- Không có tài khoản hay mật khẩu; ai dùng được máy này đều xem được bản ghi. Xin phép người học trước khi ghi âm, và dùng nút xoá khi không cần nữa.

## Kiểm tra

```bash
.venv/bin/python tests/test_desk.py
```
