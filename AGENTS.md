# AGENTS.md — Trình phát nhạc Windows

## Mục tiêu và phạm vi

Phát triển ứng dụng trình phát nhạc chạy trên Windows. Ưu tiên phát/tạm dừng/tiếp tục ổn định, quản lý danh sách phát và thư viện nhạc chính xác, phản hồi giao diện tốt, xử lý tệp không hợp lệ có thông báo rõ ràng và bảo toàn dữ liệu người dùng.

- Trao đổi bằng tiếng Việt khi phù hợp; giữ định danh mã nguồn theo quy ước hiện có và lưu văn bản UTF-8.
- Trước khi sửa, đọc mã nguồn liên quan, caller/callee, cấu hình dự án, tài nguyên giao diện và ghi chép lỗi sẵn có. Không coi README, tên nút hay mô tả tính năng là bằng chứng tính năng đã hoạt động.
- Giữ thay đổi đúng phạm vi và bảo toàn chỉnh sửa hiện có. Không tự khôi phục file, xóa dữ liệu người dùng, hoặc tạo commit/push/phát hành nếu chưa được yêu cầu.
- Không tự nâng dependency, đổi kiến trúc, thêm module, dịch vụ nền hay backend để giải quyết việc nhỏ.
- Không suy đoán framework, ngôn ngữ, cấu trúc thư mục, tên sản phẩm hay quy trình phát hành. Xác minh từ file dự án trước khi dựa vào chúng; nếu workspace hiện không có source/config liên quan, nêu rõ giới hạn đó.

## Quy trình làm việc

1. Kiểm tra trạng thái và nội dung workspace; đọc `AGENTS.md`/`AGENTS.override.md` theo phạm vi cùng ghi chép liên quan trong `tasks/` nếu thư mục có sẵn. Nếu `git status` báo không phải repository, ghi nhận điều đó và không tự khởi tạo Git.
2. Nêu ngắn gọn hướng sửa và cách xác minh. Tự quyết định lựa chọn triển khai thông thường; hỏi khi thiếu thông tin quyết định hoặc hành động vượt phạm vi được giao.
3. Dùng công nghệ và pattern hiện có. Giữ UI phản hồi tốt; không thực hiện đọc/ghi thư viện lớn, phân tích metadata hàng loạt, giải mã âm thanh hoặc tác vụ dài trên luồng giao diện.
4. Chạy kiểm tra phù hợp khi được yêu cầu hoặc cần để xác nhận thay đổi. Ghi chính xác lệnh và kết quả; phân biệt build, unit test, kiểm tra giao diện, phát nhạc thực tế và kiểm tra trên các phiên bản Windows/thiết bị âm thanh. Không ghi là đã chạy nếu chưa chạy.
5. Cập nhật tài liệu khi thay đổi hành vi, yêu cầu hệ thống, cấu hình hoặc cách build. Mỗi lần cập nhật phiên bản, cập nhật README tương ứng.
6. Không commit, push, tạo release, cài ứng dụng lên máy người dùng hoặc tải artifact lên dịch vụ nếu chưa được yêu cầu rõ ràng.

### Khảo sát codebase bằng Graphify

- Trước khi sửa lỗi hoặc thêm code mới, dùng Graphify để khảo sát: xác nhận knowledge graph phản ánh mã hiện tại và đúng phạm vi; nếu chưa có hoặc đã cũ thì tạo/cập nhật graph trước. Truy vấn symbol, caller/callee, luồng dữ liệu/điều khiển và testcase có liên quan. Sau đó đọc source và cấu hình thực tế để xác minh các phát hiện.
- Phân biệt cạnh `EXTRACTED` (trích trực tiếp) với `INFERRED` (suy luận); xác minh cạnh suy luận trong source trước khi dựa vào nó. Graphify giúp phát hiện quan hệ/rủi ro, không thay thế đọc mã hoặc kiểm thử.
- Sau khi thêm, sửa hoặc xóa code, cập nhật Graphify và xác minh `graph.json`, `GRAPH_REPORT.md`, `graph.html` phản ánh trạng thái mới. Nếu không cập nhật được, báo rõ graph còn cũ/chưa xác minh và nguyên nhân.
- Nếu Graphify chưa cài, cài CLI bằng `uv tool install graphifyy` và đăng ký tích hợp người dùng bằng `graphify install --platform codex`; không dùng `--project`, không thêm Graphify làm dependency ứng dụng. Nếu không thể cài, tiếp tục khảo sát bằng công cụ đọc/tìm kiếm sẵn có và nêu rõ hạn chế.
- Chỉ phân tích code cục bộ theo mặc định. Không gửi mã nguồn riêng tư, dữ liệu người dùng, tệp nhạc, thông tin xác thực hoặc nội dung nhạy cảm tới dịch vụ ngoài. Đặt graph/cache ở `graphify-out/` tại gốc workspace; không commit hoặc tải artifact Graphify lên dịch vụ.

## Âm thanh, thư viện nhạc và danh sách phát

- Xem đường dẫn, tệp nhạc, metadata, playlist và dữ liệu thư viện là đầu vào không tin cậy. Kiểm tra định dạng/giá trị trước khi parse; xử lý tệp bị thiếu, bị khóa, hỏng, codec không hỗ trợ và lỗi đọc/ghi bằng trạng thái dễ hiểu.
- Chỉ truy cập đường dẫn người dùng đã chọn hoặc vị trí mà ứng dụng hiện có cơ sở rõ ràng để sử dụng. Không quét toàn bộ ổ đĩa hay thư mục riêng tư ngoài ý định của người dùng. Tôn trọng quyền truy cập và chính sách bảo mật Windows.
- Không ghi đè hoặc xóa tệp nhạc, playlist hay metadata của người dùng khi chưa được yêu cầu. Khi lưu dữ liệu, bảo toàn nội dung hiện có và xử lý lỗi dung lượng, quyền truy cập, đường dẫn không hợp lệ, tên trùng và ghi dở dang.
- Chuẩn hóa đường dẫn an toàn theo nền tảng Windows; lưu ý ký tự cấm trong tên tệp, độ dài đường dẫn, khác biệt chữ hoa/thường, ổ đĩa tháo rời và đường dẫn mạng nếu tính năng đó hiện có.
- Không giả định mọi tệp có metadata đầy đủ hoặc mọi codec đều được hệ thống hỗ trợ. Giữ thông tin không đọc được ở trạng thái trống/an toàn; không làm hỏng ứng dụng vì một tệp lỗi.
- Đồng bộ trạng thái phát, bài hiện tại, tiến độ, thời lượng, hàng đợi và giao diện. Xử lý rõ tạm dừng, chuyển bài, kết thúc, seek, thiết bị âm thanh đổi/mất kết nối và lỗi decoder theo khả năng của kiến trúc hiện tại.
- Tác vụ nền phải có trạng thái, xử lý lỗi và cơ chế hủy phù hợp. Không để callback nền cập nhật cửa sổ/đối tượng đã đóng; tránh chạy hai lần cùng một thao tác khi người dùng bấm liên tục.
- Không tải, phát trực tuyến hoặc gửi metadata ra mạng nếu tính năng và quyền đó chưa được yêu cầu. Không bỏ xác minh TLS hoặc lưu thông tin đăng nhập/token trong source, log hay artifact.

## Giao diện và khả năng tiếp cận

- Giữ bộ công cụ giao diện hiện có trừ khi được giao đổi kiến trúc. Tôn trọng quy ước Windows và bố cục/điều khiển hiện tại.
- Đặt chuỗi giao diện theo cơ chế tài nguyên hiện có; giữ tiếng Việt có dấu. Không để lỗi kỹ thuật chỉ xuất hiện trong log trong khi UI báo thành công.
- Giữ các trạng thái đang tải thư viện, đang phát, tạm dừng, chuyển bài, hoàn tất và lỗi rõ ràng. Hỗ trợ bàn phím, điều khiển media toàn cục nếu dự án đã có, scaling/DPI và cỡ chữ phù hợp.
- Khi thay đổi giao diện, xem xét focus/keyboard navigation, tương phản, accessibility labels và hành vi khi thu nhỏ, phóng to hoặc đóng cửa sổ.

## Bảo mật, cài đặt và artifact

- Không thực thi tệp nhạc, playlist, ảnh bìa hoặc dữ liệu metadata như mã lệnh. Xử lý an toàn tên tệp và đường dẫn để tránh path traversal, ghi ngoài vị trí dự kiến hoặc ghi đè nhầm.
- Không ghi mật khẩu, token, thông tin cá nhân, đường dẫn riêng tư, tên tệp nhạy cảm hoặc nội dung metadata cá nhân vào log, fixture, ảnh chụp hay ghi chép lỗi.
- Không thêm quyền Windows, quyền truy cập thư mục, auto-start, tiến trình nền, telemetry, cập nhật tự động hoặc truy cập mạng nếu không cần cho yêu cầu cụ thể.
- Không đưa cấu hình máy cá nhân, secret, chứng thư, dữ liệu thư viện, tệp nhạc, output build hay gói cài đặt thử nghiệm vào Git. Không stage thay đổi sẵn có của người dùng.
- Chỉ dùng dịch vụ phân phối, kho phát hành hoặc chữ ký số khi cấu hình/ủy quyền của chính dự án xác nhận. Không suy diễn thông tin ký hay định danh sản phẩm từ dự án khác.

## Ghi chép lỗi và kiểm thử

- Chỉ ghi thông tin lỗi trong `tasks/` đã có; không tự tạo thư mục task mới cho mỗi lần sửa. Ưu tiên cập nhật ghi chép liên quan; nếu lỗi mới chưa có chỗ ghi, thêm mục vào nhật ký trong `tasks/README.md` khi file đó tồn tại.
- Ghi ngắn gọn lỗi, nguyên nhân đã xác minh hoặc giả thuyết, cách sửa, file thay đổi, kiểm tra đã chạy và phần còn chưa xử lý. Với mỗi lần chạy test, ghi testcase, điều kiện kiểm tra, kết quả mong đợi và thực tế; phân biệt test mới với test có sẵn. Nếu chưa chạy, ghi rõ.
- Không đánh dấu đã khắc phục hoàn toàn nếu chưa xác minh tình huống thực tế tương ứng. Không đưa secret, dữ liệu cá nhân, đường dẫn riêng tư hoặc tệp nhạc vào ghi chép.
- Không tự thêm hoặc chạy test nếu người dùng không yêu cầu và việc xác minh không cần thiết cho thay đổi. Khi có chạy, nêu chính xác phạm vi: build không chứng minh âm thanh phát đúng; unit test không chứng minh tương thích thiết bị; kiểm tra một máy Windows không xác nhận mọi phiên bản Windows hoặc driver âm thanh.

## Báo cáo

Kết thúc công việc bằng báo cáo ngắn gọn bằng tiếng Việt: thay đổi đã thực hiện, file liên quan, kiểm tra thực sự đã chạy và giới hạn chưa xác minh. Không tuyên bố đã build, test, phát nhạc hay xác minh tương thích nếu chưa thực hiện.
